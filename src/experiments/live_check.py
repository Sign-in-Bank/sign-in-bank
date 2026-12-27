"""웹캠 앞에서 수어를 하면 인식 결과를 바로 화면에 보여준다. 영상은 저장하지 않는다.

손을 올려 단어를 하고 내리면 시연 서버와 같은 규칙(StreamSegmenter)으로 잘라 v2 앙상블에 넣는다.
자른 구간의 좌표는 촬영 도구와 같은 형식으로 저장되므로 service_eval run으로 다시 채점할 수 있다.
평가 전용이다. 학습 폴더(data/team)에 저장하지 않는다.

실행 예: python -m src.experiments.live_check --person P01 --condition front_bright --words 카드,어제

키
  스페이스  인식 시작 / 멈춤 (멈춘 상태에서 시작한다)
  n / b    다음 단어 / 이전 단어
  d        방금 저장한 것 지우기 (동작을 잘못 했을 때만. 인식이 틀렸다고 지우지 않는다)
  q, ESC   종료
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from src.experiments.service_eval import RECIPE, ROOT_DEFAULT
from src.extract import joints as J
from src.extract.mp_extract import DEFAULT_MODEL, create_landmarker, extract_frame
from src.extract.to_common import mediapipe_to_common
from src.recognition.segment import StreamSegmenter
from src.record.record_keypoints import (KEY_ESC, KEY_SPACE, LEFT_COLOR, MIN_FRAMES,
                                         RIGHT_COLOR, draw_joints, font_path)
from src.record.storage import TeamStore, validate_labels
from src.utils import read_csv, write_csv

WINDOW = "live_check"
LOG_COLUMNS = ["time", "event", "sample_id", "person_id", "condition", "word", "status",
               "pred", "conf", "top3", "top1_ok", "top3_ok"]
STATUS_KO = {"confirmed": "확정", "candidates": "후보 제시", "unknown": "미인식"}
KEEP_SEC = 60          # 저장용으로 들고 있는 원좌표 길이. 한 단어가 이보다 길면 저장하지 못한다
FPS_FRAMES = 30        # 처리 속도를 재는 데 쓰는 최근 프레임 수


class LiveSession:
    """화면과 카메라 없이 시험할 수 있게 상태만 따로 관리한다.

    predict는 공통 좌표 (T, 48, 2) 하나를 받아 predict_ensemble 모양의 결과를 돌려주는 함수다.
    """

    def __init__(self, store, person_id, condition, words, reps, predict):
        validate_labels(person_id, condition, words)
        self.store, self.person_id, self.condition = store, person_id, condition
        self.words, self.reps, self.predict = words, reps, predict
        self.log_path = store.root / "live_log.csv"
        self.index = 0
        self.active = False
        self.done = False
        self.fps = None
        self.segmenter = None
        self.raws = deque()
        self.size = None
        self.last_saved = None
        self.result_lines = []
        self.message = "스페이스: 인식 시작"
        self.tally = {w: {} for w in words}  # word -> {sample_id: (top1_ok, top3_ok)}

    @property
    def word(self):
        return self.words[self.index]

    @property
    def in_motion(self):
        return self.segmenter is not None and self.segmenter.in_motion

    def reset_stream(self):
        """지금까지 모은 프레임을 버린다. 키를 누르려고 올린 손이 단어로 잡히지 않게 한다."""
        self.segmenter = None
        self.raws = deque()

    def add_frame(self, raw, size, fps):
        """원좌표 (75, 3) 한 프레임. 단어가 끝났으면 인식하고 저장한다."""
        if not self.active or fps is None:
            return
        if self.segmenter is None or self.size != size:
            self.size, self.fps = size, fps
            self.segmenter = StreamSegmenter(fps)
            self.raws = deque(maxlen=max(1, int(round(KEEP_SEC * fps))))
        self.raws.append(raw)
        common = mediapipe_to_common(raw[None], size[0], size[1])[0]
        for segment in self.segmenter.push(common):
            self._finish(segment)

    def _finish(self, segment):
        # 시작하자마자 손이 올라가 있던 구간은 키를 누르던 손일 수 있어 버린다.
        if segment.first == 0:
            self.message = "시작할 때 손이 올라가 있어 버림. 손을 내렸다가 다시"
            return
        oldest = self.segmenter.n - len(self.raws)
        if segment.first < oldest or len(segment.kp) < MIN_FRAMES:
            self.message = "너무 짧거나 길어서 버림"
            return
        raw = np.stack(list(self.raws)[segment.first - oldest:segment.last - oldest + 1])
        try:
            result = self.predict(segment.kp)
        except ValueError:
            self.message = "어깨가 안 보여 인식하지 못함"
            return
        try:
            row = self.store.save(raw, self.fps, self.size[0], self.size[1], self.word,
                                  self.person_id, self.condition)
        except OSError as e:
            self.message = f"저장 실패 (index.csv를 닫았는지 확인): {type(e).__name__}"
            return
        self.last_saved = row["sample_id"]
        top = result["top5"]
        top3 = [t["word"] for t in top[:3]]
        ok1, ok3 = int(top3[0] == self.word), int(self.word in top3)
        self.tally[self.word][row["sample_id"]] = (ok1, ok3)
        self.result_lines = [
            f"{'맞음' if ok1 else '틀림'}: {top[0]['word']} {top[0]['prob']:.0%} "
            f"({STATUS_KO.get(result['status'], result['status'])})",
            "  ".join(f"{i}. {t['word']} {t['prob']:.0%}" for i, t in enumerate(top[:3], 1)),
        ]
        self.message = f"저장: {len(raw)}프레임, {len(raw) / self.fps:.1f}초"
        self._log("saved", row["sample_id"], status=result["status"], pred=top3[0],
                  conf=round(top[0]["prob"], 4), top3="|".join(top3), top1_ok=ok1, top3_ok=ok3)

    def _log(self, event, sample_id, **values):
        """지운 것까지 모든 시도를 남긴다. 실패해도 촬영은 계속한다."""
        row = {c: "" for c in LOG_COLUMNS}
        row.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=event, sample_id=sample_id,
                   person_id=self.person_id, condition=self.condition, word=self.word, **values)
        try:
            rows = read_csv(self.log_path)[1] if self.log_path.is_file() else []
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            write_csv(self.log_path, LOG_COLUMNS, rows + [row])
        except OSError:
            self.message = "live_log.csv에 쓰지 못함 (파일을 닫았는지 확인)"

    def score(self, word):
        """(시도 수, 1등 맞음, 3등 안)"""
        values = self.tally[word].values()
        return len(values), sum(v[0] for v in values), sum(v[1] for v in values)

    def handle_key(self, key):
        if key in (ord("q"), KEY_ESC):
            self.done = True
            return
        if key == KEY_SPACE:
            self.active = not self.active
            self.message = "인식 중. 손을 올려 단어를 하고 내리기" if self.active else "멈춤"
        elif key == ord("d"):
            self._delete_last()
        elif key in (ord("n"), ord("b")):
            step = 1 if key == ord("n") else -1
            self.index = min(max(self.index + step, 0), len(self.words) - 1)
            self.result_lines = []
            self.message = "인식 중" if self.active else "스페이스: 인식 시작"
        else:
            return
        self.reset_stream()

    def _delete_last(self):
        if self.last_saved is None:
            self.message = "지울 것이 없음 (마지막 하나만 지움)"
            return
        try:
            self.store.delete(self.last_saved)
        except OSError as e:
            self.message = f"삭제 실패 (index.csv를 닫았는지 확인): {type(e).__name__}"
            return
        for word, items in self.tally.items():
            items.pop(self.last_saved, None)
        self._log("deleted", self.last_saved)
        self.message = f"지움: {self.last_saved}"
        self.result_lines = []
        self.last_saved = None


def draw_screen(frame_bgr, session, raw, fps, fonts):
    """거울처럼 뒤집은 화면에 관절, 지금 단어, 인식 결과를 그린다."""
    from PIL import Image, ImageDraw

    font_big, font_small = fonts
    image = Image.fromarray(np.ascontiguousarray(frame_bgr[:, ::-1, ::-1]))
    draw = ImageDraw.Draw(image)
    draw_joints(draw, raw, image.width, image.height)
    white, yellow = (255, 255, 255), (255, 230, 90)
    count, ok1, ok3 = session.score(session.word)
    left = "O" if np.isfinite(raw[J.MP_RAW_LEFT_HAND, 0]).any() else "X"
    right = "O" if np.isfinite(raw[J.MP_RAW_RIGHT_HAND, 0]).any() else "X"
    state = "멈춤" if not session.active else "동작 감지" if session.in_motion else "대기"

    lines = [
        (font_big, [(f"{session.word}  {count}/{session.reps}  [{state}]", white)]),
        (font_small, [
            (f"왼손 {left}   ", LEFT_COLOR),
            (f"오른손 {right}   ", RIGHT_COLOR),
            (f"({session.index + 1}/{len(session.words)}번째 단어)  "
             f"1등 {ok1}/{count}  3등 안 {ok3}/{count}  {fps or 0:.0f}fps", white),
        ]),
        (font_small, [(session.message, white)]),
    ]
    if session.result_lines:
        lines.append((font_big, [(session.result_lines[0], yellow)]))
        lines.append((font_small, [(session.result_lines[1], yellow)]))
    lines.append((font_small, [("스페이스 시작/멈춤  n/b 단어  d 방금 것 지우기  q 종료", white)]))
    y = 12
    for font, pieces in lines:
        x = 16
        for text, color in pieces:
            draw.text((x, y), text, font=font, fill=color, stroke_width=3, stroke_fill=(0, 0, 0))
            x += draw.textlength(text, font=font)
        y += font.size + 12
    return np.asarray(image)[:, :, ::-1].copy()


def run(session, camera, model_path, width, height):
    import cv2
    from PIL import ImageFont

    path = font_path()
    fonts = (ImageFont.truetype(path, 40), ImageFont.truetype(path, 24))
    landmarker = create_landmarker(model_path)
    capture = cv2.VideoCapture(camera)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"카메라 {camera}번을 열 수 없음 (다른 프로그램이 쓰는지 확인)")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        start, last_ms = time.monotonic(), -1
        times = deque(maxlen=FPS_FRAMES)
        while not session.done:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("카메라에서 화면을 읽지 못함")
            now = time.monotonic()
            times.append(now)
            last_ms = max(int((now - start) * 1000), last_ms + 1)
            raw = extract_frame(landmarker, frame, last_ms)  # 뒤집지 않은 원본을 넣는다
            frame_height, frame_width = frame.shape[:2]
            fps = None
            if len(times) == times.maxlen and times[-1] > times[0]:
                fps = (len(times) - 1) / (times[-1] - times[0])
            session.add_frame(raw, (frame_width, frame_height), fps)
            cv2.imshow(WINDOW, draw_screen(frame, session, raw, fps, fonts))
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                session.handle_key(key)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        landmarker.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--person", required=True, help="사람 번호. 예: P01")
    parser.add_argument("--condition", required=True, help="촬영 조건. 예: front_bright")
    parser.add_argument("--words", required=True, help="쉼표로 구분. 예: 카드,어제")
    parser.add_argument("--reps", type=int, default=5, help="단어마다 목표 횟수")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--recipe", default=RECIPE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=ROOT_DEFAULT)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)

    words = [w.strip() for w in args.words.split(",") if w.strip()]
    if not words:
        parser.error("--words에 단어가 없음")
    if Path(args.out).resolve() == Path("data/team").resolve():
        parser.error("data/team은 학습 폴더라 평가 촬영을 저장하지 않음")
    try:
        from src.recognition.predict import load_ensemble, predict_ensemble
        print("모델을 읽는 중...")
        vocab = set(load_ensemble(args.recipe)[2])
        missing = [w for w in words if w not in vocab]
        if missing:
            parser.error(f"모델 단어 목록에 없는 단어: {', '.join(missing)}")
        session = LiveSession(TeamStore(args.out), args.person, args.condition, words, args.reps,
                              lambda kp: predict_ensemble(kp, None, args.recipe))
        run(session, args.camera, args.model, args.width, args.height)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.error(str(e))

    print("\n단어별 결과 (이번 실행, 지운 것 제외)")
    for w in words:
        count, ok1, ok3 = session.score(w)
        print(f"  {w}: 시도 {count}  1등 {ok1}  3등 안 {ok3}")
    print(f"저장 위치: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
