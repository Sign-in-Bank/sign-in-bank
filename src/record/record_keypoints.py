"""웹캠으로 수어 단어를 녹화해 관절 좌표만 저장한다. 영상은 저장하지 않는다.

실행 예: python -m src.record.record_keypoints --person P01 --condition front_bright --words 카드,어제

키
  스페이스  녹화 시작 / 끝
  d        방금 저장한 것 지우기
  n / b    다음 단어 / 이전 단어
  q, ESC   종료 (녹화 중이던 것은 저장하지 않음)
"""
import argparse
import os
import time

import numpy as np

from src.extract import joints as J
from src.extract.mp_extract import DEFAULT_MODEL, create_landmarker, extract_frame
from src.record.storage import TeamStore, validate_labels

MIN_FRAMES = 5
KEY_SPACE, KEY_ESC = 32, 27
# 화면의 한글 글꼴. 위에서부터 있는 것을 쓴다.
FONT_CANDIDATES = (
    "C:/Windows/Fonts/malgun.ttf",                    # Windows
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",     # macOS
)
WINDOW = "record"

# 화면 표시용 색(RGB)과 선
BODY_COLOR = (255, 255, 255)
LEFT_COLOR = (60, 200, 255)    # 하늘색: 왼손
RIGHT_COLOR = (255, 160, 40)   # 주황색: 오른손
ARM_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))  # MediaPipe 몸 번호


def font_path():
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"한글 글꼴이 없음: {', '.join(FONT_CANDIDATES)}")


class Session:
    """화면과 카메라 없이 시험할 수 있게 녹화 상태만 따로 관리한다."""

    def __init__(self, store, person_id, condition, words, reps):
        validate_labels(person_id, condition, words)
        self.store, self.person_id, self.condition = store, person_id, condition
        self.words, self.reps = words, reps
        self.index = 0
        self.recording = False
        self.frames, self.times, self.size = [], [], None
        self.last_saved = None
        self.message = "스페이스: 녹화 시작"
        self.done = False

    @property
    def word(self):
        return self.words[self.index]

    def progress(self):
        return self.store.count(self.person_id, self.word, self.condition)

    def add_frame(self, raw, timestamp, size):
        """녹화 중일 때만 좌표를 모은다. size는 (너비, 높이)."""
        if not self.recording:
            return
        if self.size is None:
            self.size = size
        elif self.size != size:
            self._reset()
            self.message = "녹화 중 화면 크기가 바뀌어 버림. 다시 녹화"
            return
        self.frames.append(raw)
        self.times.append(timestamp)

    def _reset(self):
        self.recording = False
        self.frames, self.times, self.size = [], [], None

    def _stop_and_save(self):
        frames, times, size = self.frames, self.times, self.size
        self._reset()
        if len(frames) < MIN_FRAMES or times[-1] <= times[0]:
            self.message = f"너무 짧아 저장하지 않음 ({len(frames)}프레임)"
            return
        raw = np.stack(frames)
        fps = (len(times) - 1) / (times[-1] - times[0])  # 실제로 처리한 초당 프레임 수
        try:
            row = self.store.save(raw, fps, size[0], size[1], self.word,
                                  self.person_id, self.condition)
        except OSError as e:
            self.message = f"저장 실패 (index.csv를 닫았는지 확인): {type(e).__name__}"
            return
        self.last_saved = row["sample_id"]
        hands = raw[:, J.MP_RAW_LEFT_HAND.start:J.MP_RAW_RIGHT_HAND.stop, 0]
        warning = "  주의: 손이 한 번도 안 잡힘 (d로 지우기)" if np.isnan(hands).all() else ""
        self.message = f"저장: {len(frames)}프레임, {fps:.0f}fps{warning}"

    def handle_key(self, key):
        if key in (ord("q"), KEY_ESC):
            self._reset()
            self.done = True
        elif key == KEY_SPACE:
            if self.recording:
                self._stop_and_save()
            else:
                self.recording = True
                self.message = "녹화 중. 스페이스: 끝"
        elif self.recording:
            return  # 녹화 중에는 다른 키를 받지 않음
        elif key == ord("d"):
            if self.last_saved is None:
                self.message = "지울 것이 없음 (이번에 저장한 마지막 하나만 지움)"
                return
            try:
                self.store.delete(self.last_saved)
            except OSError as e:
                self.message = f"삭제 실패 (index.csv를 닫았는지 확인): {type(e).__name__}"
                return
            self.message = f"지움: {self.last_saved}"
            self.last_saved = None
        elif key in (ord("n"), ord("b")):
            step = 1 if key == ord("n") else -1
            self.index = min(max(self.index + step, 0), len(self.words) - 1)
            self.message = "스페이스: 녹화 시작"


def draw_joints(draw, raw, width, height):
    """거울 화면 위에 팔과 손의 점과 선을 그린다. 화면 표시용이며 저장하지 않는다."""
    parts = [
        (raw[:J.MP_N_POSE], ARM_EDGES, J.MEDIAPIPE_BODY, BODY_COLOR),
        (raw[J.MP_RAW_LEFT_HAND], J.HAND_EDGES, range(J.N_HAND), LEFT_COLOR),
        (raw[J.MP_RAW_RIGHT_HAND], J.HAND_EDGES, range(J.N_HAND), RIGHT_COLOR),
    ]
    for points, edges, indices, color in parts:
        # 화면을 좌우로 뒤집었으므로 x도 뒤집는다.
        xy = {
            i: (float((1 - points[i, 0]) * width), float(points[i, 1] * height))
            for i in indices if np.isfinite(points[i, :2]).all()
        }
        for a, b in edges:
            if a in xy and b in xy:
                draw.line([xy[a], xy[b]], fill=color, width=3)
        for x, y in xy.values():
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)


def draw_screen(frame_bgr, session, raw, font_big, font_small):
    """거울처럼 뒤집은 화면에 관절과 안내 글자를 그린다. 원본 프레임은 바꾸지 않는다."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.ascontiguousarray(frame_bgr[:, ::-1, ::-1]))
    draw = ImageDraw.Draw(image)
    draw_joints(draw, raw, image.width, image.height)
    count = session.progress()
    title = f"{session.word}  {count}/{session.reps}"
    if count >= session.reps:
        title += "  완료 (n: 다음 단어)"
    left = "O" if np.isfinite(raw[J.MP_RAW_LEFT_HAND, 0]).any() else "X"
    right = "O" if np.isfinite(raw[J.MP_RAW_RIGHT_HAND, 0]).any() else "X"
    white = (255, 255, 255)
    # 한 줄은 (글자, 색) 조각의 목록. 손 글자는 점과 같은 색으로 쓴다.
    lines = [
        (font_big, [(title, white)]),
        (font_small, [
            (f"왼손 {left}   ", LEFT_COLOR),
            (f"오른손 {right}   ", RIGHT_COLOR),
            (f"({session.index + 1}/{len(session.words)}번째 단어)", white),
        ]),
        (font_small, [(session.message, white)]),
        (font_small, [("스페이스 녹화  d 방금 것 지우기  n/b 단어 이동  q 종료", white)]),
    ]
    y = 12
    for font, pieces in lines:
        x = 16
        for text, color in pieces:
            draw.text((x, y), text, font=font, fill=color,
                      stroke_width=3, stroke_fill=(0, 0, 0))
            x += draw.textlength(text, font=font)
        y += font.size + 12
    if session.recording:
        draw.ellipse((image.width - 56, 16, image.width - 16, 56), fill=(220, 30, 30))
    return np.asarray(image)[:, :, ::-1].copy()


def run(session, camera, model_path, width, height):
    import cv2
    from PIL import ImageFont

    path = font_path()
    font_big = ImageFont.truetype(path, 44)
    font_small = ImageFont.truetype(path, 24)
    landmarker = create_landmarker(model_path)
    capture = cv2.VideoCapture(camera)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"카메라 {camera}번을 열 수 없음 (다른 프로그램이 쓰는지 확인)")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        start, last_ms = time.monotonic(), -1
        while not session.done:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("카메라에서 화면을 읽지 못함")
            now = time.monotonic()
            last_ms = max(int((now - start) * 1000), last_ms + 1)
            raw = extract_frame(landmarker, frame, last_ms)  # 뒤집지 않은 원본을 넣는다
            frame_height, frame_width = frame.shape[:2]
            session.add_frame(raw, now, (frame_width, frame_height))
            cv2.imshow(WINDOW, draw_screen(frame, session, raw, font_big, font_small))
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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="data/team")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)

    words = [w.strip() for w in args.words.split(",") if w.strip()]
    if not words:
        parser.error("--words에 단어가 없음")
    try:
        session = Session(TeamStore(args.out), args.person, args.condition, words, args.reps)
        run(session, args.camera, args.model, args.width, args.height)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
