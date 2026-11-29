"""말뭉치 가운데 영상에서 문장 전체 좌표를 뽑고, 구간표대로 잘라 공통 형식으로 저장한다.

실행 예
  python -m src.extract.extract_corpus sentences --zip "..._FI_BP.zip" --limit 6
  python -m src.extract.extract_corpus cut

sentences: data/corpus/sentences/{sentence_id}.npz  kp (T, 48, 2) float32 픽셀, fps
  이미 있는 문장은 건너뛰므로, 멈췄으면 같은 명령을 다시 실행한다.
cut: data/keypoints/corpus/{sample_id}.npz 와 data/keypoints/index.csv
  판정이 바뀌면 segments.csv를 다시 만든 뒤 cut만 다시 실행하면 된다.
영상은 하나씩 꺼내 처리하고 바로 지운다. 잘라낸 영상은 만들지 않는다.
"""
import argparse
import json
import os
import shutil
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from src.extract import mp_extract
from src.extract.corpus_cut import cut_segments, save_npz
from src.extract.read_corpus import iter_labels, video_member
from src.extract.to_common import mediapipe_to_common
from src.utils import read_csv, write_csv

TEMP_DIR = Path("data/raw/corpus/_extract")
ERROR_COLUMNS = ["sentence_id", "video_path", "error"]


def sentence_list(zip_path):
    """(sentence_id, 가운데 영상 경로) 목록. 문장이 적은 제공자부터 늘어놓는다.

    중간에 멈춰도 여러 사람의 좌표가 모이게 하려는 순서다. 추출 결과에는 영향이 없다.
    """
    items = [(data["potogrf"]["sl_speaker_id"], data["id"], video_member(name))
             for name, data in iter_labels(zip_path)]
    size = Counter(person for person, _, _ in items)
    items.sort(key=lambda x: (size[x[0]], x[0], x[1]))
    return [(sentence_id, member) for _, sentence_id, member in items]


def video_keypoints(video_path, model_path):
    """영상 하나 -> (공통 좌표 (T, 48, 2), fps). landmarker는 영상마다 새로 만든다."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError("영상을 열지 못함")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps > 0:
            raise ValueError(f"fps를 알 수 없음: {fps}")
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw, size = [], None
        with mp_extract.create_landmarker(model_path) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                size = (frame.shape[1], frame.shape[0])
                raw.append(mp_extract.extract_frame(landmarker, frame,
                                                    int(len(raw) * 1000 / fps)))
    finally:
        capture.release()
    if not raw:
        raise ValueError("읽은 프레임이 없음")
    if expected > 0 and len(raw) < 0.95 * expected:
        raise ValueError(f"프레임을 끝까지 읽지 못함: {len(raw)}/{expected}")
    return mediapipe_to_common(np.stack(raw), *size), fps


def process_one(zip_path, member, out_path, model_path, extractor=video_keypoints):
    """zip에서 영상 하나를 꺼내 좌표를 저장하고 영상은 지운다. (프레임 수, 오류 문자열)."""
    video = TEMP_DIR / f"video_{os.getpid()}.mp4"
    try:
        video.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z, z.open(member) as src, open(video, "wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        kp, fps = extractor(video, model_path)
        save_npz(out_path, kp, fps)
        return len(kp), ""
    except Exception as e:  # 영상 하나가 실패해도 나머지는 계속한다
        return 0, f"{type(e).__name__}: {e}"
    finally:
        video.unlink(missing_ok=True)


def run_sentences(jobs, out_dir, model_path, workers=1, extractor=video_keypoints, log=print):
    """jobs: (zip 경로, sentence_id, 영상 경로). 없는 문장만 처리하고 실패 목록을 돌려준다."""
    out_dir = Path(out_dir)
    todo = [j for j in jobs if not (out_dir / f"{j[1]}.npz").is_file()]
    log(f"대상 {len(jobs)}개, 이미 있음 {len(jobs) - len(todo)}개, 처리할 것 {len(todo)}개 "
        f"(동시 {workers}개)")
    errors, frames, started = [], 0, time.perf_counter()

    def args_for(job):
        return job[0], job[2], out_dir / f"{job[1]}.npz", model_path, extractor

    def record(done, job, result):
        nonlocal frames
        count, error = result
        frames += count
        if error:
            errors.append({"sentence_id": job[1], "video_path": job[2], "error": error})
            log(f"  실패: {job[1]} {error}")
        if done % 20 == 0 or done == len(todo):
            elapsed = time.perf_counter() - started
            left = elapsed / done * (len(todo) - done) / 3600
            log(f"  {done}/{len(todo)}  경과 {elapsed / 3600:.2f}시간, "
                f"남은 시간 약 {left:.1f}시간, 실패 {len(errors)}")

    if workers <= 1:
        for done, job in enumerate(todo, 1):
            record(done, job, process_one(*args_for(job)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(process_one, *args_for(job)): job for job in todo}
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    record(done, futures[future], future.result())
            except KeyboardInterrupt:
                pool.shutdown(cancel_futures=True)
                raise
    elapsed = time.perf_counter() - started
    if todo:
        log(f"끝: {len(todo) - len(errors)}개 저장, 실패 {len(errors)}개, 프레임 {frames}개, "
            f"{elapsed:.0f}초 (영상 하나당 {elapsed / len(todo):.1f}초)")
    return errors


def cmd_sentences(args):
    if not Path(args.model).is_file():
        raise FileNotFoundError(f"MediaPipe 모델 파일이 없음: {args.model}")
    jobs = [(zip_path, sentence_id, member)
            for zip_path in args.zip for sentence_id, member in sentence_list(zip_path)]
    if args.limit:
        jobs = jobs[:args.limit]
    errors = run_sentences(jobs, args.out, args.model, args.workers)
    write_csv(args.errors, ERROR_COLUMNS, errors)
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    if errors:
        print(f"실패 목록 -> {args.errors} (같은 명령을 다시 실행하면 실패한 것만 다시 시도)")


def cmd_cut(args):
    count, waiting, errors = cut_segments(
        read_csv(args.segments)[1], args.sentences, args.keypoints, args.index, args.root)
    for line in errors:
        print(f"[실패] {line}")
    print(f"구간 {count}개 저장 -> {args.index}")
    print(f"문장 좌표가 아직 없는 구간 {waiting}개, 자르지 못한 구간 {len(errors)}개")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sentences", help="문장 전체 좌표 추출")
    p.add_argument("--zip", nargs="+", required=True, help="적은 순서대로 처리")
    p.add_argument("--out", default="data/corpus/sentences")
    p.add_argument("--model", default=mp_extract.DEFAULT_MODEL)
    p.add_argument("--errors", default="data/corpus/extract_errors.csv")
    p.add_argument("--workers", type=int, default=1, help="동시에 처리할 영상 수")
    p.add_argument("--limit", type=int, help="앞에서 몇 개만 (시험용)")
    p.set_defaults(func=cmd_sentences)

    p = sub.add_parser("cut", help="segments.csv대로 잘라 공통 형식으로 저장")
    p.add_argument("--segments", default="data/corpus/segments.csv")
    p.add_argument("--sentences", default="data/corpus/sentences")
    p.add_argument("--keypoints", default="data/keypoints")
    p.add_argument("--index", default="data/keypoints/index.csv")
    p.add_argument("--root", default=".")
    p.set_defaults(func=cmd_cut)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, zipfile.BadZipFile, json.JSONDecodeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
