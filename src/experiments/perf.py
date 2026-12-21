"""서비스 검증(실시간 속도): 단계별 시간을 재고 중앙값(p50)과 느린 쪽 10%(p90)로 정리한다.

한 줄 = 측정 한 번. 열: run_id, date, stage, value, unit, warmup, note
stage 이름: extract_ms(좌표 추출, 프레임당), fps(초당 처리 화면 수), recognize_ms(인식, predict_ensemble이 돌려준 값),
            server_ms(서버 지연), llm_first_ms(LLM 첫 글자), llm_total_ms(LLM 전체)
warmup=1인 줄(처음 몇 번, 모델 예열)은 요약에서 뺀다.

하위 명령 (저장소 맨 위 폴더에서)
  probe      웹캠을 켜고 좌표 추출 시간과 fps를 잰다
  recognize  촬영한 좌표로 인식 시간을 잰다
  add        서버 로그나 LLM 시험에서 얻은 값을 직접 적는다
  summary    stage마다 n, 평균, p50, p90
"""
import argparse
import datetime
import time
from pathlib import Path

import numpy as np

from src.utils import read_csv, write_csv

PERF_CSV = "results/perf_runtime.csv"
COLUMNS = ["run_id", "date", "stage", "value", "unit", "warmup", "note"]
UNITS = {"fps": "fps"}
STAGES = ("extract_ms", "fps", "recognize_ms", "server_ms", "llm_first_ms", "llm_total_ms")


def make_rows(run_id, stage, values, warmup=0, note=""):
    unit = UNITS.get(stage, "ms")
    today = datetime.date.today().isoformat()
    return [{"run_id": run_id, "date": today, "stage": stage, "value": round(float(v), 2),
             "unit": unit, "warmup": int(i < warmup), "note": note} for i, v in enumerate(values)]


def append_rows(path, rows):
    old = read_csv(path)[1] if Path(path).is_file() else []
    write_csv(path, COLUMNS, old + rows)


def summarize(rows):
    """stage마다 (n, mean, p50, p90). warmup 줄은 뺀다."""
    out = []
    for stage in sorted({r["stage"] for r in rows}):
        v = [float(r["value"]) for r in rows if r["stage"] == stage and str(r["warmup"]) != "1"]
        if not v:
            continue
        out.append({"stage": stage, "unit": UNITS.get(stage, "ms"), "n": len(v),
                    "mean": round(float(np.mean(v)), 2), "p50": round(float(np.percentile(v, 50)), 2),
                    "p90": round(float(np.percentile(v, 90)), 2)})
    return out


def probe_camera(capture, landmarker, extract, seconds=20, warmup=5, clock=time.perf_counter):
    """capture(.read), landmarker, extract(landmarker, frame, ms)를 받아 (프레임당 추출 ms, fps)를 돌려준다.

    화면에 보여 주지 않고 영상도 저장하지 않는다. 카메라 읽기 시간은 fps에는 들어가고 추출 시간에는 안 들어간다.
    """
    times, start, last_ms = [], clock(), -1
    while clock() - start < seconds:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("카메라에서 화면을 읽지 못함")
        t0 = clock()
        last_ms = max(int((t0 - start) * 1000), last_ms + 1)
        extract(landmarker, frame, last_ms)
        times.append((clock() - t0) * 1000)
    elapsed = clock() - start
    return times, len(times) / elapsed


def cmd_probe(args):
    import cv2

    from src.extract.mp_extract import DEFAULT_MODEL, create_landmarker, extract_frame
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"카메라 {args.camera}번을 열 수 없음 (다른 프로그램이 쓰는지 확인)")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    landmarker = create_landmarker(DEFAULT_MODEL)
    try:
        times, fps = probe_camera(capture, landmarker, extract_frame, args.seconds)
    finally:
        capture.release()
        landmarker.close()
    rows = make_rows(args.run_id, "extract_ms", times, args.warmup, args.note)
    rows += make_rows(args.run_id, "fps", [fps], 0, args.note)
    append_rows(args.csv, rows)
    print(f"프레임 {len(times)}개, fps {fps:.1f}, 추출 p50 {np.percentile(times[args.warmup:], 50):.1f}ms")


def cmd_recognize(args):
    from src.experiments.service_eval import cut_clip
    from src.extract.to_common import mediapipe_to_common
    from src.record.storage import TeamStore
    from src.recognition.predict import predict_ensemble
    store = TeamStore(args.root)
    clips = []
    for r in store.rows()[:args.samples]:
        with np.load(store.root / r["path"]) as f:
            kp = mediapipe_to_common(f["raw"], int(f["width"]), int(f["height"]))
            clip = cut_clip(kp, float(f["fps"]))
        if clip is not None:
            clips.append(clip)
    if not clips:
        raise SystemExit("잴 수 있는 샘플이 없음")
    values = [predict_ensemble(clips[i % len(clips)], None, args.recipe)["latency_ms"]
              for i in range(args.repeats)]
    append_rows(args.csv, make_rows(args.run_id, "recognize_ms", values, args.warmup, args.note))
    print(f"{len(values)}번 측정 (처음 {args.warmup}번은 예열)")


def cmd_add(args):
    if args.stage not in STAGES:
        raise SystemExit(f"stage는 {', '.join(STAGES)} 중 하나")
    values = [float(v) for v in args.values.split(",") if v.strip()]
    append_rows(args.csv, make_rows(args.run_id, args.stage, values, args.warmup, args.note))
    print(f"{args.stage} {len(values)}개 추가")


def cmd_summary(args):
    rows = summarize(read_csv(args.csv)[1])
    write_csv(args.out, ["stage", "unit", "n", "mean", "p50", "p90"], rows)
    for r in rows:
        print(f"{r['stage']:<14} n={r['n']:<4} p50={r['p50']} p90={r['p90']} {r['unit']}")
    print(f"저장: {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=PERF_CSV)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--run-id", required=True, help="예: 1215_laptopA_run1 (노트북, 조명, 거리, 회차를 적어 둔다)")
        p.add_argument("--warmup", type=int, default=5, help="앞의 몇 개를 예열로 뺄지")
        p.add_argument("--note", default="")
    p = sub.add_parser("probe")
    common(p)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("recognize")
    common(p)
    p.add_argument("--root", default="data/service_eval")
    p.add_argument("--recipe", default="models/v2_ensemble.json")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.set_defaults(fn=cmd_recognize)
    p = sub.add_parser("add")
    common(p)
    p.add_argument("--stage", required=True)
    p.add_argument("--values", required=True, help="쉼표로 구분한 숫자. 예: 410,388,402")
    p.set_defaults(fn=cmd_add, warmup=0)
    p = sub.add_parser("summary")
    p.add_argument("--out", default="results/perf_runtime_summary.csv")
    p.set_defaults(fn=cmd_summary)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
