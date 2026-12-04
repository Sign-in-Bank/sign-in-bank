"""
이미 만든 AI Hub 결과의 라벨 구간(meta.csv)과 npz의 fps를 새 규칙으로 고친다.
원본 zip은 필요 없다. 좌표(kp)는 바꾸지 않는다.

규칙 (aihub_keypoints.sample_fps와 같음)
  - 프레임 번호가 띄엄띄엄인 샘플: 30fps
  - 번호가 이어지고 '프레임 수 / 영상 길이'가 15~33: 30fps
  - 번호가 이어지고 그 밖 (예: 10, 35): '프레임 수 / 영상 길이'

⚠️ aihub_keypoints가 돌아가는 중에는 실행하지 말 것 (같은 meta.csv를 씀)

실행 (sign-in-bank 폴더에서):
    python -m src.extract.fix_label_frames
여러 번 실행해도 결과는 같다.
"""
import csv
import os

import numpy as np

from src.extract.aihub_keypoints import (FPS, INDEX, LABEL_DIR, META, META_FIELDS,
                                         label_frames, read_csv, sample_fps)


def main():
    if not os.path.exists(META):
        raise SystemExit(f"meta.csv가 없어요: {META}")
    labels = {(r["word_id"], r["person_id"], r["view"]): r
              for r in read_csv(os.path.join(LABEL_DIR, "word_labels.csv"))}
    index = {r["sample_id"]: r for r in read_csv(INDEX)}
    meta = read_csv(META)

    changed_frames = changed_fps = missing = 0
    by_fps = {"30": 0, "다른 값": 0}
    print(f"샘플 {len(meta):,}개 확인 중 ...")
    for i, r in enumerate(meta, 1):
        if i % 20000 == 0:
            print(f"  {i:,} / {len(meta):,}  (npz fps 고친 것 {changed_fps:,}개)")
        lab = labels.get((r["word_id"], r["person_id"], r["view"]))
        idx = index.get(r["sample_id"])
        if lab is None or idx is None:
            missing += 1
            continue
        n_frames = int(idx["n_frames"])
        fps = sample_fps(int(r["n_json"]), n_frames, float(lab["duration"] or 0))
        s, e, over = label_frames(float(lab["start"]), float(lab["end"]), fps, n_frames)
        by_fps["30" if fps == FPS else "다른 값"] += 1

        if (str(s), str(e)) != (str(r["label_start_frame"]), str(r["label_end_frame"])):
            changed_frames += 1
        r["label_start_frame"], r["label_end_frame"] = s, e
        r["label_fps"] = round(fps, 3)

        flags = [f for f in (r.get("flags") or "").split() if f != "end_over"]
        if over:
            flags.append("end_over")
        r["flags"] = " ".join(flags)

        # 30fps 샘플은 옛 코드도 새 코드도 fps=30으로 저장했으므로 열어 볼 필요가 없다.
        # 30이 아닌 샘플만 열어서 확인한다 (전부 열면 Windows에서 아주 느림)
        path = idx["path"]
        if fps != FPS and os.path.exists(path):
            with np.load(path) as z:
                kp, old = z["kp"], float(z["fps"])
            if abs(old - fps) > 1e-3:
                np.savez_compressed(path, kp=kp, fps=np.float32(fps))
                changed_fps += 1

    tmp = META + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(meta)
    os.replace(tmp, META)

    print(f"샘플 {len(meta):,}개 (라벨이나 목록표에서 못 찾은 것 {missing}개)")
    print(f"쓴 fps: 30 = {by_fps['30']:,}개, 다른 값 = {by_fps['다른 값']:,}개")
    print(f"라벨 구간이 바뀐 샘플: {changed_frames:,}개 / npz fps를 고친 샘플: {changed_fps:,}개")
    print(f"end_over 표시: {sum('end_over' in (r.get('flags') or '') for r in meta):,}개")


if __name__ == "__main__":
    main()
