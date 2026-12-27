"""팀 촬영 원좌표를 공통 형식으로 바꾼다.

실행: python -m src.extract.team_to_common
data/keypoints/index.csv에서 team 줄만 새로 쓰고, 다른 출처의 줄은 그대로 둔다.
"""
import argparse
from pathlib import Path

import numpy as np

from src.extract.check_outputs import INDEX_COLUMNS
from src.extract.to_common import mediapipe_to_common
from src.record.storage import TeamStore
from src.utils import read_csv, write_csv


def convert_team(team_dir="data/team", keypoints_dir="data/keypoints", root="."):
    """바꾼 샘플 수를 돌려준다. path 열은 root 기준 상대 경로로 적는다."""
    store = TeamStore(team_dir)
    rows = store.rows()
    if not rows:
        raise ValueError(f"팀 촬영 목록이 비어 있음: {store.index_path}")
    out_dir = Path(keypoints_dir) / "team"
    out_dir.mkdir(parents=True, exist_ok=True)

    new_rows = []
    for row in rows:
        with np.load(store.root / row["path"]) as data:
            kp = mediapipe_to_common(data["raw"], int(data["width"]), int(data["height"]))
            fps = float(data["fps"])
        path = out_dir / f"{row['sample_id']}.npz"
        np.savez(path, kp=kp, fps=fps)
        new_rows.append({
            "sample_id": row["sample_id"], "source": "team",
            "person_id": f"team_{row['person_id']}", "word": row["word"],
            "view": row["condition"], "n_frames": str(len(kp)),
            "path": path.resolve().relative_to(Path(root).resolve()).as_posix(),
        })

    # 녹화에서 지운 샘플의 변환 파일은 남기지 않는다.
    keep = {f"{r['sample_id']}.npz" for r in new_rows}
    for stale in out_dir.glob("team_*.npz"):
        if stale.name not in keep:
            stale.unlink()

    index_path = Path(keypoints_dir) / "index.csv"
    others = []
    if index_path.is_file():
        others = [r for r in read_csv(index_path)[1] if r["source"] != "team"]
    write_csv(index_path, INDEX_COLUMNS, others + new_rows)
    return len(new_rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", default="data/team")
    parser.add_argument("--keypoints", default="data/keypoints")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    try:
        count = convert_team(args.team, args.keypoints, args.root)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    print(f"팀 촬영 {count}개를 공통 형식으로 바꿈")


if __name__ == "__main__":
    main()
