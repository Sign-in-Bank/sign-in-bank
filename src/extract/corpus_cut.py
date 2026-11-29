"""문장 전체 좌표를 구간표대로 잘라 공통 형식(npz와 index.csv)으로 저장한다."""
import math
import os
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.extract.check_outputs import INDEX_COLUMNS
from src.utils import read_csv, write_csv

VIEW = "center"


def save_npz(path, kp, fps):
    """쓰다가 멈춰도 반쪽 파일이 남지 않게 임시 이름으로 쓴 뒤 바꾼다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, kp=kp, fps=fps)
    os.replace(part, path)


def slice_segment(kp, fps, start_sec, end_sec):
    """문장 좌표에서 [start_sec, end_sec]에 걸친 프레임. 영상 끝을 넘으면 끝까지만."""
    first = max(0, math.floor(start_sec * fps))
    stop = min(len(kp), math.ceil(end_sec * fps) + 1)
    if first >= stop:
        raise ValueError(f"구간이 영상 밖: {start_sec}~{end_sec}초, 프레임 {len(kp)}개")
    return kp[first:stop]


def sentence_of(sample_id):
    """corpus_{sentence_id}_{번호} -> sentence_id."""
    return sample_id[len("corpus_"):].rsplit("_", 1)[0]


def cut_segments(segment_rows, sentence_dir, keypoints_dir, index_path, root="."):
    """좌표가 있는 문장의 구간을 자른다. (저장 수, 좌표가 아직 없는 구간 수, 실패 목록)."""
    sentence_dir = Path(sentence_dir)
    ready = {p.stem for p in sentence_dir.glob("*.npz")}
    out_dir = Path(keypoints_dir) / "corpus"
    by_sentence = {}
    for r in segment_rows:
        by_sentence.setdefault(r["sentence_id"], []).append(r)

    new_rows, errors = [], []
    waiting = sum(len(v) for k, v in by_sentence.items() if k not in ready)
    for sentence_id in sorted(set(by_sentence) & ready):
        with np.load(sentence_dir / f"{sentence_id}.npz") as data:
            kp, fps = data["kp"], float(data["fps"])
        if kp.ndim != 3 or kp.shape[1:] != (J.N_JOINTS, 2):
            raise ValueError(f"문장 좌표 모양이 다름: {sentence_id} {kp.shape}")
        for r in by_sentence[sentence_id]:
            try:
                part = slice_segment(kp, fps, float(r["start_sec"]), float(r["end_sec"]))
            except ValueError as e:
                errors.append(f"{r['sample_id']}: {e}")
                continue
            path = out_dir / f"{r['sample_id']}.npz"
            save_npz(path, part, fps)
            new_rows.append({
                "sample_id": r["sample_id"], "source": "corpus", "person_id": r["person_id"],
                "word": r["word"], "view": VIEW, "n_frames": str(len(part)),
                "path": path.resolve().relative_to(Path(root).resolve()).as_posix(),
            })
    _update_index(index_path, out_dir, ready, new_rows)
    return len(new_rows), waiting, errors


def _update_index(index_path, out_dir, ready, new_rows):
    """좌표가 있는 문장의 줄은 새로 쓴다. 다른 출처와 다른 사람이 처리한 문장의 줄은 남긴다."""
    old = read_csv(index_path)[1] if Path(index_path).is_file() else []
    kept, replaced = [], []
    for r in old:
        mine = r["source"] == "corpus" and sentence_of(r["sample_id"]) in ready
        (replaced if mine else kept).append(r)
    keep_ids = {r["sample_id"] for r in new_rows}
    for r in replaced:
        if r["sample_id"] not in keep_ids:  # 대응표에서 빠진 구간의 파일은 지운다
            (out_dir / f"{r['sample_id']}.npz").unlink(missing_ok=True)
    write_csv(index_path, INDEX_COLUMNS, kept + new_rows)
