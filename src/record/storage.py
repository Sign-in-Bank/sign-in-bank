"""팀 촬영 원좌표(npz)와 index.csv를 저장하고 지운다. 영상은 저장하지 않는다."""
import re
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.utils import read_csv, write_csv

INDEX_COLUMNS = ["sample_id", "person_id", "word", "condition", "rep", "n_frames", "path"]
PERSON_PATTERN = re.compile(r"P\d{2}")
CONDITION_PATTERN = re.compile(r"[a-z0-9_]+")
WORD_PATTERN = re.compile(r"[0-9A-Za-z가-힣]+")


class TeamStore:
    def __init__(self, root="data/team"):
        self.root = Path(root)
        self.raw_dir = self.root / "raw"
        self.index_path = self.root / "index.csv"

    def rows(self):
        if not self.index_path.is_file():
            return []
        return read_csv(self.index_path)[1]

    def _write_index(self, rows):
        """임시 파일에 다 쓴 뒤 바꿔치기해서, 중간에 멈춰도 목록이 깨지지 않게 한다."""
        temp = self.index_path.with_suffix(".tmp")
        write_csv(temp, INDEX_COLUMNS, rows)
        temp.replace(self.index_path)

    def _npz_path(self, person_id, word, condition, rep):
        return self.raw_dir / f"{person_id}_{word}_{condition}_{rep:02d}.npz"

    def next_rep(self, person_id, word, condition):
        """이미 있는 번호 다음 번호. 다시 실행해도 기존 파일을 덮어쓰지 않는다."""
        reps = [
            int(r["rep"]) for r in self.rows()
            if (r["person_id"], r["word"], r["condition"]) == (person_id, word, condition)
        ]
        rep = max(reps, default=0) + 1
        while self._npz_path(person_id, word, condition, rep).exists():
            rep += 1
        return rep

    def count(self, person_id, word, condition):
        return sum(
            (r["person_id"], r["word"], r["condition"]) == (person_id, word, condition)
            for r in self.rows()
        )

    def save(self, raw, fps, width, height, word, person_id, condition):
        """원좌표를 저장하고 index.csv에 한 줄을 더한다. 추가한 행을 돌려준다."""
        validate_labels(person_id, condition, [word])
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != (J.MP_RAW_POINTS, 3) or raw.shape[0] < 1:
            raise ValueError(f"raw 모양은 (T, 75, 3)이어야 함: {raw.shape}")
        if not fps > 0:
            raise ValueError(f"fps는 0보다 커야 함: {fps}")

        rep = self.next_rep(person_id, word, condition)
        path = self._npz_path(person_id, word, condition, rep)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, raw=raw, fps=float(fps), width=int(width), height=int(height),
                 word=word, person_id=person_id, condition=condition)
        row = {
            "sample_id": f"team_{path.stem}", "person_id": person_id, "word": word,
            "condition": condition, "rep": str(rep), "n_frames": str(len(raw)),
            # index.csv에서 data/team 폴더의 위치와 상관없이 읽을 수 있게 폴더 기준 상대 경로로 둔다.
            "path": path.relative_to(self.root).as_posix(),
        }
        try:
            self._write_index(self.rows() + [row])
        except OSError:  # 예: 엑셀이 index.csv를 열어 둔 상태
            path.unlink()
            raise
        return row

    def delete(self, sample_id):
        """잘못 찍은 것 하나를 파일과 목록에서 지운다."""
        rows = self.rows()
        targets = [r for r in rows if r["sample_id"] == sample_id]
        if not targets:
            raise KeyError(sample_id)
        self._write_index([r for r in rows if r["sample_id"] != sample_id])
        (self.root / targets[0]["path"]).unlink(missing_ok=True)


def validate_labels(person_id, condition, words):
    """파일 이름에 들어가는 값을 검사한다. 사람은 이름 대신 번호만 받는다."""
    if not PERSON_PATTERN.fullmatch(person_id):
        raise ValueError(f"사람 번호는 P01 같은 형식 (이름 금지): {person_id}")
    if not CONDITION_PATTERN.fullmatch(condition):
        raise ValueError(f"촬영 조건은 영어 소문자, 숫자, _만: {condition}")
    for word in words:
        if not WORD_PATTERN.fullmatch(word):
            raise ValueError(f"단어에는 한글, 영문, 숫자만 (띄어쓰기 없이): {word!r}")
