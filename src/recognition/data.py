"""index.csv와 분할 파일에서 학습에 쓸 좌표를 읽는다."""
import numpy as np

from src.extract.make_split import read_split
from src.preprocess.normalize import preprocess_with_config
from src.utils import load_config, read_csv


def select_rows(rows, assignment, split, words):
    """해당 분할 사람의, 단어 목록에 있는 줄만. 분할에 없는 사람은 쓰지 않는다."""
    wanted = set(words)
    return [r for r in rows
            if r["word"] in wanted and assignment.get((r["source"], r["person_id"])) == split]


def load_arrays(rows, vocab, config):
    """(X, y). X는 (N, seq_len, 96) float32, y는 vocab 안의 번호."""
    index = {word: i for i, word in enumerate(vocab)}
    xs, ys = [], []
    for row in rows:
        with np.load(row["path"]) as f:
            kp = f["kp"]
        try:
            x = preprocess_with_config(kp, config)
        except ValueError:
            continue  # 두 어깨가 한 번도 함께 안 보이는 파일
        xs.append(x.reshape(len(x), -1))
        ys.append(index[row["word"]])
    if not xs:
        raise ValueError("읽은 샘플이 없음")
    if len(xs) < len(rows):
        print(f"정규화할 수 없어 뺀 샘플: {len(rows) - len(xs)}개")
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_dataset(split, words, index_path="data/keypoints/index.csv",
                 split_path="data/splits/split_v1.csv", sources=None):
    if split not in ("train", "val", "test"):
        raise ValueError(f"split은 train, val, test 중 하나: {split}")
    rows = read_csv(index_path)[1]
    if sources:  # 예: ["aihub"]. 사전학습에 말뭉치가 섞이지 않게 함
        rows = [r for r in rows if r["source"] in sources]
    rows = select_rows(rows, read_split(split_path), split, words)
    return load_arrays(rows, words, load_config())


def read_words(path):
    """한 줄에 단어 하나인 글자 파일."""
    with open(path, encoding="utf-8-sig") as f:
        words = [line.strip() for line in f if line.strip()]
    if len(words) != len(set(words)):
        raise ValueError("단어 목록에 같은 단어가 두 번 있음")
    return words
