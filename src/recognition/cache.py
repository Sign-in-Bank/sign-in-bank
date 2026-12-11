"""전처리한 샘플을 파일로 저장해 두고 다시 쓴다.

샘플 하나(sample_id)마다 전처리한 배열 또는 제외 이유를 저장한다. 파일 이름에
전처리 설정과 자르기 값의 해시가 들어가서, 그 값이 바뀌면 새 파일에서 처음부터
만든다. 목록표가 바뀌어도 이미 있는 sample_id는 그대로 쓰고 없는 것만 새로 만든다.
"""
import hashlib
import json
import os

import numpy as np

LOADER_VERSION = 1  # 읽는 규칙을 바꾸면 올린다


def cache_key(config, params):
    text = json.dumps({"v": LOADER_VERSION, "config": config, "params": params},
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


class SampleCache:
    def __init__(self, path):
        self.path = path
        self.ok, self.bad, self.dirty = {}, {}, False
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as f:
                self.ok = dict(zip(f["ok_ids"].tolist(), f["X"]))
                self.bad = dict(zip(f["bad_ids"].tolist(), f["bad_reasons"].tolist()))

    def get(self, sample_id):
        """('ok', 배열) 또는 ('bad', 제외 이유). 없으면 None."""
        if sample_id in self.ok:
            return "ok", self.ok[sample_id]
        if sample_id in self.bad:
            return "bad", self.bad[sample_id]
        return None

    def put_ok(self, sample_id, x):
        self.ok[sample_id], self.dirty = x, True

    def put_bad(self, sample_id, reason):
        self.bad[sample_id], self.dirty = reason, True

    def save(self):
        if not self.dirty:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        ids = sorted(self.ok)
        X = (np.stack([self.ok[i] for i in ids]) if ids
             else np.zeros((0, 1, 1), np.float32))
        bad_ids = sorted(self.bad)
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, ok_ids=np.array(ids, dtype=str), X=X,
                 bad_ids=np.array(bad_ids, dtype=str),
                 bad_reasons=np.array([self.bad[i] for i in bad_ids], dtype=str))
        os.replace(tmp, self.path)
        self.dirty = False
