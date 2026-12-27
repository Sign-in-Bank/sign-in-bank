"""
AI Hub 수어 영상(datasetkey 103) 단어 키포인트 읽기 -> 공통 48관절 좌표 (가이드라인 4-3)

- 키포인트 zip을 풀지 않고 읽는다. 폴더(단어 x 각도) 하나 = 샘플 하나.
- OpenPose BODY_25와 양손 21점에서 공통 48관절을 고른다 (번호는 joints.py).
- 신뢰도가 0인 점은 NaN. 좌표는 정규화하지 않은 픽셀 값 (1920x1080 기준).
- 영상 전체를 저장하고, 라벨의 수어 구간은 meta.csv에 프레임 번호로 적는다.
  (구간 여유 margin을 나중에 바꿔도 다시 처리할 필요가 없게)
- 대부분 30fps지만, 프레임 번호가 이어지는데 1초에 15장 미만이나 33장 초과인 샘플은
  '프레임 수 / 영상 길이'를 fps로 쓴다 (npz의 fps, meta.csv의 label_fps).
  이미 만든 결과는 python -m src.extract.fix_label_frames 로 고친다.

필요: data/aihub/word_labels.csv, word_list.csv, label_issues.csv
      (python -m src.extract.aihub_labels 결과)

실행 (sign-in-bank 폴더에서):
    python -m src.extract.aihub_keypoints --limit 20      # 먼저 20개만 시험
    python -m src.extract.aihub_keypoints                 # data/raw/aihub의 키포인트 zip 전부
    python -m src.extract.aihub_keypoints 경로/09_real_word_keypoint.zip

결과 (data/ 아래라 GitHub에 올라가지 않음):
    data/keypoints/aihub/{sample_id}.npz   kp (T, 48, 2) float32, fps
    data/keypoints/index.csv               공통 목록표 (가이드라인 4-3 열)
    data/keypoints/aihub/meta.csv          AI Hub 전용 정보 (단어 번호, 라벨 구간, 문제 표시)

이미 만든 npz는 건너뛴다 (--overwrite로 다시 만들기). 중간에 멈춰도 다시 실행하면 이어서 한다.

meta.csv의 flags (2026-12-02 09번 확인 기준)
    not_from_zero   프레임 번호가 0부터 시작하지 않음 (앞 프레임은 NaN)
    gap             프레임 번호가 중간에 빠짐 (빠진 프레임은 NaN)
    fps_mismatch    프레임 수 / 영상 길이가 30 근처가 아님 (예: 10)
    end_over        라벨 끝이 마지막 프레임보다 뒤 (마지막 프레임으로 자름)
    label_issue     이 사람의 라벨이 다른 단어로 적힘 (label_issues.csv)
    nan_heavy       NaN이 절반 넘음
    label_alias     02번 라벨 중 사람 번호가 REAL25로 적힌 55단어(275개)를 P02 라벨로 대신 씀 (아래 LABEL_PERSON_ALIAS)
"""
import argparse
import csv
import glob
import json
import os
import re
import time
import zipfile
from collections import Counter, defaultdict

import numpy as np

from src.extract import joints

RAW_DIR = os.environ.get("AIHUB_KEYPOINT_DIR", os.path.join("data", "raw", "aihub"))
LABEL_DIR = os.path.join("data", "aihub")
OUT_DIR = os.path.join("data", "keypoints", "aihub")
INDEX = os.path.join("data", "keypoints", "index.csv")
META = os.path.join(OUT_DIR, "meta.csv")

FPS = 30.0
FPS_OK = (27.0, 33.0)
# 프레임 번호가 이어지는 샘플에서 '프레임 수 / 영상 길이'가 이 범위 밖이면
# 그 값을 실제 fps로 본다 (손 움직임으로 확인, 2026-12-04: 10fps 샘플과 P11의 35fps 샘플)
# 범위 안(15~33)은 30fps로 두는 쪽이 라벨과 더 잘 맞았다
FPS_TRUST = (15.0, 33.0)
SAVE_EVERY = 500  # 이만큼 처리할 때마다 표를 저장 (중간에 멈춰도 덜 잃게)

# 예: 09/NIA_SL_WORD0001_REAL09_F   (가끔 REAL09_U_D 처럼 _U가 더 붙음)
DIR_RE = re.compile(r"NIA_SL_WORD(\d+)_REAL(\d+)(?:_[A-Z])?_([A-Z])$")
FRAME_RE = re.compile(r"_(\d+)_keypoints\.json$")

INDEX_FIELDS = ["sample_id", "source", "person_id", "word", "view", "n_frames", "path"]
META_FIELDS = ["sample_id", "word_id", "word", "person_id", "view", "zip_file", "n_json",
               "label_fps", "label_start_frame", "label_end_frame", "flags"]

BODY_SLOTS = list(range(len(joints.OPENPOSE_BODY)))  # 공통 0~5

# 02번 라벨 중 55단어(275개)는 사람 번호가 REAL25로 적혀 있다 (aihub_labels.py의 알려진 라벨 문제).
# 키포인트 zip에서는 같은 묶음 이름이 REAL02이므로, P02 라벨이 없을 때만 P25 라벨을 찾는다.
# 같은 사람인지 영상으로 확인한 것은 아니라서, 이렇게 쓴 샘플은 meta의 flags에 label_alias로 표시한다.
LABEL_PERSON_ALIAS = {"aihub_P02": "aihub_P25"}


# ---------- 표 읽기/쓰기 ----------

def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def merge_write(path, new_rows, fields, key="sample_id"):
    """기존 표에서 같은 key 줄은 새 줄로 바꾸고, 나머지는 그대로 둔다"""
    rows = {r[key]: r for r in read_csv(path)}
    for r in new_rows:
        rows[r[key]] = r
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])
    os.replace(tmp, path)


def load_labels():
    labels = {(r["word_id"], r["person_id"], r["view"]): r
              for r in read_csv(os.path.join(LABEL_DIR, "word_labels.csv"))}
    names = {r["word_id"]: r["name"] for r in read_csv(os.path.join(LABEL_DIR, "word_list.csv"))}
    issues = {(r["word_id"], r["person_id"])
              for r in read_csv(os.path.join(LABEL_DIR, "label_issues.csv"))}
    if not labels or not names:
        raise SystemExit("라벨 결과가 없어요. 먼저 python -m src.extract.aihub_labels 를 실행하세요.")
    return labels, names, issues


# ---------- 좌표 변환 ----------

def load_json(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def get_person(data):
    """AI Hub는 people이 리스트가 아니라 객체 하나 (리스트여도 처리)"""
    p = (data or {}).get("people")
    if isinstance(p, list):
        return p[0] if p else None
    return p if isinstance(p, dict) else None


def points(values, n):
    """[x, y, c, x, y, c, ...] -> (n, 3). 모자라면 NaN"""
    out = np.full((n, 3), np.nan, np.float32)
    if values:
        arr = np.asarray(values, np.float32).reshape(-1, 3)[:n]
        out[: len(arr)] = arr
    return out


def sample_fps(n_json, n_frames, duration):
    """라벨 시간을 프레임으로 바꿀 때 쓸 fps.
    번호가 띄엄띄엄(n_json < n_frames)이면 번호가 30fps 기준이라 30.
    번호가 이어지면 '프레임 수 / 영상 길이'가 FPS_TRUST 밖일 때만 그 값을 쓴다."""
    if duration <= 0 or n_json < n_frames:
        return FPS
    est = n_json / duration
    if FPS_TRUST[0] <= est <= FPS_TRUST[1]:
        return FPS
    return est


def label_frames(start, end, fps, n_frames):
    """라벨의 시작·끝(초) -> 프레임 번호. 끝이 넘치면 마지막 프레임으로 자르고 end_over 여부도 돌려준다"""
    s = int(round(start * fps))
    e = int(round(end * fps))
    over = e > n_frames - 1
    s = min(max(s, 0), n_frames - 1)
    e = min(max(e, s), n_frames - 1)
    return s, e, over


def to_common(person):
    """OpenPose 한 프레임 -> 공통 48관절 (48, 2). 신뢰도 0은 NaN"""
    body = points(person.get("pose_keypoints_2d"), joints.OPENPOSE_N_BODY)
    left = points(person.get("hand_left_keypoints_2d"), joints.N_HAND)
    right = points(person.get("hand_right_keypoints_2d"), joints.N_HAND)

    out = np.full((joints.N_JOINTS, 3), np.nan, np.float32)
    out[BODY_SLOTS] = body[list(joints.OPENPOSE_BODY)]
    out[joints.LEFT_HAND] = left
    out[joints.RIGHT_HAND] = right

    xy = out[:, :2].copy()
    conf = out[:, 2]
    xy[~(conf > 0)] = np.nan  # 0이거나 NaN이면 값 없음
    return xy


# ---------- zip 하나 처리 ----------

def process_zip(path, labels, names, issues, overwrite=False, limit=None):
    zip_name = os.path.basename(path)
    by_dir = defaultdict(list)
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if not info.is_dir() and info.filename.endswith("_keypoints.json"):
                by_dir[os.path.dirname(info.filename)].append(info)

        dirs = sorted(by_dir)
        if limit:
            dirs = dirs[:limit]
        print(f"{zip_name}: 묶음 {len(dirs):,}개")

        os.makedirs(OUT_DIR, exist_ok=True)
        index_rows, meta_rows = [], []
        stats = Counter()
        flag_counts = Counter()
        t0 = time.time()

        for n, d in enumerate(dirs, 1):
            m = DIR_RE.search(os.path.basename(d))
            if not m:
                stats["이름 규칙 밖"] += 1
                continue
            word_no, person_no, view = m.groups()
            word_id = f"WORD{word_no}"
            person_id = f"aihub_P{int(person_no):02d}"
            sample_id = f"{person_id}_{word_id}_{view}"
            npz_path = os.path.join(OUT_DIR, f"{sample_id}.npz")

            lab = labels.get((word_id, person_id, view))
            aliased = False
            if lab is None and person_id in LABEL_PERSON_ALIAS:
                lab = labels.get((word_id, LABEL_PERSON_ALIAS[person_id], view))
                aliased = lab is not None
            if lab is None:
                stats["라벨 없음"] += 1
                continue
            if lab["usable"] != "Y":
                stats["라벨 비어 있음"] += 1
                continue
            if os.path.exists(npz_path) and not overwrite:
                stats["이미 있음"] += 1
                continue

            frames = []
            for info in by_dir[d]:
                fm = FRAME_RE.search(info.filename)
                if fm:
                    frames.append((int(fm.group(1)), info))
            if not frames:
                stats["프레임 없음"] += 1
                continue
            frames.sort(key=lambda x: x[0])
            first, last = frames[0][0], frames[-1][0]
            T = last + 1  # 라벨 시간과 맞추려고 0번 프레임부터 자리를 둠

            kp = np.full((T, joints.N_JOINTS, 2), np.nan, np.float32)
            bad_json = 0
            for idx, info in frames:
                person = get_person(load_json(zf.read(info)))
                if person is None:
                    bad_json += 1
                    continue
                kp[idx] = to_common(person)

            flags = []
            if first != 0:
                flags.append("not_from_zero")
            if len(frames) != last - first + 1:
                flags.append("gap")
            dur = float(lab["duration"] or 0)
            if dur > 0 and not (FPS_OK[0] <= len(frames) / dur <= FPS_OK[1]):
                flags.append("fps_mismatch")
            fps = sample_fps(len(frames), T, dur)
            start_f, end_f, over = label_frames(float(lab["start"]), float(lab["end"]), fps, T)
            if over:
                flags.append("end_over")
            if (word_id, person_id) in issues:
                flags.append("label_issue")
            if aliased:
                flags.append("label_alias")
            if np.isnan(kp).mean() > 0.5:
                flags.append("nan_heavy")
            if bad_json:
                flags.append(f"bad_json{bad_json}")
            for f in flags:
                flag_counts[f] += 1

            np.savez_compressed(npz_path, kp=kp, fps=np.float32(fps))
            word = names.get(word_id, lab["name"])
            index_rows.append({
                "sample_id": sample_id, "source": "aihub", "person_id": person_id,
                "word": word, "view": view, "n_frames": T,
                "path": npz_path.replace(os.sep, "/"),
            })
            meta_rows.append({
                "sample_id": sample_id, "word_id": word_id, "word": word,
                "person_id": person_id, "view": view, "zip_file": zip_name,
                "n_json": len(frames), "label_fps": round(fps, 3), "label_start_frame": start_f,
                "label_end_frame": end_f, "flags": " ".join(flags),
            })
            stats["저장"] += 1

            if len(index_rows) >= SAVE_EVERY:
                merge_write(INDEX, index_rows, INDEX_FIELDS)
                merge_write(META, meta_rows, META_FIELDS)
                index_rows, meta_rows = [], []
            if n % 500 == 0:
                rate = n / (time.time() - t0)
                left = (len(dirs) - n) / rate / 60
                print(f"  {n:,} / {len(dirs):,}  (남은 시간 약 {left:.0f}분)")

        merge_write(INDEX, index_rows, INDEX_FIELDS)
        merge_write(META, meta_rows, META_FIELDS)

    print(f"  걸린 시간 {(time.time() - t0) / 60:.1f}분")
    print(f"  결과: {dict(stats)}")
    print(f"  문제 표시: {dict(flag_counts) if flag_counts else '없음'}")


def main():
    ap = argparse.ArgumentParser(description="AI Hub 단어 키포인트 -> 공통 48관절 npz")
    ap.add_argument("zips", nargs="*", help="키포인트 zip 경로 (없으면 data/raw/aihub의 zip 전부)")
    ap.add_argument("--limit", type=int, help="zip마다 앞에서 이 개수만 처리 (시험용)")
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 npz도 다시 만들기")
    args = ap.parse_args()

    zips = args.zips or sorted(glob.glob(os.path.join(RAW_DIR, "*real_word_keypoint*.zip")))
    if not zips:
        print(f"키포인트 zip이 없어요: {RAW_DIR}")
        return
    labels, names, issues = load_labels()
    for path in zips:
        process_zip(path, labels, names, issues, overwrite=args.overwrite, limit=args.limit)
    print(f"목록표: {INDEX}  /  AI Hub 정보: {META}")


if __name__ == "__main__":
    main()
