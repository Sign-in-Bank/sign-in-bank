"""
AI Hub 키포인트 zip에서 '확인 못 한 것'을 점검 (좌표 값 자체는 출력하지 않음)
  1. 프레임 번호가 0부터 빠짐없이 이어지는지
  2. 프레임 수 / 라벨 영상 길이 = fps 가 몇인지 (라벨 시간 -> 프레임 번호 변환에 필요)
  3. 라벨의 시작·끝 시간이 영상 길이 안에 있는지
  4. camparam (카메라 정보) 문자열 -> 해상도 추정용
  5. pose 음수가 우리가 쓰는 어깨·팔꿈치·손목에서 나오는지
  6. 우리가 쓰는 48점의 신뢰도 0 비율

필요: data/aihub/word_labels.csv (aihub_labels.py 결과)
실행: sign-in-bank 폴더에서  python check_keypoint_timing.py
"""
import csv
import glob
import json
import os
import random
import re
import statistics
import zipfile
from collections import Counter, defaultdict

# 키포인트 zip 위치. Colab에서는 원본을 드라이브가 아닌 임시 공간에 두므로
# 환경 변수 AIHUB_KEYPOINT_DIR로 바꿀 수 있음 (없으면 data/raw/aihub)
RAW_DIR = os.environ.get("AIHUB_KEYPOINT_DIR", os.path.join("data", "raw", "aihub"))
LABELS = os.path.join("data", "aihub", "word_labels.csv")
SAMPLE_FRAMES = 400

DIR_RE = re.compile(r"NIA_SL_WORD(\d+)_REAL(\d+)(?:_[A-Z])?_([A-Z])$")
FRAME_RE = re.compile(r"_(\d+)_keypoints\.json$")

# OpenPose BODY_25 번호 중 우리가 쓰는 6개 (가이드라인 4-1)
BODY_USED = {5: "왼쪽 어깨", 2: "오른쪽 어깨", 6: "왼쪽 팔꿈치",
             3: "오른쪽 팔꿈치", 7: "왼쪽 손목", 4: "오른쪽 손목"}


def load_json(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def get_person(data):
    p = data.get("people")
    if isinstance(p, list):
        return p[0] if p else None
    return p if isinstance(p, dict) else None


def triplets(v):
    return list(zip(v[0::3], v[1::3], v[2::3]))


def main():
    with open(LABELS, encoding="utf-8-sig") as f:
        labels = {(r["word_id"], r["person_id"], r["view"]): r for r in csv.DictReader(f)}

    zips = sorted(glob.glob(os.path.join(RAW_DIR, "*real_word_keypoint*.zip")))
    if not zips:
        print(f"키포인트 zip이 없어요: {RAW_DIR}")
        return

    for path in zips:
        print("=" * 60)
        print(f"파일: {os.path.basename(path)}")
        with zipfile.ZipFile(path) as zf:
            by_dir = defaultdict(list)
            for i in zf.infolist():
                if not i.is_dir() and i.filename.endswith("_keypoints.json"):
                    by_dir[os.path.dirname(i.filename)].append(i)
            print(f"묶음(단어x각도) 수: {len(by_dir):,}")

            # 1~3. 프레임 번호, fps, 라벨 시간
            not_from_zero = gaps = no_label = unusable = end_over = 0
            fps_list = []
            people = Counter()
            for d, infos in by_dir.items():
                m = DIR_RE.search(os.path.basename(d))
                if not m:
                    continue
                word_no, person_no, view = m.groups()
                person_id = f"aihub_P{int(person_no):02d}"
                people[person_id] += 1
                frames = sorted(int(FRAME_RE.search(i.filename).group(1)) for i in infos)
                if frames[0] != 0:
                    not_from_zero += 1
                if frames != list(range(frames[0], frames[0] + len(frames))):
                    gaps += 1
                lab = labels.get((f"WORD{word_no}", person_id, view))
                if lab is None:
                    no_label += 1
                    continue
                if lab["usable"] != "Y":
                    unusable += 1
                    continue
                dur = float(lab["duration"] or 0)
                if dur > 0:
                    fps_list.append(len(frames) / dur)
                    if float(lab["end"]) > dur + 0.05:
                        end_over += 1

            print(f"사람 번호: {dict(people)}")
            print(f"프레임이 0번부터 시작하지 않는 묶음: {not_from_zero}")
            print(f"프레임 번호가 중간에 빠진 묶음: {gaps}")
            print(f"라벨이 없는 묶음: {no_label}  /  라벨이 비어 있는 묶음: {unusable}")
            if fps_list:
                print(f"프레임 수 / 영상 길이 (fps 추정): 최소 {min(fps_list):.2f}, "
                      f"중간 {statistics.median(fps_list):.2f}, 최대 {max(fps_list):.2f}")
                print(f"  반올림 분포: {dict(Counter(round(x) for x in fps_list).most_common(5))}")
            print(f"라벨 끝 시간이 영상 길이보다 긴 묶음: {end_over}")

            # 4. camparam: 각도별 첫 묶음에서 하나씩
            print("camparam (각도별 첫 묶음, 카메라 정보라 좌표 아님):")
            seen = set()
            for d, infos in sorted(by_dir.items()):
                m = DIR_RE.search(os.path.basename(d))
                if not m or m.group(3) in seen:
                    continue
                seen.add(m.group(3))
                data = load_json(zf.read(sorted(infos, key=lambda i: i.filename)[0]))
                cam = (data or {}).get("camparam") or {}
                for k in ("CameraMatrix", "Intrinsics"):
                    s = str((cam.get(k) or {}).get("data", ""))
                    print(f"  {m.group(3)} {k}: {s[:150]}")

            # 5~6. 표본 프레임으로 음수 위치, 신뢰도 0 비율
            all_infos = [i for infos in by_dir.values() for i in infos]
            sample = random.Random(0).sample(all_infos, min(SAMPLE_FRAMES, len(all_infos)))
            neg_body = Counter()
            zero_conf = Counter()
            total = Counter()
            for info in sample:
                person = get_person(load_json(zf.read(info)) or {})
                if not person:
                    continue
                for idx, (x, y, c) in enumerate(triplets(person.get("pose_keypoints_2d", []))):
                    if x < 0 or y < 0:
                        neg_body[idx] += 1
                    if idx in BODY_USED:
                        total["몸 6점"] += 1
                        zero_conf["몸 6점"] += (c == 0)
                for side in ("left", "right"):
                    for x, y, c in triplets(person.get(f"hand_{side}_keypoints_2d", [])):
                        total[f"{side} 손"] += 1
                        zero_conf[f"{side} 손"] += (c == 0)
                        if x < 0 or y < 0:
                            neg_body[f"{side} 손"] += 1

            used_neg = {BODY_USED[k]: v for k, v in neg_body.items() if k in BODY_USED}
            other_neg = {k: v for k, v in neg_body.items() if k not in BODY_USED}
            print(f"음수 좌표 (표본 {len(sample)}프레임):")
            print(f"  우리가 쓰는 몸 6점: {used_neg if used_neg else '없음'}")
            print(f"  그 밖의 점 (BODY_25 번호 또는 손): {dict(sorted(other_neg.items(), key=str))}")
            print("신뢰도 0 비율 (NaN으로 바뀔 비율):")
            for k in total:
                print(f"  {k}: {zero_conf[k] / total[k] * 100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
