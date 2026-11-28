"""
AI Hub 수어 영상(datasetkey 103) 단어 형태소 라벨 읽기

- 학습/검증 단어 라벨 zip을 풀지 않고 읽어 전체 단어 목록을 만들고
- 후보 단어(assets/words_candidates.csv)와 대조한다.

실행 (sign-in-bank 폴더에서):
    python -m src.extract.aihub_labels

결과 (모두 data/ 아래라 GitHub에 올라가지 않음):
    data/aihub/word_labels.csv      JSON 파일 하나당 한 줄 (나중에 키포인트와 맞출 때 씀)
    data/aihub/word_list.csv        단어(WORD 번호) 하나당 한 줄
    data/aihub/label_issues.csv     라벨이 다른 단어로 적힌 (단어 번호, 사람) 목록
    data/aihub/candidate_match.csv  후보 단어 하나당 한 줄 (대조 결과)

알려진 라벨 문제 (2026-11-27 확인)
    - 파일 이름에 _U가 하나 더 붙은 경우가 있음 (예: REAL09_U_D) -> 마지막 글자를 각도로 읽음
    - 02 폴더 안에 REAL25 파일 275개 (P02의 55단어 자리) -> 같은 사람인지 확인 필요
    - 구간(data)이 비어 있는 파일 -> usable=N
    - 같은 단어 번호에 다른 단어 이름이 적힌 경우 -> label_issues.csv
"""
import csv
import difflib
import glob
import json
import os
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict

RAW_DIR = os.path.join("data", "raw", "aihub")
OUT_DIR = os.path.join("data", "aihub")
CANDIDATES = os.path.join("assets", "words_candidates.csv")

# 예: morpheme/01/NIA_SL_WORD0001_REAL01_F_morpheme.json
#     morpheme/09/NIA_SL_WORD0557_REAL09_U_D_morpheme.json  (_U가 더 붙은 예외)
NAME_RE = re.compile(r"NIA_SL_WORD(\d+)_REAL(\d+)(_[A-Z])?_([A-Z])_morpheme\.json$")

# 이름 비슷도가 이보다 낮으면 '다른 단어'로 봄 (된장찌개 vs 돼지고기)
SIMILAR_RATIO = 0.5

# 후보 단어의 동의어 (자동 연결 아님: 찾은 것은 영상/사전으로 같은 수어인지 확인해야 함)
# 가이드라인 5-5의 KSL-LEX 예시(분실=잃어버리다, 적금=저축=예금, 해지=해약) 포함
SYNONYMS = {
    "잃어버리다": ["분실", "잃다", "잃어버림"],
    "적금": ["저축", "예금", "저금"],
    "해지": ["해약", "취소"],
    "보내다": ["송금", "보내기", "전송"],
    "멈추다": ["정지", "중지", "멈춤", "그만"],
    "막다": ["차단", "막히다"],
    "바꾸다": ["환전", "교환", "변경"],
    "잘못": ["잘못하다", "실수", "틀리다"],
    "만들다": ["개설", "만들기"],
    "풀다": ["해제", "열다"],
    "돌려받다": ["반환", "환불", "돌려주다"],
    "조금": ["약간", "좀", "조금씩"],
    "안되다": ["불가능", "못하다", "안 되다", "안돼"],
    "다시": ["또", "재"],
    "여기": ["이곳", "이쪽"],
    "오늘": ["금일"],
    "통장": ["예금통장"],
    "카드": ["신용카드", "체크카드"],
    "돈": ["현금", "금액", "비용"],
    "앱": ["어플", "애플리케이션", "휴대폰"],
    "엔화": ["엔", "일본돈"],
    "그대로": ["유지"],
}


def nfc(text):
    """한글 자모가 분리돼 저장된 경우를 대비해 정규화"""
    return unicodedata.normalize("NFC", text).strip()


def load_json(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def read_word_zip(path, split):
    """단어 라벨 zip 하나를 읽어 JSON 파일마다 한 줄씩 돌려준다"""
    rows, bad, skipped = [], [], []
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for n, info in enumerate(infos, 1):
            m = NAME_RE.search(info.filename)
            if not m:
                skipped.append(info.filename)
                continue
            word_no, person_no, extra, view = m.groups()
            data = load_json(zf.read(info))
            if data is None:
                bad.append(info.filename)
                continue

            segs = data.get("data") or []
            names = [
                nfc(a["name"])
                for seg in segs
                for a in (seg.get("attributes") or [])
                if a.get("name")
            ]
            meta = data.get("metaData") or {}
            notes = []
            if extra:
                notes.append(f"파일이름예외{extra}")
            folder = info.filename.split("/")[-2]
            if folder.isdigit() and int(folder) != int(person_no):
                notes.append(f"폴더{folder}")
            rows.append({
                "split": split,
                "word_id": f"WORD{word_no}",
                "person_id": f"aihub_P{int(person_no):02d}",
                "view": view,
                "name": "+".join(names),
                "n_segments": len(segs),
                "usable": "Y" if segs and names else "N",
                "start": segs[0].get("start") if segs else "",
                "end": segs[-1].get("end") if segs else "",
                "duration": meta.get("duration", ""),
                "note": " ".join(notes),
                "zip_file": os.path.basename(path),
                "json_path": info.filename,
            })
            if n % 50000 == 0:
                print(f"  {n:,} / {len(infos):,}")
    return rows, bad, skipped


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def similar(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio() >= SIMILAR_RATIO


def build_word_list(label_rows):
    """단어 번호별로 묶고, 소수 이름이 '표기 차이'인지 '다른 단어'인지 나눈다"""
    by_word = defaultdict(list)
    for r in label_rows:
        if r["usable"] == "Y":
            by_word[r["word_id"]].append(r)

    words, issues = [], []
    for word_id in sorted(by_word):
        rows = by_word[word_id]
        names = Counter(r["name"] for r in rows)
        main_name = names.most_common(1)[0][0]

        spelling, different = [], []
        for name in names:
            if name == main_name:
                continue
            (spelling if similar(name, main_name) else different).append(name)

        # 다른 단어로 적힌 (사람) 목록 -> 학습에서 뺄지 모델 담당이 결정
        bad_people = set()
        for r in rows:
            if r["name"] in different:
                bad_people.add(r["person_id"])
        for p in sorted(bad_people):
            p_names = Counter(r["name"] for r in rows if r["person_id"] == p)
            issues.append({
                "word_id": word_id,
                "main_name": main_name,
                "person_id": p,
                "names_for_person": " | ".join(f"{k}({v})" for k, v in p_names.items()),
            })

        good_rows = [r for r in rows if r["person_id"] not in bad_people]
        people = {r["person_id"] for r in good_rows}
        words.append({
            "word_id": word_id,
            "name": main_name,
            "spelling_variants": " | ".join(spelling),
            "different_names": " | ".join(different),
            "n_files": len(good_rows),
            "n_people": len(people),
            "n_train_people": len({r["person_id"] for r in good_rows if r["split"] == "train"}),
            "n_val_people": len({r["person_id"] for r in good_rows if r["split"] == "val"}),
            "views": "".join(sorted({r["view"] for r in good_rows})),
        })
    return words, issues


def match_candidates(word_list):
    if not os.path.exists(CANDIDATES):
        print(f"후보 단어 파일이 없어요: {CANDIDATES}  (대조는 건너뜀)")
        return []

    name_to_rows = defaultdict(list)
    for w in word_list:
        name_to_rows[w["name"]].append(w)
    all_names = sorted(name_to_rows)

    with open(CANDIDATES, encoding="utf-8-sig") as f:
        candidates = list(csv.DictReader(f))

    def describe(rows):
        return " ".join(f"{r['word_id']}({r['n_people']}명)" for r in rows)

    out = []
    for c in candidates:
        word = nfc(c.get("word", ""))
        if not word:
            continue
        exact = name_to_rows.get(word, [])

        # 대체어(후보표의 substitutes 열) + 동의어 목록에서 정확히 같은 이름 찾기
        alts = [nfc(s) for s in re.split(r"[,/]", c.get("substitutes", "")) if s.strip()]
        alts += SYNONYMS.get(word, [])
        alt_found = []
        for a in dict.fromkeys(alts):
            if a != word and a in name_to_rows:
                alt_found.append(f"{a}: {describe(name_to_rows[a])}")

        # 이름 일부가 겹치는 것 (예: 잘못 -> 잘못하다)
        stem = word[:-1] if word.endswith("다") and len(word) > 2 else word
        partial = [n for n in all_names if stem in n and n != word][:10]

        out.append({
            "word": word,
            "kind": c.get("kind", ""),
            "priority": c.get("priority", ""),
            "exact_found": "Y" if exact else "N",
            "exact_ids": describe(exact),
            "aihub_people": max((r["n_people"] for r in exact), default=0),
            "n_exact_ids": len(exact),  # 2 이상이면 같은 이름 다른 수어일 수 있음
            "alt_found": " / ".join(alt_found),  # 같은 수어인지 영상으로 확인 필요
            "partial_names": " | ".join(partial),
        })
    return out


def main():
    zips = sorted(glob.glob(os.path.join(RAW_DIR, "*word_morpheme*.zip")))
    if not zips:
        print(f"단어 라벨 zip이 없어요: {RAW_DIR}")
        return

    label_rows, bad_all, skipped_all = [], [], []
    for path in zips:
        split = "val" if "validation" in os.path.basename(path).lower() else "train"
        print(f"읽는 중 ({split}): {os.path.basename(path)}")
        rows, bad, skipped = read_word_zip(path, split)
        label_rows += rows
        bad_all += bad
        skipped_all += skipped

    write_csv(os.path.join(OUT_DIR, "word_labels.csv"), label_rows, list(label_rows[0].keys()))

    word_list, issues = build_word_list(label_rows)
    write_csv(os.path.join(OUT_DIR, "word_list.csv"), word_list, list(word_list[0].keys()))
    write_csv(os.path.join(OUT_DIR, "label_issues.csv"), issues,
              ["word_id", "main_name", "person_id", "names_for_person"])

    matches = match_candidates(word_list)
    if matches:
        write_csv(os.path.join(OUT_DIR, "candidate_match.csv"), matches, list(matches[0].keys()))

    # ---- 요약 (값이 아니라 개수만 출력) ----
    per_person = Counter(r["person_id"] for r in label_rows)
    print("=" * 50)
    print(f"읽은 JSON: {len(label_rows):,}개  /  못 읽은 JSON: {len(bad_all)}개"
          f"  /  이름 규칙 밖이라 건너뛴 파일: {len(skipped_all)}개")
    print(f"쓸 수 없는 파일(구간 없음): {sum(1 for r in label_rows if r['usable'] == 'N')}개")
    print(f"파일이름 예외(_U)로 읽은 파일: {sum(1 for r in label_rows if '파일이름예외' in r['note'])}개")
    print(f"폴더 번호와 사람 번호가 다른 파일: {sum(1 for r in label_rows if '폴더' in r['note'])}개")
    print("사람별 파일 수: " + ", ".join(f"{p[-3:]}={n:,}" for p, n in sorted(per_person.items())))
    print(f"단어 번호 수: {len(word_list):,}  /  서로 다른 이름 수: {len({w['name'] for w in word_list}):,}")
    print(f"표기 차이만 있는 단어 번호: {sum(1 for w in word_list if w['spelling_variants'] and not w['different_names'])}개")
    print(f"다른 단어 이름이 섞인 단어 번호: {sum(1 for w in word_list if w['different_names'])}개"
          f"  (제외한 단어-사람 조합 {len(issues)}개, label_issues.csv)")
    if matches:
        exact = [m for m in matches if m["exact_found"] == "Y"]
        alt = [m for m in matches if m["exact_found"] == "N" and m["alt_found"]]
        print(f"후보 단어: 이름 같음 {len(exact)}개 / 동의어·대체어로 찾음 {len(alt)}개 / 전체 {len(matches)}개")
        for m in alt:
            print(f"  {m['word']} -> {m['alt_found']}")
        multi = [m["word"] for m in exact if int(m["n_exact_ids"]) > 1]
        if multi:
            print(f"이름 같은 번호가 2개 이상인 후보 (영상 확인 필요): {', '.join(multi)}")
        none_p1 = [m["word"] for m in matches if m["exact_found"] == "N"
                   and not m["alt_found"] and str(m["priority"]).strip() == "1"]
        print(f"아무것도 못 찾은 1순위 ({len(none_p1)}개): {', '.join(none_p1)}")
    print(f"결과 폴더: {OUT_DIR}")


if __name__ == "__main__":
    main()
