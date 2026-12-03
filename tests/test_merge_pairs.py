"""짝 합치기 시험. 실제 말뭉치가 아니라 가짜 문장을 만들어 쓴다."""
import json

import pytest

from src.extract import merge_pairs as M
from src.extract import read_corpus as R
from src.utils import read_csv, write_csv
from tests.test_read_corpus import label, make_zip

# 담당 A와 B의 가짜 문장. B1은 A1과 부호만 다르고, B2는 A2와 글로스 순서가 같다.
A = [("A1", "오늘 은행에서 카드를 새로 만들었어요.", "a"),
     ("A2", "적금 만기는 다음 달입니다.", "b"),
     ("A3", "창구는 이쪽에 있습니다.", "c"),
     ("A4", "비밀번호를 다시 눌러 주세요.", "d")]
B = [("B1", "오늘 은행에서  카드를 새로 만들었어요!", "e"),
     ("B2", "겉보기에는 아주 딴판인 말", "b"),
     ("B3", "대출 상담을 받고 싶습니다.", "f"),
     ("B4", "통장을 잃어버렸어요.", "g")]


def corpus_zip(path, rows):
    data = [label(sid, "AA", [(gloss, 1, 2)]) for sid, _, gloss in rows]
    for one, (_, text, _) in zip(data, rows):
        one["krlgg_sntenc"]["koreanText"] = text
        one["nms_script"] = {"Hs": [{"start": 1, "end": 2}]}
    return make_zip(path, data)


def run_pairs(tmp_path, name, *zips):
    out, nms = tmp_path / f"{name}.jsonl", tmp_path / f"{name}.csv"
    R.main(["pairs", "--zip", *map(str, zips), "--out", str(out), "--nms-out", str(nms)])
    return out, nms


@pytest.fixture
def parts(tmp_path):
    zip_a = corpus_zip(tmp_path / "a.zip", A)
    zip_b = corpus_zip(tmp_path / "b.zip", B)
    return (zip_a, zip_b), (run_pairs(tmp_path, "a", zip_a), run_pairs(tmp_path, "b", zip_b))


def arguments(tmp_path, made):
    (pairs_a, nms_a), (pairs_b, nms_b) = made
    return ["--pairs", str(pairs_b), str(pairs_a), "--nms", str(nms_b), str(nms_a),
            "--out", str(tmp_path / "all.jsonl"), "--nms-out", str(tmp_path / "all.csv")]


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_merge_equals_running_pairs_on_all_zips(tmp_path, parts, capsys):
    zips, made = parts
    once_pairs, once_nms = run_pairs(tmp_path, "once", *zips)
    M.main(arguments(tmp_path, made))
    assert (tmp_path / "all.jsonl").read_bytes() == once_pairs.read_bytes()
    assert (tmp_path / "all.csv").read_bytes() == once_nms.read_bytes()
    use = {r["sentence_id"]: r["use"] for r in lines(tmp_path / "all.jsonl")}
    assert use["A1"] == use["B1"] and use["A2"] == use["B2"]
    assert "두 파일 이상에 걸친 묶음 2개" in capsys.readouterr().out


def test_merge_keeps_confirmed_and_updates_use(tmp_path, parts):
    _, made = parts
    nms_a = made[0][1]
    columns, rows = read_csv(nms_a)
    rows[0]["confirmed"] = "부정"
    for row in rows:
        row["use"] = "dev"  # 담당자 파일의 use는 버린다
    write_csv(nms_a, columns, rows)
    M.main(arguments(tmp_path, made))
    merged = {r["sentence_id"]: r for r in read_csv(tmp_path / "all.csv")[1]}
    assert merged["A1"]["confirmed"] == "부정"
    use = {r["sentence_id"]: r["use"] for r in lines(tmp_path / "all.jsonl")}
    assert {s: r["use"] for s, r in merged.items()} == use


def test_merge_does_not_overwrite(tmp_path, parts):
    _, made = parts
    (tmp_path / "all.csv").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit):
        M.main(arguments(tmp_path, made))
    assert (tmp_path / "all.csv").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / "all.jsonl").exists()


def pair(sid):
    return {"sentence_id": sid, "glosses": [sid], "korean": sid * 5, "domain": "금융", "use": ""}


def test_merge_rejects_repeated_and_unknown_ids():
    with pytest.raises(ValueError, match="겹치는 sentence_id"):
        M.merge_pairs([[pair("A1")], [pair("A1")]], [], 0.5, 42)
    flag = {"sentence_id": "Z9", "has_Hs": "1", "has_Ebu": "0", "use": "", "confirmed": ""}
    with pytest.raises(ValueError, match="짝 파일에 없는"):
        M.merge_pairs([[pair("A1")]], [[flag]], 0.5, 42)


def test_read_pairs_rejects_wrong_keys_without_printing_text(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"sentence_id": "S", "korean": "비밀 문장"}, ensure_ascii=False),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="1번째 줄") as error:
        M.read_pairs(path)
    assert "비밀" not in str(error.value)
