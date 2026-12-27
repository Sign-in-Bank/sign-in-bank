"""말뭉치 읽기 시험. 실제 말뭉치가 아니라 가짜 zip을 만들어 쓴다."""
import json
import zipfile

import pytest

from src.extract import read_corpus as R
from src.extract import view_gloss as V
from src.utils import read_csv, write_csv

TOP = "NIKL_Sign Language Parallel Corpus_2024_FI_BP"


def label(sid, speaker, strong, weak=()):
    def items(glosses):
        return [{"gloss_id": g, "start": a, "end": b, "express": "s"} for g, a, b in glosses]

    return {
        "id": sid,
        "krlgg_sntenc": {"koreanText": "가짜 문장", "realm": "금융"},
        "potogrf": {"sl_speaker_id": speaker},
        "sign_script": {"sign_gestures_strong": items(strong),
                        "sign_gestures_weak": items(weak)},
    }


def make_zip(path, labels, video=True):
    with zipfile.ZipFile(path, "w") as z:
        for data in labels:
            stem = f"{TOP}/folder/{data['id']}"
            z.writestr(stem + ".json", json.dumps(data, ensure_ascii=False))
            if video:
                z.writestr(stem + ".mp4", b"fake")
                z.writestr(stem + "L.mp4", b"fake")
    return path


WORDS = [
    {"word": "카드", "substitutes": ""},
    {"word": "잃어버리다", "substitutes": "분실, 모으다+통장"},
    {"word": "한도", "substitutes": ""},
]


@pytest.fixture
def gloss_rows(tmp_path):
    path = make_zip(tmp_path / "fake.zip", [
        label("S1", "AA", [("카드1", 1.0, 1.4), ("분실1", 2.0, 2.5)],
              weak=[("카드1", 1.0, 1.4), ("카드2", 3.0, 3.2)]),
        label("S2", "BB", [("카드1", 0.5, 0.9), ("카드1#", 1.5, 1.9), ("카드사1", 2.0, 2.2)]),
    ])
    return R.read_labels([path])


def test_labels_keep_both_hands_and_center_video(gloss_rows):
    assert len(gloss_rows) == 7
    assert {r["hand"] for r in gloss_rows} == {"strong", "weak"}
    first = gloss_rows[0]
    assert first["person_id"] == "corpus_AA"
    assert first["video_path"] == f"{TOP}/folder/S1.mp4"
    assert set(first) == set(R.GLOSS_COLUMNS)


def test_missing_center_video_is_error(tmp_path):
    path = make_zip(tmp_path / "bad.zip", [label("S1", "AA", [("카드1", 1, 2)])], video=False)
    with pytest.raises(ValueError, match="가운데 영상"):
        R.read_labels([path])


def test_merge_replaces_only_read_sentences():
    old = [{"sentence_id": "S1", "gloss": "old"}, {"sentence_id": "S9", "gloss": "keep"}]
    merged = R.merge_by_sentence(old, [{"sentence_id": "S1", "gloss": "new"}])
    assert [r["gloss"] for r in merged] == ["keep", "new"]


@pytest.mark.parametrize("gloss, base", [
    ("카드1", "카드"), ("언제1#", "언제"), ("날짜(활용):6개월", "날짜"), ("~카드2", "카드"),
])
def test_base_name(gloss, base):
    assert R.base_name(gloss) == base


def test_match_does_not_take_longer_word():
    assert R.match_kind("카드사1", "카드") is None
    assert R.match_kind("카드1", "카드") == R.EXACT
    assert R.match_kind("카드1#", "카드") == R.MARKED


def test_candidates_counts_substitute_and_none(gloss_rows):
    rows = R.build_candidates(gloss_rows, WORDS)
    by_gloss = {r["gloss"]: r for r in rows if r["gloss"]}
    assert set(by_gloss) == {"카드1", "카드1#", "카드2", "분실1"}
    assert (by_gloss["카드1"]["count"], by_gloss["카드1"]["signers"]) == (2, 2)
    assert by_gloss["카드1"]["weak_only"] == 0   # strong과 겹치는 weak는 따로 세지 않음
    assert (by_gloss["카드2"]["count"], by_gloss["카드2"]["weak_only"]) == (0, 1)
    assert by_gloss["카드1"]["files"] == "FI_BP:2"
    assert by_gloss["분실1"]["match"] == R.SUBSTITUTE
    assert [r["match"] for r in rows if r["word"] == "한도"] == [R.NONE]


def test_candidates_keep_verdicts_and_manual_rows(gloss_rows, tmp_path):
    rows = R.build_candidates(gloss_rows, WORDS)
    next(r for r in rows if r["gloss"] == "카드1")["verdict"] = "같음"
    rows.append({"word": "한도", "gloss": "카드사1", "match": R.MANUAL,
                 "verdict": "", "note": ""})
    path = tmp_path / "candidates.csv"
    write_csv(path, R.CANDIDATE_COLUMNS, rows)
    again = R.build_candidates(gloss_rows, WORDS, read_csv(path)[1])
    assert next(r for r in again if r["gloss"] == "카드1")["verdict"] == "같음"
    manual = [r for r in again if r["word"] == "한도"]
    assert [(r["gloss"], r["match"], r["count"]) for r in manual] == [("카드사1", R.MANUAL, 1)]


def test_gloss_map_takes_only_same():
    rows = [{"word": "카드", "gloss": "카드1", "verdict": "같음"},
            {"word": "카드", "gloss": "카드2", "verdict": "다름"},
            {"word": "카드", "gloss": "카드3", "verdict": ""}]
    assert R.build_gloss_map(rows, {"카드"}) == [{"gloss": "카드1", "word": "카드"}]


@pytest.mark.parametrize("rows, message", [
    ([{"word": "카드", "gloss": "카드1", "verdict": "맞음"}], "verdict"),
    ([{"word": "없는말", "gloss": "카드1", "verdict": "같음"}], "목록에 없는"),
    ([{"word": "카드", "gloss": "카드1", "verdict": "같음"},
      {"word": "통장", "gloss": "카드1", "verdict": "같음"}], "두 단어"),
])
def test_gloss_map_errors(rows, message):
    with pytest.raises(ValueError, match=message):
        R.build_gloss_map(rows, {"카드", "통장"})


def test_merge_gloss_map_keeps_other_peoples_rows():
    old = [{"gloss": "적금1", "word": "적금"}, {"gloss": "카드2", "word": "카드"}]
    merged = R.merge_gloss_map(old, [{"gloss": "카드1", "word": "카드"}], {"카드1", "카드2"})
    assert [r["gloss"] for r in merged] == ["적금1", "카드1"]


def test_pick_samples_alternates_people(gloss_rows):
    samples = V.pick_samples(gloss_rows, "카드1")
    assert [r["person_id"] for r in samples] == ["corpus_AA", "corpus_BB"]
    assert all(r["hand"] == "strong" for r in samples)
    assert [r["hand"] for r in V.pick_samples(gloss_rows, "카드2")] == ["weak"]


def test_select_targets_and_frame_range(gloss_rows):
    rows = R.build_candidates(gloss_rows, WORDS)
    assert len(V.select_targets(rows)) == 4
    rows[0]["verdict"] = "같음"
    assert len(V.select_targets(rows)) == 3
    assert 0 in V.select_targets(rows, word=rows[0]["word"])
    assert V.frame_range(0.1, 1.0, 30, margin=0.3) == (0, 40)


def test_order_by_priority():
    candidates = [{"word": "가"}, {"word": "나"}, {"word": "다"}]
    words = [{"word": "가", "priority": "3"}, {"word": "나", "priority": "1"},
             {"word": "다", "priority": ""}]
    assert V.order_by_priority([0, 1, 2], candidates, words) == [1, 0, 2]
    assert V.order_by_priority([0, 1, 2], candidates, words, max_priority=1) == [1]
    same = [{"word": "다", "priority": "1"}, {"word": "가", "priority": "1"}]
    assert V.order_by_priority([0, 2], candidates, same) == [2, 0]  # 단어 파일 순서


@pytest.mark.parametrize("n_samples, keys, shown, verdict", [
    (4, "yynyny", 3, "같음"),   # 3개를 보기 전의 y는 저장하지 않음
    (2, "dnd", 2, "다름"),      # 예시가 적으면 전부 보면 됨
    (4, "us", 1, ""),           # s는 언제든 가능
])
def test_judge_needs_enough_examples(monkeypatch, n_samples, keys, shown, verdict):
    glosses = [{"gloss": "카드1", "hand": "strong", "person_id": "p", "sentence_id": f"S{i}",
                "start_sec": "1", "end_sec": "2", "video_path": "v.mp4"}
               for i in range(n_samples)]
    row = {"word": "카드", "gloss": "카드1", "match": R.EXACT, "count": str(n_samples),
           "signers": "1", "verdict": ""}
    pressed, plays, saved = list(keys), [], []

    class FakeZips:
        def extract(self, member, target):
            pass

    monkeypatch.setattr(V, "load_frames", lambda *a: ([("frame", True)], 30.0))
    monkeypatch.setattr(V, "play", lambda f, fps, caption: plays.append(caption) or pressed.pop(0))
    V.judge([row], glosses, FakeZips(), lambda rows: saved.append(1), [0])
    assert row["verdict"] == verdict
    assert len(set(plays)) == shown
    assert len(saved) == bool(verdict)
    assert not pressed


def test_segments_use_strong_only_with_margin(gloss_rows):
    rows = R.build_segments(gloss_rows, [{"gloss": "카드1", "word": "카드"}], 0.2)
    assert [r["sample_id"] for r in rows] == ["corpus_S1_01", "corpus_S2_01"]
    assert (rows[0]["start_sec"], rows[0]["end_sec"]) == (0.8, 1.6)
    assert set(rows[0]) == set(R.SEGMENT_COLUMNS)
    assert R.build_segments(gloss_rows, [{"gloss": "카드2", "word": "카드"}], 0.2) == []  # weak만


def test_segment_ids_stay_when_map_changes(gloss_rows):
    one = R.build_segments(gloss_rows, [{"gloss": "분실1", "word": "잃어버리다"}], 0.2)
    both = R.build_segments(gloss_rows, [{"gloss": "분실1", "word": "잃어버리다"},
                                         {"gloss": "카드1", "word": "카드"}], 0.2)
    assert one[0]["sample_id"] == "corpus_S1_02"
    assert one[0] in both


def test_segments_clip_at_zero_and_reject_bad_time(gloss_rows):
    map_rows = [{"gloss": "카드1", "word": "카드"}]
    assert R.build_segments(gloss_rows, map_rows, 0.7)[1]["start_sec"] == 0.0
    bad = [dict(gloss_rows[0], start_sec=2.0, end_sec=1.0, hand="strong", gloss="카드1")]
    with pytest.raises(ValueError, match="구간 시간"):
        R.build_segments(bad, map_rows, 0.2)


def make_pair(korean, glosses):
    return {"sentence_id": korean, "korean": korean, "glosses": glosses, "use": ""}


def test_parse_pair_orders_strong_glosses():
    data = label("S1", "AA", [("나", 2.0, 2.1), ("가", 1.0, 1.1)], weak=[("다", 0.1, 0.2)])
    data["nms_script"] = {"Hs": None, "Ebu": [{"start": 1, "end": 2}]}
    pair, nms = R.parse_pair(data)
    assert pair["glosses"] == ["가", "나"]
    assert nms == {"Hs": False, "Ebu": True}


def test_duplicate_groups():
    pairs = [make_pair("오늘 은행에서 카드를 새로 만들었어요.", ["a"]),
             make_pair("오늘 은행에서  카드를 새로 만들었어요!", ["b"]),   # 부호만 다름
             make_pair("적금 만기는 3개월 남았습니다.", ["c"]),
             make_pair("적금 만기는 12개월 남았습니다.", ["d"]),          # 숫자만 다름
             make_pair("전혀 다른 내용의 문장입니다.", ["e"]),
             make_pair("겉보기에는 아주 딴판인 말", ["e"]),               # 글로스 순서가 같음
             make_pair("통장을 잃어버렸어요.", ["f"])]
    assert R.duplicate_groups(pairs) == [[0, 1], [2, 3], [4, 5], [6]]


def test_similar_pairs_matches_brute_force():
    import random

    rng = random.Random(0)
    sets = [frozenset(rng.sample(range(14), rng.randint(3, 9))) for _ in range(120)]
    brute = {(i, j) for j in range(len(sets)) for i in range(j)
             if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= 0.8}
    assert brute and set(R.similar_pairs(sets, 0.8)) == brute


def test_assign_use_keeps_groups_together_and_is_repeatable():
    groups = [[0, 1, 2], [3], [4], [5, 6], [7], [8], [9]]
    first = [make_pair(str(i), []) for i in range(10)]
    again = [make_pair(str(i), []) for i in range(10)]
    count = R.assign_use(first, groups, 0.5, 42)
    R.assign_use(again, groups, 0.5, 42)
    assert first == again
    assert count == {"eval": 5, "fewshot": 5}
    assert all(len({first[i]["use"] for i in g}) == 1 for g in groups)


def test_pairs_command_writes_files(tmp_path):
    texts = ["가나다라마", "바사아자차", "카타파하거", "너더러머버"]
    data = [label(f"S{i}", "AA", [(f"글{i}", 1, 2)]) for i in range(4)]
    for one, text in zip(data, texts):
        one["krlgg_sntenc"]["koreanText"] = text
    data[0]["nms_script"] = {"Hs": [{"start": 1, "end": 2}]}
    path = make_zip(tmp_path / "fake.zip", data)
    out, nms = tmp_path / "pairs.jsonl", tmp_path / "nms.csv"
    R.main(["pairs", "--zip", str(path), "--out", str(out), "--nms-out", str(nms)])
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [x["use"] for x in lines].count("eval") == 2
    assert set(lines[0]) == {"sentence_id", "glosses", "korean", "domain", "use"}
    assert [(r["sentence_id"], r["has_Hs"]) for r in read_csv(nms)[1]] == [("S0", "1")]


def test_labels_command_accumulates_zips(tmp_path):
    out = tmp_path / "glosses.csv"
    for sid in ("S1", "S2", "S1"):
        path = make_zip(tmp_path / f"{sid}.zip", [label(sid, "AA", [("카드1", 1, 2)])])
        R.main(["labels", "--zip", str(path), "--glosses", str(out)])
    assert sorted(r["sentence_id"] for r in read_csv(out)[1]) == ["S1", "S2"]
