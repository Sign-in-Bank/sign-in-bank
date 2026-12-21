"""서비스 검증 코드(src/experiments) 시험. 카메라, 모델 없이 가짜 값으로 한다."""
import numpy as np
import pytest

from src.experiments import perf, roleplay, service_eval
from src.extract import joints as J
from src.recognition.calibrate import ece


def test_ece_from_matches_calibrate():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), size=200)
    y = rng.integers(0, 5, 200)
    got = service_eval.ece_from(probs.max(1), probs.argmax(1) == y)
    assert got == pytest.approx(ece(probs, y))


def test_hand_ratio_counts_frames_with_any_hand():
    clip = np.full((4, J.N_JOINTS, 2), np.nan)
    clip[0, J.LEFT_HAND.start] = 1.0
    clip[1, J.RIGHT_HAND.start] = 1.0
    assert service_eval.hand_ratio(clip) == 0.5


def _sample(word, cond, top1, top3, conf, status="candidates", person="P01", ratio="0.7"):
    return {"sample_id": f"{word}{cond}{conf}", "person_id": person, "condition": cond, "word": word,
            "rep": "1", "n_frames": "30", "fps": "20", "segment_sec": "1", "hand_ratio": ratio,
            "status": status, "pred": word, "conf": str(conf), "top3": word, "top1_ok": str(top1),
            "top3_ok": str(top3), "confirmed_wrong": "0", "latency_ms": "300", "note": ""}


def test_summarize_drop_uses_only_words_with_enough_reference():
    baseline = [{"word": "카드", "source": "all", "n": "50", "top1": "0.9", "top3": "1.0", "note": ""},
                {"word": "통장", "source": "all", "n": "3", "top1": "0.1", "top3": "0.2", "note": ""}]
    samples = [_sample("카드", "front", 1, 1, 0.9), _sample("카드", "front", 0, 1, 0.5),
               _sample("통장", "front", 0, 0, 0.4)]
    rows = {(r["group"], r["key"]): r for r in service_eval.summarize(samples, baseline)}
    total = rows[("전체", "")]
    assert total["n"] == 3 and total["top1"] == pytest.approx(0.3333, abs=1e-3)
    # 하락 폭은 통장(기준 샘플 3개)을 빼고 카드 2개만으로 계산: 0.9 - 0.5
    assert total["drop_top1"] == pytest.approx(0.4)
    assert "기준 있는 2개만" in total["note"]
    assert rows[("단어", "통장")]["drop_top1"] == ""


def test_run_samples_handles_unknown_word_and_no_segment(tmp_path):
    from src.record.storage import TeamStore
    store = TeamStore(tmp_path)
    raw = np.full((40, J.MP_RAW_POINTS, 3), np.nan, dtype=np.float32)  # 아무것도 안 잡힌 영상
    store.save(raw, 20.0, 1280, 720, "카드", "P01", "front")
    rows = service_eval.run_samples(tmp_path, "unused", predict=lambda kp: pytest.fail("호출되면 안 됨"),
                                    log=lambda *_: None)
    assert rows[0]["status"] == "no_segment" and rows[0]["top1_ok"] == 0


def test_perf_summary_skips_warmup():
    rows = perf.make_rows("r1", "recognize_ms", [900, 100, 200, 300, 400], warmup=1)
    s = perf.summarize(rows)[0]
    assert s["n"] == 4 and s["p50"] == 250 and s["p90"] == pytest.approx(370)


def test_probe_camera_times_extract_and_fps():
    ticks = iter(np.arange(0, 100, 0.05))

    class Cap:
        def read(self):
            return True, "frame"

    times, fps = perf.probe_camera(Cap(), None, lambda lm, fr, ms: None, seconds=1, clock=lambda: next(ticks))
    assert len(times) > 5 and all(t > 0 for t in times) and fps > 0


def test_roleplay_order_balances_conditions_and_keeps_pairs():
    rows = roleplay.make_order(["R01", "R02", "R03", "R04"], ["S1", "S2", "S3"], seed=1)
    assert len(rows) == 4 * 3 * 2
    firsts = {}
    for r in rows:
        if r["turn"] == 1:
            firsts[r["participant"]] = r["condition"]
    assert list(firsts.values()).count("words_only") == 2
    for person in ("R01", "R02"):
        mine = [r for r in rows if r["participant"] == person]
        assert all(mine[i]["scenario"] == mine[i + 1]["scenario"] for i in range(0, len(mine), 2))


def test_roleplay_summary():
    base = {c: "" for c in roleplay.COLUMNS}
    rows = [{**base, "participant": "R01", "condition": "words_only", "judge_a": "1", "judge_b": "1",
             "success": "1", "time_sec": "60", "n_words": "4", "n_wrong_before": "1", "n_fixed": "0",
             "n_wrong_after": "1"},
            {**base, "participant": "R01", "condition": "words_sentence", "judge_a": "1", "judge_b": "0",
             "success": "1", "time_sec": "80", "n_words": "4", "n_wrong_before": "2", "n_fixed": "1",
             "n_wrong_after": "1"}]
    out = {r["condition"]: r for r in roleplay.summarize(rows)}
    assert out["words_only"]["word_acc_before"] == 0.75
    assert out["words_sentence"]["fixed_rate"] == 0.5
    assert out["words_sentence"]["judge_agreement"] == 0.0
