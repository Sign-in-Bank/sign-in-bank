"""가짜 데이터만 쓰는 시험. 모델 성능이 아니라 코드가 약속대로 동작하는지 본다."""
import inspect

import json

import joblib
import numpy as np
import pytest
import torch

from src.recognition import (baseline, calibrate, context_eval, evaluate as final_eval,
                             prepare, reject_eval, report, train)
from src.recognition.augment import augment
from src.recognition.features import feature_matrix, make_features
from src.recognition.calibrate import (choose_threshold, fit_temperature, nll, softmax,
                                       threshold_table)
from src.recognition.context import rerank
from src.recognition.data import load_dataset, read_words, select_rows
from src.recognition.encoders import ENCODERS, SignModel
from src.recognition.metrics import evaluate
from src.recognition.predict import decide, ensemble_probs, fake_predict, predict, predict_ensemble
from src.recognition.results_io import COLUMNS, append_results
from src.utils import read_csv, write_csv

INDEX = ["sample_id", "source", "person_id", "word", "view", "n_frames", "path"]

KEYS = {"status", "word", "candidates", "top5", "context_used", "threshold",
        "model_version", "latency_ms"}


@pytest.mark.parametrize("status", ["confirmed", "candidates", "unknown"])
def test_fake_predict_format(status):
    result = fake_predict(status=status)
    assert set(result) == KEYS and result["status"] == status
    assert len(result["candidates"]) == 3 and len(result["top5"]) == 5
    assert (result["word"] is None) == (status != "confirmed")
    assert all(set(c) == {"word", "prob", "score"} for c in result["candidates"])


def test_fake_predict_accepts_the_same_arguments_as_predict():
    """서버가 함수 이름만 바꿔도 되게, predict의 인자를 같은 순서로 받는다."""
    real = list(inspect.signature(predict).parameters)
    assert list(inspect.signature(fake_predict).parameters)[:len(real)] == real
    result = fake_predict(np.zeros((5, 48, 2)), "카드", "models/x", None, None)
    assert result["status"] == "candidates"


def test_no_threshold_means_no_auto_confirm():
    top5 = [{"word": w, "prob": p} for w, p in zip("abcde", [.99, .004, .003, .002, .001])]
    result = decide(top5, None, {"threshold": None, "reject_threshold": None})
    assert result["status"] == "candidates" and result["word"] is None


def test_context_changes_order_but_not_confirmation():
    top5 = [{"word": w, "prob": p} for w, p in zip("abcde", [.9, .05, .03, .01, .01])]
    bigram = {"prob": {"z": {"a": .01, "b": .9, "c": .03, "d": .03, "e": .03}}}
    result = decide(top5, "z", {"threshold": 0.8, "lambda": 2.0, "mix": 0}, bigram)
    assert [c["word"] for c in result["candidates"]][:2] == ["a", "b"]  # 첫 칸은 모델 1등
    assert result["status"] == "confirmed" and result["word"] == "a"  # 확정은 모델 확률로


def test_temperature_lowers_nll_of_overconfident_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    guess = np.where(rng.random(600) < 0.6, y, (y + 1) % 3)
    logits = np.eye(3)[guess] * 8.0
    T = fit_temperature(logits, y)
    assert T > 1 and nll(softmax(logits, T), y) < nll(softmax(logits), y)


def test_threshold_respects_error_limit():
    probs = np.array([[.95, .05]] * 8 + [[.6, .4]] * 2)
    rows = threshold_table(probs, np.array([0] * 8 + [1] * 2))
    assert 0.6 < choose_threshold(rows, 0.05) <= 0.95
    assert choose_threshold(threshold_table(probs, np.ones(10, dtype=int)), 0.05) is None


def test_context_only_changes_order_when_used():
    top = [{"word": "a", "prob": .5}, {"word": "b", "prob": .4}]
    bigram = {"prob": {"z": {"a": .1, "b": .9}}}
    boosted = rerank(top, "z", 1.0, bigram)
    assert [c["word"] for c in boosted] == ["a", "b"]
    assert boosted[1]["score"] > boosted[0]["score"]  # 점수가 앞서도 첫 칸은 모델 1등
    for previous, lam in ((None, 1.0), ("z", 0.0), ("모르는 단어", 1.0)):
        result = rerank(top, previous, lam, bigram)
        assert [c["word"] for c in result] == ["a", "b"]
        assert all(c["score"] == pytest.approx(c["prob"]) for c in result)


def make_data(folder, samples):
    """samples: [(sample_id, source, person_id, word, 어깨가 보이는지)] -> index 파일 경로."""
    rows = []
    for sample_id, source, person, word, shoulders in samples:
        kp = np.random.default_rng(1).normal(500, 5, (10, 48, 2)).astype(np.float32)
        kp[:, 0], kp[:, 1] = (700, 400), (500, 400)
        if not shoulders:
            kp[:, :2] = np.nan
        path = folder / f"{sample_id}.npz"
        np.savez(path, kp=kp, fps=30)
        rows.append(dict(zip(INDEX, [sample_id, source, person, word, "", 10, str(path)])))
    index = folder / "index.csv"
    write_csv(index, INDEX, rows)
    return index


def write_split(folder, assignment):
    path = folder / "split.csv"
    write_csv(path, ["source", "person_id", "split"],
              [{"source": s, "person_id": p, "split": v} for (s, p), v in assignment.items()])
    return path


def test_select_rows_never_mixes_people():
    rows = [{"source": "s", "person_id": p, "word": "a"} for p in "123"]
    split = {("s", "1"): "train", ("s", "2"): "val"}
    assert [r["person_id"] for r in select_rows(rows, split, "train", ["a"])] == ["1"]
    assert select_rows(rows, split, "test", ["a"]) == []  # 분할에 없는 사람은 어디에도 안 씀


def test_load_dataset_filters_split_word_and_source(tmp_path, capsys):
    index = make_data(tmp_path, [
        ("c1", "corpus", "p1", "나", True), ("c2", "corpus", "p1", "가", True),
        ("c3", "corpus", "p1", "빼는단어", True), ("c4", "corpus", "p2", "가", True),
        ("c5", "corpus", "p1", "가", False), ("a1", "extra", "p1", "가", True)])
    split = write_split(tmp_path, {("corpus", "p1"): "train", ("corpus", "p2"): "val",
                                   ("extra", "p1"): "train"})
    X, y = load_dataset("train", ["가", "나"], index, split, sources=["corpus"],
                        cache_dir=tmp_path / "cache")
    assert X.shape == (2, 32, 96) and X.dtype == np.float32 and np.isfinite(X).all()
    assert list(y) == [1, 0]  # 단어 목록 안의 번호
    assert "no_shoulders': 1" in capsys.readouterr().out  # 어깨가 안 보이는 c5
    assert len(load_dataset("train", ["가", "나"], index, split,
                            cache_dir=tmp_path / "cache")[1]) == 3  # a1까지
    with pytest.raises(ValueError):
        load_dataset("train_all", ["가"], index, split, cache_dir=None)


def test_read_words_rejects_duplicates(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("카드\n\n 통장 \n", encoding="utf-8-sig")
    assert read_words(path) == ["카드", "통장"]
    path.write_text("카드\n카드\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_words(path)


def test_metrics_count_each_word_equally():
    # 단어 0은 4개 모두 맞고, 단어 1은 1개를 틀림
    probs = np.array([[.9, .1, 0, 0]] * 4 + [[.6, .4, 0, 0]])
    scores = evaluate(probs, np.array([0, 0, 0, 0, 1]))
    assert scores["top1_acc"] == pytest.approx(0.8) and scores["top3_acc"] == 1.0
    assert scores["mean_class_acc"] == pytest.approx(0.5)
    assert scores["macro_f1"] == pytest.approx((8 / 9 + 0) / 2)


def test_merge_blocks_duplicates_and_missing_files(tmp_path):
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    one = make_data(tmp_path / "one", [("a", "corpus", "p1", "가", True)])
    two = make_data(tmp_path / "two", [("b", "aihub", "p2", "나", True)])
    out = tmp_path / "all.csv"
    prepare.main(["merge", "--inputs", str(one), str(two), "--out", str(out)])
    assert [r["sample_id"] for r in read_csv(out)[1]] == ["a", "b"]
    with pytest.raises(SystemExit):  # 이미 있는 파일은 덮어쓰지 않음
        prepare.main(["merge", "--inputs", str(one), "--out", str(out)])
    with pytest.raises(ValueError):
        prepare.merge_rows([read_csv(one), read_csv(one)])
    (tmp_path / "two" / "b.npz").unlink()
    with pytest.raises(SystemExit):
        prepare.main(["merge", "--inputs", str(two), "--out", str(tmp_path / "x.csv")])
    assert not (tmp_path / "x.csv").exists()


def test_pretrain_words_need_train_and_val_people_from_aihub():
    rows = [{"source": s, "person_id": p, "word": w} for s, p, w in [
        ("aihub", "1", "둘다"), ("aihub", "2", "둘다"), ("aihub", "1", "학습만"),
        ("aihub", "3", "시험"), ("corpus", "1", "말뭉치"), ("corpus", "2", "말뭉치")]]
    split = {("aihub", "1"): "train", ("aihub", "2"): "val", ("aihub", "3"): "test",
             ("corpus", "1"): "train", ("corpus", "2"): "val"}
    assert prepare.pretrain_words(rows, split) == ["둘다"]


def test_results_are_appended_in_common_format(tmp_path):
    path = tmp_path / "exp.csv"
    for model in ("m1", "m2"):
        append_results(path, {"top1_acc": 0.123456}, exp="exp1", model=model, n=3)
    columns, rows = read_csv(path)
    assert columns == COLUMNS and [r["model"] for r in rows] == ["m1", "m2"]
    assert rows[0]["metric"] == "top1_acc" and rows[0]["value"] == "0.1235"


@pytest.mark.parametrize("name", list(ENCODERS))
def test_encoder_shapes(name):
    model = SignModel(name, 7).eval()
    assert model(torch.randn(4, 32, 96)).shape == (4, 7)
    assert model(torch.randn(1, 32, 96)).shape == (1, 7)  # predict는 하나씩 넣음


def test_augment_keeps_shape_and_zero_strength_is_identity():
    x = torch.randn(4, 32, 96)
    assert augment(x).shape == x.shape
    assert torch.allclose(augment(x, 0, 0, 0, 0), x, atol=1e-5)
    assert not torch.allclose(augment(x), x)


def easy_data(n_per_class, seed):
    """단어마다 다른 좌표 칸이 커지는, 아주 쉬운 가짜 데이터."""
    y = np.repeat(np.arange(3), n_per_class).astype(np.int64)
    X = np.random.default_rng(seed).normal(0, 0.1, (len(y), 32, 96)).astype(np.float32)
    for i, label in enumerate(y):
        X[i, :, label * 10:label * 10 + 10] += 1.0
    return X, y


@pytest.mark.parametrize("name", list(ENCODERS))
def test_each_encoder_can_learn_easy_data(name):
    train.set_seed(0)
    X, y = easy_data(32, 0)
    X_val, y_val = easy_data(10, 1)
    _, scores = train.fit(SignModel(name, 3), X, y, X_val, y_val, epochs=15, batch=16,
                          lr=3e-3, patience=15)
    assert scores["top1_acc"] > 0.9


@pytest.mark.parametrize("balance", ["weight", "sampler"])
def test_balance_options_run(balance):
    train.set_seed(0)
    X, y = easy_data(16, 0)
    keep = np.r_[0:16, 16:20, 32:34]  # 단어마다 16, 4, 2개
    _, scores = train.fit(SignModel("cnn1d", 3), X[keep], y[keep], X, y, balance=balance,
                          use_augment=True, epochs=3, batch=8)
    assert 0 <= scores["macro_f1"] <= 1


def test_encoder_stays_fixed_while_frozen():
    train.set_seed(0)
    X, y = easy_data(8, 0)
    model = SignModel("gru", 3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    train.fit(model, X, y, X, y, epochs=2, freeze=2, batch=8)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if k.startswith("encoder."))
    assert not torch.equal(before["head.weight"], after["head.weight"])


def test_pretrain_finetune_calibrate_predict(tmp_path, monkeypatch):
    """파일을 거치는 전체 흐름. 성능이 아니라 이어지는지만 본다."""
    samples = [(f"{p}_{w}_{n}", "fake", p, w, True)
               for p in ("p1", "p2") for w in "abcdef" for n in range(3)]
    index = make_data(tmp_path, samples)
    split = write_split(tmp_path, {("fake", "p1"): "train", ("fake", "p2"): "val"})
    words = tmp_path / "words.txt"
    words.write_text("\n".join("abcdef"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # models/, results/, checkpoints/를 임시 폴더에 만듦
    common = ["--encoder", "cnn1d", "--words", str(words), "--index", str(index),
              "--split-file", str(split), "--epochs", "7"]

    train.main(common + ["--name", "pretrain_cnn1d"])
    assert (tmp_path / "checkpoints/pretrain_cnn1d_s42/model.pt").is_file()
    assert not (tmp_path / "results/exp1_models.csv").exists()  # 사전학습은 결과표에 안 씀

    train.main(common + ["--pretrained", "checkpoints/pretrain_cnn1d_s42/model.pt",
                         "--name", "finetuned"])
    folder = tmp_path / "models/finetuned_s42"
    assert (folder / "val_outputs.npz").is_file()
    assert {r["metric"] for r in read_csv("results/exp1_models.csv")[1]} >= {"macro_f1"}

    calibrate.main(["--model-dir", str(folder)])
    kp = np.load(tmp_path / "p1_a_0.npz")["kp"]
    result = predict(kp, model_dir=folder)
    assert set(result) == KEYS and result["model_version"] == "finetuned_s42"
    assert len(result["candidates"]) == 3 and len(result["top5"]) == 5
    assert sum(t["prob"] for t in result["top5"]) <= 1 + 1e-6
    with pytest.raises(FileNotFoundError):
        predict(kp, model_dir=tmp_path / "없는폴더")


def test_features_match_hand_calculation():
    kp = np.zeros((5, 48, 2))
    kp[:, 4, 0] = np.arange(5)  # 왼 손목이 프레임마다 x로 1씩
    kp[:, 6 + 4] = (3, 4)  # 왼손 엄지 끝이 손 손목(6번)에서 거리 5
    f = make_features(kp)
    assert len(f) == 40
    assert f["left_path"] == 4 and f["left_speed_max"] == 1 and f["left_speed_std"] == 0
    assert f["left_x_range"] == 4 and f["left_x_move"] == 4 and f["left_y_range"] == 0
    assert f["left_tip4_mean"] == 5 and f["left_tip4_std"] == 0
    assert f["right_path"] == 0 and f["wrist_gap_mean"] == 2  # 0, 1, 2, 3, 4의 평균


def test_feature_matrix_keeps_names_and_is_finite():
    F, names = feature_matrix(np.random.default_rng(0).normal(size=(3, 32, 96)))
    assert F.shape == (3, len(names)) == (3, 40) and np.isfinite(F).all()
    assert len(set(names)) == len(names)


def make_motion_data(folder, people, words, per_word):
    """단어마다 왼 손목이 움직이는 거리가 다른 가짜 좌표."""
    rows = []
    rng = np.random.default_rng(3)
    for person in people:
        for number, word in enumerate(words):
            for n in range(per_word):
                kp = rng.normal(500, 2, (20, 48, 2)).astype(np.float32)
                kp[:, 0], kp[:, 1] = (700, 400), (500, 400)  # 어깨 너비 200
                kp[:, 4, 0] += np.linspace(0, 150 * number, 20)
                sample_id = f"{person}_{word}_{n}"
                path = folder / f"{sample_id}.npz"
                np.savez(path, kp=kp, fps=30)
                rows.append(dict(zip(INDEX, [sample_id, "fake", person, word, "", 20,
                                             str(path)])))
    index = folder / "index.csv"
    write_csv(index, INDEX, rows)
    return index


@pytest.mark.parametrize("kind", ["rf", "xgb"])
def test_baseline_trains_saves_and_reloads(tmp_path, monkeypatch, kind):
    words = ["a", "b", "c"]
    index = make_motion_data(tmp_path, ["p1", "p2"], words, 12)
    split = write_split(tmp_path, {("fake", "p1"): "train", ("fake", "p2"): "val"})
    words_file = tmp_path / "words.txt"
    words_file.write_text("\n".join(words), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    baseline.main(["--model", kind, "--words", str(words_file), "--index", str(index),
                   "--split-file", str(split)])

    [folder] = (tmp_path / "models").iterdir()
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert config["preprocess"]["seq_len"] == 32 and len(config["features"]) == 40
    scores = {r["metric"]: float(r["value"]) for r in read_csv("results/exp1_baseline.csv")[1]}
    assert scores["top1_acc"] > 0.9
    importance = read_csv(f"results/feature_importance_{folder.name}.csv")[1]
    assert len(importance) == 40 and importance[0]["feature"].startswith("left_")
    X, y = load_dataset("val", words, index, split, cache_dir=None)
    model = joblib.load(folder / "model.joblib")
    probs = baseline.full_probs(model, feature_matrix(X)[0], len(words))
    with np.load(folder / "val_outputs.npz") as saved:
        assert np.array_equal(saved["y"], y)
        assert np.allclose(calibrate.softmax(saved["logits"]), probs, atol=1e-5)


def test_baseline_stops_when_a_word_has_no_training_sample(tmp_path):
    index = make_motion_data(tmp_path, ["p1", "p2"], ["a", "b"], 3)
    split = write_split(tmp_path, {("fake", "p1"): "train", ("fake", "p2"): "val"})
    words_file = tmp_path / "words.txt"
    words_file.write_text("a\nb\n학습에없음", encoding="utf-8")
    with pytest.raises(SystemExit, match="학습에없음"):
        baseline.main(["--words", str(words_file), "--index", str(index),
                       "--split-file", str(split)])


def test_probs_of_untrained_classes_are_zero():
    class OnlyTwo:
        classes_ = np.array([0, 2])

        def predict_proba(self, F):
            return np.tile([0.25, 0.75], (len(F), 1))

    probs = baseline.full_probs(OnlyTwo(), np.zeros((2, 1)), 4)
    assert probs.tolist() == [[0.25, 0, 0.75, 0]] * 2


def test_first_candidate_is_model_best_and_other_words_choose_the_rest():
    top5 = [{"word": w, "prob": p} for w, p in zip("abcde", [.4, .2, .15, .15, .1])]
    count = {"x": {"d": 50, "e": 40}, "y": {"d": 50, "e": 40, "b": 1}}
    cooc = {"vocab": list("abcdexy"), "count": count}
    assert [c["word"] for c in rerank(top5, None, 1.0, cooc=cooc)] == ["a", "b", "c"]
    # 앞 단어가 없어도 함께 인식한 다른 단어로 나머지 두 칸을 고름
    chosen = rerank(top5, None, 1.0, cooc=cooc, others=["x", None, "y", "모르는 단어"])
    assert [c["word"] for c in chosen] == ["a", "d", "e"]
    calibration = {"threshold": None, "lambda": 1.0, "mix": 1}
    result = decide(top5, None, calibration, cooc=cooc, context_words=["x", "y"])
    assert result["context_used"] and result["candidates"] == rerank(
        top5, None, 1.0, cooc=cooc, mix=1, others=["x", "y"])
    assert not decide(top5, "x", calibration, cooc=cooc, context_words=[])["context_used"]


def test_reliability_and_confusion():
    probs = np.array([[.95, .05], [.95, .05], [.35, .65]])
    y = np.array([0, 1, 1])
    assert report.confusion(probs, y, 2).tolist() == [[1, 0], [1, 1]]
    points = report.reliability(probs, y)
    assert [n for _, _, n in points] == [1, 2] and points[1][1] == 0.5


def test_context_pairs_use_every_word_and_need_samples():
    y = np.array([0, 0, 1])
    pairs = context_eval.attach_samples([["a", "b"], ["a"]], ["a", "b"], y, 0)
    assert [(prev, others, int(y[i])) for prev, others, i in pairs] == [
        (None, ["b"], 0), ("a", ["a"], 1)]
    assert pairs == context_eval.attach_samples([["a", "b"], ["a"]], ["a", "b"], y, 0)
    with pytest.raises(ValueError, match="없는"):
        context_eval.attach_samples([["a", "c"]], ["a", "b", "c"], y, 0)


def test_report_evaluate_reject_and_context_flow(tmp_path, monkeypatch):
    """학습 -> 보정 -> 그림 -> 맥락 tune -> 시험 평가 -> 맥락 eval -> 거부 시험."""
    words = ["a", "b", "c"]
    index = make_motion_data(tmp_path, ["p1", "p2", "p3"], words, 6)
    split = write_split(tmp_path, {("fake", "p1"): "train", ("fake", "p2"): "val",
                                   ("fake", "p3"): "test"})
    (tmp_path / "words.txt").write_text("\n".join(words), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    where = ["--index", str(index), "--split-file", str(split)]
    train.main(["--encoder", "cnn1d", "--words", "words.txt", "--epochs", "3",
                "--name", "m"] + where)
    folder = tmp_path / "models/m_s42"
    model = ["--model-dir", str(folder)]
    calibrate.main(model)
    val_before = (folder / "val_outputs.npz").read_bytes()

    report.main(model)
    assert [r["word"] for r in read_csv("results/per_word_m_s42.csv")[1]] == words
    for name in ("confusion_m_s42.png", "reliability_m_s42.png"):
        assert (tmp_path / "results/figures" / name).stat().st_size > 1000

    write_csv("seq.csv", ["scenario", "seq_id", "words", "use"],
              [{"scenario": "s", "seq_id": 1, "words": "a b c", "use": "tune"},
               {"scenario": "s", "seq_id": 2, "words": "c a", "use": "eval"}])
    bigram = {"vocab": words, "prob": {a: {b: 1 / 3 for b in words} for a in words}}
    (tmp_path / "bigram.json").write_text(json.dumps(bigram), encoding="utf-8")
    cooc = {"vocab": words, "count": {"a": {"b": 5}}}
    (tmp_path / "cooc.json").write_text(json.dumps(cooc), encoding="utf-8")
    context = model + ["--sequences", "seq.csv", "--bigram", "bigram.json",
                       "--cooc", "cooc.json"]
    context_eval.main(context + ["--use", "tune"])
    tune = read_csv("results/exp1_context_m_s42_tune.csv")[1]
    assert len(tune) == 6 * 5 * 2 and {r["n"] for r in tune} == {"3"}

    with pytest.raises(SystemExit):  # lambda, mix를 적기 전
        context_eval.main(context + ["--use", "eval"])
    path = folder / "calibration.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    values.update({"lambda": 0.5, "mix": 0.5, "threshold": 0.3})
    path.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(SystemExit):  # 시험 분할 점수가 아직 없음. 검증 점수를 대신 쓰지 않음
        context_eval.main(context + ["--use", "eval"])

    final_eval.main(model + ["--split", "val"] + where)
    assert not (folder / "test_outputs.npz").exists()
    final_eval.main(model + ["--split", "test", "--out", "results/test.csv"] + where)
    assert (folder / "val_outputs.npz").read_bytes() == val_before
    with np.load(folder / "test_outputs.npz") as saved:
        assert len(saved["y"]) == 18
    rows = read_csv("results/test.csv")[1]
    assert {r["condition"] for r in rows} == {"all", "source_fake", "fake_person1"}
    assert {r["eval_split"] for r in rows} == {"test"}
    assert all("p3" not in r.values() for r in rows)  # 원본 사람 번호는 남기지 않음

    context_eval.main(context + ["--use", "eval"])
    eval_rows = read_csv("results/exp1_context_m_s42_eval.csv")[1]
    assert [r["lambda"] for r in eval_rows] == ["0", "0.5"] and eval_rows[0]["n"] == "2"

    outside = read_csv(index)[1][:5]
    write_csv("outside.csv", INDEX, [{**r, "word": "목록밖"} for r in outside])
    reject_eval.main(model + ["--index", "outside.csv"])
    table = read_csv("results/exp1_reject_m_s42.csv")[1]
    rates = [float(r["false_confirm_rate"]) for r in table]
    assert rates == sorted(rates, reverse=True) and table[0]["n"] == "5"
    write_csv("mixed.csv", INDEX, outside)  # 목록 안의 단어가 섞임
    with pytest.raises(SystemExit):
        reject_eval.main(model + ["--index", "mixed.csv"])


def test_ensemble_probs_matches_second_test_formula():
    """두 번째 시험 코드(second_test_v2.py)와 같은 계산인지 손으로 맞춘다."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    p = (calibrate.softmax(a, 1.0) + calibrate.softmax(b, 1.0)) / 2
    want = calibrate.softmax(np.log(p + 1e-12), 1.25)
    assert np.allclose(ensemble_probs([a, b], 1.25), want)
    assert np.allclose(ensemble_probs([a, b], 1.25).sum(1), 1)


def test_predict_ensemble_uses_recipe_values(tmp_path, monkeypatch):
    """모델 폴더의 calibration 값이 아니라 recipe의 온도와 기준값을 쓴다."""
    from pathlib import Path

    import torch

    from src.recognition import predict as pr

    vocab = ["a", "b", "c"]

    class Fixed(torch.nn.Module):
        def __init__(self, logit):
            super().__init__()
            self.logit = torch.tensor([logit])

        def forward(self, x):
            return self.logit

    members = {"m1": Fixed([4.0, 0.0, 0.0]), "m2": Fixed([2.0, 1.0, 0.0])}
    monkeypatch.setattr(pr, "load_model", lambda d: (members[Path(d).name], vocab, {}, {"temperature": 9, "threshold": 0.0}))
    monkeypatch.setattr(pr, "preprocess_with_config", lambda kp, cfg: np.zeros((3, 2), dtype=np.float32))
    recipe = tmp_path / "ens.json"
    recipe.write_text(json.dumps({"members": ["m1", "m2"], "temperature": 1.25, "threshold": 0.72,
                                  "reject_threshold": 0.34, "lambda": 0.25, "mix": 1}), encoding="utf-8")
    result = predict_ensemble(np.zeros((3, 48, 2)), recipe=recipe)
    want = ensemble_probs([np.array([[4.0, 0, 0]]), np.array([[2.0, 1, 0]])], 1.25)[0]
    assert result["top5"][0]["word"] == "a" and abs(result["top5"][0]["prob"] - want[0]) < 1e-6
    assert result["status"] == ("confirmed" if want[0] >= 0.72 else "candidates")
    assert set(result) == KEYS and result["model_version"] == "ens"
