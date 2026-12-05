"""개수 보고서, 관절 확인 그림, 후보 단어 파일을 시험한다."""
import numpy as np
import pytest

from src.extract.check_outputs import INDEX_COLUMNS
from src.extract.coverage_report import coverage, load_rows
from src.extract.joint_figure import best_frame, main as figure_main, pick_rows
from src.record.storage import validate_labels
from src.utils import read_csv, write_csv


def test_candidate_words_are_usable():
    rows = read_csv("assets/words_candidates.csv")[1]
    words = [r["word"] for r in rows]
    assert len(words) == len(set(words)) == 91
    assert sum(r["status"] == "확정" for r in rows) == 26
    assert sum(r["status"] == "확장" for r in rows) == 35
    validate_labels("P01", "front", words)


def row(word, source, person):
    return {"word": word, "source": source, "person_id": f"{source}_{person}"}


def test_coverage_counts_samples_and_signers():
    rows = [row("카드", "aihub", 1), row("카드", "aihub", 1), row("카드", "aihub", 2),
            row("카드", "team", 1), row("없는말", "corpus", 1), row("none", "team", 1)]
    report, unknown = coverage(rows, [{"word": "카드", "kind": "인식"}, {"word": "돈"}])
    card, money = report
    assert (card["aihub_samples"], card["aihub_signers"], card["team_samples"]) == (3, 2, 1)
    assert money["aihub_samples"] == 0 and money["corpus_signers"] == 0
    assert dict(unknown) == {"없는말": 1}
    assert not any("person" in key for key in card)


def test_load_rows_needs_source(tmp_path):
    path = tmp_path / "segments.csv"
    write_csv(path, ["person_id", "word"], [{"person_id": "corpus_J", "word": "카드"}])
    with pytest.raises(ValueError):
        load_rows([path])
    assert load_rows([path], "corpus")[0]["source"] == "corpus"


def test_joint_figure(tmp_path):
    rows = []
    for i in range(3):
        kp = np.random.default_rng(i).uniform(100, 600, (4, 48, 2)).astype(np.float32)
        kp[0] = np.nan
        np.savez(tmp_path / f"{i}.npz", kp=kp, fps=30.0)
        rows.append({"sample_id": str(i), "source": "aihub", "person_id": "aihub_1",
                     "word": "카드", "view": "front", "n_frames": "4", "path": f"{i}.npz"})
    assert best_frame(np.load(tmp_path / "0.npz")["kp"]) != 0
    assert len(pick_rows(rows, 2)) == 2
    write_csv(tmp_path / "index.csv", INDEX_COLUMNS, rows)
    out = tmp_path / "figures" / "joint.png"
    figure_main(["--index", str(tmp_path / "index.csv"), "--root", str(tmp_path),
                 "--out", str(out)])
    assert out.stat().st_size > 1000
