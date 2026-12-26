"""서버 로그(src/server/event_log.py)와 app.py의 로그 호출 시험.

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_event_log.py -q
"""
import json

import pytest

from src.server import event_log


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(event_log, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(event_log, "ENABLED", True)
    return tmp_path / "logs"


def read_lines(log_dir):
    (path,) = log_dir.glob("server_*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_log_event_writes_one_json_line_per_event(log_dir):
    event_log.log_event("word_result", word="카드", wall_ms=12)
    event_log.log_event("summary", guard="pass")
    first, second = read_lines(log_dir)
    assert first["event"] == "word_result" and first["word"] == "카드" and first["wall_ms"] == 12
    assert "time" in first and second["event"] == "summary"


def test_log_event_can_be_turned_off(log_dir, monkeypatch):
    monkeypatch.setattr(event_log, "ENABLED", False)
    event_log.log_event("word_result", word="카드")
    assert not log_dir.exists()


def test_log_failure_does_not_stop_the_server(tmp_path, monkeypatch, capsys):
    blocked = tmp_path / "not_a_folder"
    blocked.write_text("파일이라 폴더를 만들 수 없다")
    monkeypatch.setattr(event_log, "LOG_DIR", blocked / "logs")
    monkeypatch.setattr(event_log, "ENABLED", True)
    monkeypatch.setattr(event_log, "_warned", False)
    event_log.log_event("word_result", word="카드")  # 예외가 나오면 안 된다
    event_log.log_event("word_result", word="카드")
    assert capsys.readouterr().out.count("로그를 쓰지 못해요") == 1  # 안내는 한 번만


def test_result_fields_keeps_only_what_we_need():
    result = {"status": "confirmed", "word": "카드", "model_version": "v2_ensemble", "latency_ms": 34,
              "context_used": True, "top5": [{"word": "카드", "prob": 0.912345}, {"word": "돈", "prob": 0.05}],
              "candidates": ["너무 길어서 남기지 않는다"]}
    fields = event_log.result_fields(result)
    assert fields == {"word": "카드", "status": "confirmed", "top1": "카드", "top1_prob": 0.9123,
                      "model_version": "v2_ensemble", "model_ms": 34, "context_used": True}
    assert event_log.result_fields({"status": "unknown"})["top1"] is None  # top5가 비어도 안전


def test_app_logs_recognition_summary_and_errors(log_dir, monkeypatch):
    from fastapi.testclient import TestClient

    from src.server import app as A
    from src.server.session import Session

    monkeypatch.setattr(A, "session", Session())
    monkeypatch.setattr(A, "handlers", None)  # warmup 안 읽는다
    result = {"status": "confirmed", "word": "카드", "candidates": [], "context_used": False,
              "model_version": "t", "latency_ms": 5, "top5": [{"word": "카드", "prob": 0.9}]}
    monkeypatch.setattr(A, "recognize", lambda segment, prev, ctx: result)
    monkeypatch.setattr(A, "classify_inquiry",  # 진짜 Ollama를 부르지 않는다
                        lambda words: {"status": "ok", "key": "S1", "recommend": "공통-1", "source": "ollama"})
    monkeypatch.setattr(A, "summarize", lambda words: {"guard": "pass", "sentence": "카드예요.",
                                                       "source": "llm", "gen_ms": 7})
    segment = {"type": "word_segment", "frames": [[[0.0, 0.0, 0.0]] * 75], "fps": 20, "width": 640, "height": 480}
    with TestClient(A.app) as client, client.websocket_connect("/ws/customer") as ws:
        ws.receive_json()
        ws.send_json(segment)
        while ws.receive_json().get("type") != "state":
            pass
        ws.send_json({"type": "stream_frames", "frames": []})  # stream_start 없이: 오류
        assert ws.receive_json()["code"] == "bad_state"
        ws.send_json({"type": "done"})
        ws.receive_json()
        ws.send_json({"type": "send"})
        while ws.receive_json().get("type") != "state":
            pass
    events = {e["event"]: e for e in read_lines(log_dir)}
    assert events["word_result"]["word"] == "카드" and events["word_result"]["wall_ms"] >= 0
    assert events["word_result"]["model_version"] == "t" and events["word_result"]["prev_word"] is None
    assert events["session_error"]["code"] == "bad_state"
    assert events["summary"]["guard"] == "pass" and events["summary"]["gen_ms"] == 7
    assert "0.0, 0.0, 0.0" not in json.dumps(events)  # 보낸 좌표 값은 로그에 남기지 않는다
