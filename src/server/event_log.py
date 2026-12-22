"""시연 서버가 한 일을 한 줄씩 파일에 남긴다 (속도 측정, 역할극 기록, 오류 추적용).

logs/server_YYYYMMDD.jsonl 에 사건 하나가 JSON 한 줄이다. 읽을 때는 한 줄씩 json.loads 하면 된다.
좌표(프레임)는 양이 크고 몸 움직임 기록이라 남기지 않는다. 단어, 상태, 시간만 남긴다.

환경 변수
    SIB_LOG_DIR  로그 폴더 (기본 logs)
    SIB_LOG=0    로그를 남기지 않는다

로그를 쓰다 실패해도 서버는 멈추지 않는다 (처음 한 번만 화면에 알린다).
"""
import json
import os
import threading
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(os.environ.get("SIB_LOG_DIR", "logs"))
ENABLED = os.environ.get("SIB_LOG") != "0"

_lock = threading.Lock()
_warned = False


def log_event(event, **fields):
    """사건 하나를 남긴다. 시각(time)과 종류(event)가 앞에 붙는다."""
    global _warned
    if not ENABLED:
        return
    try:
        now = datetime.now().astimezone()
        line = json.dumps({"time": now.isoformat(timespec="milliseconds"), "event": event, **fields},
                          ensure_ascii=False, default=str)
        path = LOG_DIR / f"server_{now:%Y%m%d}.jsonl"
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:  # 로그 때문에 시연이 멈추면 안 된다
        if not _warned:
            _warned = True
            print(f"[event_log] 로그를 쓰지 못해요 (서버는 계속 동작): {type(e).__name__}: {e}")


def result_fields(result):
    """predict 결과에서 로그에 남길 것만 뽑는다 (후보 전체나 좌표는 남기지 않는다)."""
    top5 = result.get("top5") or []
    top1 = top5[0] if top5 else {}
    return {"word": result.get("word"), "status": result.get("status"),
            "top1": top1.get("word"), "top1_prob": round(top1.get("prob", 0.0), 4),
            "model_version": result.get("model_version"), "model_ms": result.get("latency_ms"),
            "context_used": result.get("context_used")}
