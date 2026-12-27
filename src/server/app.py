"""시연 서버: 한 페이지의 고객 패널과 직원 패널을 WebSocket으로 연결한다.

상담방(room): 브라우저 탭마다 무작위 번호를 만들어 /ws/customer?room=번호, /ws/staff?room=번호로 접속하면
같은 번호끼리만 상담 하나를 함께 쓴다. 그래서 여러 사람이 동시에 체험할 수 있다.
번호를 안 붙이면 "default" 방 하나를 쓴다 (예전과 같음). 공개 배포(SIB_PUBLIC=1)에서는 번호가 꼭 있어야 한다.

실행 (sign-in-bank 폴더에서):
    uvicorn src.server.app:app --reload
브라우저: http://localhost:8000

메시지 형식은 src/server/messages.md.
인식·문장 정리·카드는 src/server/handlers.py(팀원 담당)의 함수를 쓰고,
아직 없으면 이 파일 아래쪽의 가짜 함수를 쓴다.
"""
import asyncio
import csv
import json
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.llm.classify import CLASSIFY_ERROR, CLASSIFY_TIMEOUT, classify_inquiry
from src.server import demo_data, sign_media
from src.server.event_log import log_event, result_fields
from src.server.session import Session, SessionError

try:
    from src.server import handlers
except Exception as e:  # 모듈이 없거나, 읽다가 오류 (예: 레포의 인식 코드가 없음)
    print(f"[app] handlers.py를 쓰지 못해서 가짜 함수로 동작해요: {type(e).__name__}: {e}")
    handlers = None

try:  # 인식 담당의 가짜 함수 (src/recognition/README.md)
    from src.recognition.predict import fake_predict
except ImportError:
    fake_predict = None

HERE = Path(__file__).parent
CARDS_JSON = HERE / "cards" / "cards.json"
RECOGNIZE_TIMEOUT = 10
SUMMARY_TIMEOUT = 35


async def classify_safely(words):
    try:
        return await run(classify_inquiry, words, timeout=CLASSIFY_TIMEOUT + 1)
    except Exception as e:
        log_event("classification_error", error=type(e).__name__)
        return dict(CLASSIFY_ERROR)


NO_BODY_SEC = 2.0  # 두 어깨가 이만큼 계속 안 잡히면 no_body 알림 (초)

ROLES = ("customer", "staff")
ALLOWED = {
    "customer": {"word_segment", "word_pick", "word_edit", "done", "send", "card_answer", "handoff",
                 "stream_start", "stream_frames", "stream_end", "intent", "reset"},
    "staff": {"card", "handoff", "reset"},
}


# ---------- 가짜 함수 (handlers.py가 준비되면 자동으로 안 씀) ----------

def _own_fake(status):
    """src.recognition.predict.fake_predict를 못 읽을 때 쓰는 같은 형식의 가짜 결과"""
    cands = [{"word": w, "prob": p, "score": p} for w, p in (("카드", 0.41), ("통장", 0.33), ("돈", 0.12))]
    top5 = [{"word": c["word"], "prob": c["prob"]} for c in cands] + \
           [{"word": "어제", "prob": 0.08}, {"word": "멈추다", "prob": 0.06}]
    return {"status": status, "word": "카드" if status == "confirmed" else None,
            "candidates": cands, "top5": top5, "context_used": False, "threshold": None,
            "model_version": "fake-server", "latency_ms": 0}


def fake_recognize(segment, prev_word=None, context_words=None):
    """웹캠 연결 전 테스트용. segment의 test(confirmed/candidates/unknown)로 결과를 고른다.
    test_word가 있으면 confirmed의 단어를 그 단어로 바꾼다 (시연 버튼 이름과 맞추려고)"""
    time.sleep(0.3)
    status = segment.get("test", "confirmed")
    result = fake_predict(status=status) if fake_predict else _own_fake(status)
    word = segment.get("test_word")
    if status == "confirmed" and word:
        result = {**result, "word": word,
                  "candidates": [{"word": word, "prob": 0.91, "score": 0.91}]
                  + [c for c in result.get("candidates", []) if c.get("word") != word][:2]}
    return result


def fake_summarize(words):
    """미인식이 있으면 검사에서 막힘, 없으면 단어를 이은 임시 문장"""
    t0 = time.time()
    time.sleep(1.0)
    if any(w is None for w in words):
        return {"guard": "blocked", "sentence": None, "source": "template",
                "gen_ms": int((time.time() - t0) * 1000)}
    return {"guard": "pass", "sentence": " ".join(words) + " (임시 문장)", "source": "template",
            "gen_ms": int((time.time() - t0) * 1000)}


FAKE_CARDS = [
    {"id": "D-card-stop", "kind": "decision", "scenario": "카드 분실",
     "question": "지금 카드를 멈출까요?",
     "options": [{"value": "yes", "text": "예"}, {"value": "no", "text": "아니요"}]},
    {"id": "R-id-card", "kind": "response", "scenario": "공통", "text": "신분증을 주세요."},
]


def load_cards():
    if handlers and hasattr(handlers, "get_cards"):
        return handlers.get_cards()
    if CARDS_JSON.exists():
        return json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    return FAKE_CARDS


recognize = getattr(handlers, "recognize", None) or fake_recognize
recognize_keypoints = getattr(handlers, "recognize_keypoints", None)
rerank = getattr(handlers, "rerank", None)  # 없으면 후보를 다시 고르지 않음
# 실시간 자르기는 레포의 segment.py와 to_common.py가 필요하다 (handlers.py를 통해)
STREAM_OK = all(getattr(handlers, n, None) for n in ("new_segmenter", "frame_to_common", "recognize_keypoints"))
summarize = getattr(handlers, "summarize", None) or fake_summarize


def rerank_all(r):
    """다른 칸이 바뀌었을 때 저장해 둔 top5로 후보를 다시 고른다 (모델은 다시 안 돌림).
    고객이 고른 단어와 상태는 바꾸지 않는다"""
    if not rerank:
        return
    for x in r.session.rerank_inputs():
        try:
            r.session.apply_rerank(x["index"], rerank(x["top5"], x["prev_word"], x["context_words"]))
        except Exception as e:
            print(f"[app] {x['index']}번 칸 후보 다시 고르기 실패: {type(e).__name__}: {e}")


# ---------- 서버 ----------

app = FastAPI(title="Sign-in Bank 시연 서버")
# 다른 주소에서 연 화면(파일로 연 index.html?server=…, 다른 노트북)도 /card-resources, /reset 응답을 읽게 허락.
# 배포할 때는 SIB_CORS_ORIGINS에 화면 주소만 쉼표로 적어 좁힘 (예: https://bank.example.com)
CORS_ORIGINS = [o.strip() for o in os.environ.get("SIB_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])
DEMO = demo_data.load()  # 시연용 가상 고객 데이터 (assets/demo_customer.json)

# ---------- 상담방 ----------

PUBLIC = os.environ.get("SIB_PUBLIC") == "1"                          # 공개 배포: 방 번호 필수
MAX_ROOMS = int(os.environ.get("SIB_MAX_ROOMS", "30"))                # 동시에 열 수 있는 상담 수
ROOM_IDLE_SEC = float(os.environ.get("SIB_ROOM_IDLE_SEC", "600"))     # 아무도 안 붙은 방을 지우기까지 (초)
MAX_TABS = int(os.environ.get("SIB_MAX_TABS", "4"))                   # 한 방, 한 패널에 붙을 수 있는 탭 수
MAX_MSG_CHARS = int(os.environ.get("SIB_MAX_MSG_CHARS", "2000000"))   # 메시지 하나의 최대 길이 (글자)
DEFAULT_ROOM = "default"
ROOM_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")                       # 화면이 crypto.randomUUID()로 만듦


class Room:
    """상담 한 건: 상태(session), 붙어 있는 탭(clients), 하던 실시간 자르기(stream)"""

    def __init__(self, rid):
        self.id = rid
        self.session = Session()
        self.clients = {role: set() for role in ROLES}
        self.stream = None  # 실시간 자르기 중이면 {"seg", "width", "height", "fps", "ins", "edit", "motion", "lost", "ws"}
        self.stopped = False  # 서버가 화면이 바뀌어 자르기를 멈춤 → 다음 stream_start 전까지 늦은 프레임은 버림
        self.seen = time.monotonic()

    def empty(self):
        return not any(self.clients.values())

    def reset(self):
        self.session = Session()
        self.stream = None
        self.stopped = False


rooms = {}


def room_id(value):
    """주소의 ?room= 값 확인. 없으면 default 방 (공개 배포에서는 오류)"""
    if not value:
        if PUBLIC:
            raise SessionError("bad_room", "상담방 번호가 없어요. 화면을 새로고침해 주세요")
        return DEFAULT_ROOM
    if value != DEFAULT_ROOM and not ROOM_RE.match(value):
        raise SessionError("bad_room", "상담방 번호 형식이 틀렸어요 (영문·숫자·-·_ 8~64자)")
    if value == DEFAULT_ROOM and PUBLIC:
        raise SessionError("bad_room", "공개 배포에서는 default 방을 쓸 수 없어요")
    return value


def purge_idle():
    """아무도 안 붙은 지 ROOM_IDLE_SEC가 지난 방을 지운다 (상담 내용도 같이 사라짐)"""
    now = time.monotonic()
    for rid, r in list(rooms.items()):
        if r.empty() and now - r.seen > ROOM_IDLE_SEC:
            del rooms[rid]


def make_space():
    """자리가 꽉 찼을 때, 빈 방(탭이 다 닫혀 새로고침을 기다리던 방)을 가장 오래된 것부터 하나 지운다.
    쓰고 있는 방(탭이 붙어 있는 방)은 지우지 않는다"""
    empty = sorted((r for r in rooms.values() if r.empty()), key=lambda r: r.seen)
    if not empty:
        return False
    del rooms[empty[0].id]
    return True


def get_room(rid):
    """방을 찾거나 새로 만든다. 너무 많으면 자리를 만들어 보고, 그래도 없으면 busy"""
    r = rooms.get(rid)
    if r is None:
        purge_idle()
        if len(rooms) >= MAX_ROOMS and not make_space():
            raise SessionError("busy", "지금 체험하는 분이 많아요. 잠시 뒤 다시 들어와 주세요", retry=True)
        r = rooms[rid] = Room(rid)
    r.seen = time.monotonic()
    return r


async def send_to(r, role, message):
    """한 방의 한 패널(연결된 탭 전부)에 보내기. 끊긴 연결은 정리"""
    dead = []
    for ws in list(r.clients[role]):
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        r.clients[role].discard(ws)


async def send_both(r, message):
    for role in ROLES:
        await send_to(r, role, message)


def wall_ms(t0):
    """t0(time.perf_counter 값)부터 지금까지 걸린 시간(ms). 기다린 시간까지 포함한다"""
    return round((time.perf_counter() - t0) * 1000)


async def run(fn, *args, timeout):
    """동기 함수를 다른 스레드에서 실행해 패널이 멈추지 않게 한다"""
    return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout)


async def recognize_and_add(r, call, ins=None, edit=None, extra=None):
    """인식 함수 call(prev_word, context_words)을 부르고 결과를 단어 칸에 넣는다.
    word_segment와 실시간 자르기가 같이 쓴다"""
    r.session.check_segment(ins, edit)
    prev = r.session.prev_word(ins, edit)
    context = r.session.context_words(ins, edit)
    await send_to(r, "customer", {"type": "status", "busy": True, "stage": "recognize"})
    t0 = time.perf_counter()
    started = r.session  # 인식하는 동안 [처음으로](/reset)를 누르면 새 상담이 됨 → 늦게 온 결과는 버림
    try:
        result = await run(call, prev, context, timeout=RECOGNIZE_TIMEOUT)
    except FileNotFoundError as e:
        log_event("recognize_error", code="model_missing", error=type(e).__name__, wall_ms=wall_ms(t0))
        raise SessionError("model_missing", "인식 모델이 준비되지 않았어요. 직원에게 알려 주세요")
    except ValueError as e:
        # 좌표 모양이 틀렸거나 두 어깨가 보이는 프레임이 없음
        log_event("recognize_error", code="body_not_seen", error=str(e)[:100], wall_ms=wall_ms(t0))
        raise SessionError("recognize_failed", "몸이 잘 보이지 않았어요. 어깨와 두 손이 화면에 들어오게 다시 해 주세요",
                           retry=True)
    except Exception as e:
        log_event("recognize_error", code="recognize_failed", error=type(e).__name__, wall_ms=wall_ms(t0))
        raise SessionError("recognize_failed", f"인식에 실패했어요. 다시 해 주세요 ({type(e).__name__})",
                           retry=True)
    finally:
        await send_to(r, "customer", {"type": "status", "busy": False, "stage": "recognize"})
    if r.session is not started:
        log_event("stale_result", stage="recognize", wall_ms=wall_ms(t0))
        return
    index = r.session.add_word(result, ins, edit)
    log_event("word_result", index=index, prev_word=prev, wall_ms=wall_ms(t0),
              segment_frames=(extra or {}).get("segment", {}).get("frames"), **result_fields(result))
    await send_to(r, "customer", {"type": "word_result", "index": index, **result, **(extra or {})})
    rerank_all(r)


async def recognize_segments(r, segments):
    """실시간 자르기가 끝낸 구간들을 차례로 인식. 첫 구간만 정해 둔 칸(insert/edit)에, 나머지는 맨 뒤에"""
    for seg in segments:
        if r.stream is None:  # 앞 구간을 인식하는 동안 처음으로 돌아감 / 화면이 바뀜 → 남은 구간은 버림
            return
        ins, edit = r.stream["ins"], r.stream["edit"]
        r.stream["ins"] = r.stream["edit"] = None
        await recognize_and_add(r, lambda p, c, kp=seg.kp: recognize_keypoints(kp, p, c), ins, edit,
                                extra={"segment": {"first": seg.first, "last": seg.last,
                                                   "frames": int(len(seg.kp))}})


async def stop_stream(r, reason):
    """화면이 바뀌면(다 말했어요, 카드, 버튼 답, 넘김 등) 하던 실시간 자르기를 끝낸다.
    손을 들고 있던 단어는 인식하지 않고 버린다 (버튼을 누르는 손을 수어로 잘못 읽지 않게)"""
    if r.stream is None:
        return
    if r.stream["motion"]:
        await send_to(r, "customer", {"type": "motion", "in_motion": False})
    if r.stream.get("lost"):
        await send_to(r, "customer", {"type": "no_body", "lost": False})
    log_event("stream_stop", reason=reason, frames=r.stream["seg"].n)
    r.stream = None
    r.stopped = True
    await send_to(r, "customer", {"type": "stream_stop", "reason": reason})


async def set_motion(r, value):
    """손을 들어 단어를 하는 중인지 바뀔 때만 고객 패널에 알린다"""
    if r.stream is not None and r.stream["motion"] != value:
        r.stream["motion"] = value
        await send_to(r, "customer", {"type": "motion", "in_motion": value})


async def set_lost(r, value):
    """몸(두 어깨)이 안 잡히는 중인지 바뀔 때만 고객 패널에 알린다"""
    if r.stream is not None and r.stream["lost"] != value:
        r.stream["lost"] = value
        log_event("no_body", lost=value)
        await send_to(r, "customer", {"type": "no_body", "lost": value})


async def handle(r, role, msg):
    """메시지 하나 처리. 끝나면 state를 두 패널에 보낸다 (stream_frames는 바뀐 게 있을 때만)"""
    kind = msg.get("type")
    if kind not in ALLOWED["customer"] | ALLOWED["staff"]:
        raise SessionError("unknown_type", f"없는 메시지 종류예요: {kind}")
    if kind not in ALLOWED[role]:
        raise SessionError("not_allowed", f"{role} 패널은 {kind}를 보낼 수 없어요")

    if kind == "word_segment":
        for key in ("frames", "fps", "width", "height"):
            if key not in msg:
                raise SessionError("bad_input", f"word_segment에 {key}가 없어요")
        # 시연 페이지의 테스트 버튼("test")은 항상 가짜 인식으로
        fn = fake_recognize if "test" in msg else recognize
        await recognize_and_add(r, lambda p, c: fn(msg, p, c),
                                msg.get("insert_index"), msg.get("edit_index"))

    elif kind == "stream_start":
        if not STREAM_OK:
            raise SessionError("stream_unavailable", "실시간 자르기를 쓸 수 없어요 (handlers.py나 segment.py를 읽지 못함)")
        for key in ("fps", "width", "height"):
            if key not in msg:
                raise SessionError("bad_input", f"stream_start에 {key}가 없어요")
        ins, edit = msg.get("insert_index"), msg.get("edit_index")
        r.session.check_segment(ins, edit)  # 버튼 화면(camera off)이면 여기서 bad_state
        try:
            seg = handlers.new_segmenter(msg["fps"])
        except ValueError as e:
            raise SessionError("bad_input", str(e))
        r.stream = {"seg": seg, "width": msg["width"], "height": msg["height"], "fps": msg["fps"],
                  "ins": ins, "edit": edit, "motion": False, "lost": False}
        r.stopped = False
        log_event("stream_start", fps=msg["fps"], width=msg["width"], height=msg["height"])

    elif kind == "stream_frames":
        if r.stream is None:
            if r.stopped:
                return  # 서버가 화면이 바뀌어 멈춘 뒤 늦게 도착한 프레임 → 오류 없이 버림
            raise SessionError("bad_state", "stream_start를 먼저 보내 주세요")
        frames = msg.get("frames")
        if not isinstance(frames, list):
            raise SessionError("bad_input", "frames가 목록이 아니에요")
        done = []
        for landmarks in frames:
            try:
                frame = handlers.frame_to_common(landmarks, r.stream["width"], r.stream["height"])
            except ValueError as e:
                raise SessionError("bad_input", str(e))
            done += r.stream["seg"].push(frame)
        await set_motion(r, r.stream["seg"].in_motion)
        await set_lost(r, r.stream["seg"].body_lost_frames >= NO_BODY_SEC * r.stream["fps"])
        if not done:
            return  # 아직 끝난 단어가 없음 (프레임마다 state를 보내지 않음)
        await recognize_segments(r, done)

    elif kind == "stream_end":
        if r.stream is None:
            if r.stopped:
                return  # 서버가 이미 멈춤 (stream_stop을 보냈음)
            raise SessionError("bad_state", "진행 중인 실시간 자르기가 없어요")
        seg = r.stream["seg"]
        done = seg.flush()
        await set_motion(r, False)
        await set_lost(r, False)
        try:
            await recognize_segments(r, done)
        finally:
            log_event("stream_end", frames=seg.n)
            r.stream = None  # 인식하는 동안 처음으로 돌아가 이미 None이어도 괜찮음

    elif kind == "word_pick":
        r.session.pick(msg.get("index"), msg.get("word"))
        rerank_all(r)

    elif kind == "word_edit":
        r.session.edit(msg.get("op"), msg.get("index"), msg.get("word"))
        rerank_all(r)

    elif kind == "done":
        result = r.session.done()  # review / retry(알아들은 게 없음) / fallback(그림 버튼으로)
        await stop_stream(r, "done")
        if result["type"] == "review":
            await send_to(r, "customer", result)
        else:
            log_event("attempt_failed", fails=result["fails"], reason=result["reason"],
                      fallback=result["type"] == "fallback")
            await send_both(r, result)  # 직원 화면도 고객이 몇 번째 다시 하는지 봄

    elif kind == "intent":
        summary = r.session.pick_intent(msg.get("value"), msg.get("text"))
        log_event("intent", round=summary["round"], value=summary["intent"]["value"])
        await send_to(r, "staff", summary)
        await send_to(r, "customer", {"type": "sent", "guard": "none"})

    elif kind == "send":
        words = r.session.start_send()
        started = r.session  # 문장을 만드는 동안 [처음으로](/reset)를 누르면 새 상담이 됨 → 늦게 온 결과는 버림
        await stop_stream(r, "send")
        await send_both(r, {"type": "status", "busy": True, "stage": "summary"})
        t0 = time.perf_counter()
        classification_task = asyncio.create_task(classify_safely(words))
        try:
            result = await run(summarize, words, timeout=SUMMARY_TIMEOUT)
        except Exception as e:
            result = {"guard": "error", "sentence": None, "source": "none", "gen_ms": None}
            log_event("summary_error", error=type(e).__name__, wall_ms=wall_ms(t0))
        finally:
            classification = await classification_task
            await send_both(r, {"type": "status", "busy": False, "stage": "summary"})
        if r.session is not started:
            log_event("stale_result", stage="summary", wall_ms=wall_ms(t0))
            return
        summary = r.session.finish_send(result)
        summary["classification"] = classification
        log_event("summary", round=summary["round"], words=summary["words"], guard=summary["guard"],
                  source=summary["source"], gen_ms=summary["gen_ms"], wall_ms=wall_ms(t0))
        await send_to(r, "staff", summary)
        await send_to(r, "customer", {"type": "sent", "guard": summary["guard"],
                                   "classification": summary["classification"]})

    elif kind == "card":
        card = next((c for c in load_cards() if c.get("id") == msg.get("card_id")), None)
        if card is None:
            raise SessionError("unknown_card", f"없는 카드예요: {msg.get('card_id')}")
        example = demo_data.examples_for(card, DEMO)  # 가상 고객 데이터 (카드 목록, 받는 분 등)
        if example:
            card = {**card, "example": example}
        shown = r.session.send_card(card)
        await stop_stream(r, "card")  # 화면이 새 카드로 바뀜. 수어로 답하는 카드면 고객 화면이 새로 켬
        await send_to(r, "customer", shown)

    elif kind == "card_answer":
        answered = r.session.answer_card(msg.get("card_id"), msg.get("answer"))
        await stop_stream(r, "card_answer")
        await send_to(r, "staff", answered)

    elif kind == "reset":
        # 처음으로: POST /reset과 같음. 웹소켓으로 오면 앞에 보낸 메시지(카드 답, stream_end 등)를 다 처리한 뒤에
        # 차례대로 지우므로, 그 사이 늦게 들어온 단어까지 확실히 지워진다
        r.reset()  # 새 state(WAITING)는 아래에서 두 패널에 보냄

    elif kind == "handoff":
        result = r.session.handoff(role)
        await stop_stream(r, "handoff")
        await send_both(r, result)

    # 그 밖에 카메라를 꺼야 하는 단계가 되면 멈춤 (보내는 중, 버튼 카드 등)
    if r.stream is not None and r.session.camera_mode() == "off":
        await stop_stream(r, "off")
    await send_both(r, r.session.snapshot())


@app.on_event("startup")
async def warmup():
    """모델은 처음 부를 때 느리므로 서버를 시작할 때 미리 읽는다 (handlers.warmup이 있으면)"""
    fn = getattr(handlers, "warmup", None)
    if fn:
        try:
            await asyncio.to_thread(fn)
        except Exception as e:
            print(f"[warmup] 모델을 미리 읽지 못했어요: {type(e).__name__}: {e}")


app.mount("/card-images", StaticFiles(directory=CARDS_JSON.parent / "images"), name="card-images")
# 미리 받아 둔 수어 영상 (python -m src.tools.sign_videos --download). 받은 그대로 내보냄 (변경 금지)
if sign_media.enabled():
    sign_media.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/sign-videos", StaticFiles(directory=sign_media.VIDEO_DIR), name="sign-videos")


@app.get("/card-resources")
async def card_resources():
    """Expose dictionary pages only. Video permissions are reviewed separately."""
    assets = HERE.parents[1] / "assets"
    links = {}
    with (assets / "sign_sources.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            url = row["source_url"]
            if row["type"] in ("card", "term") and url.startswith(
                ("https://sldict.korean.go.kr/", "https://wis.seoul.go.kr/")
            ):
                links.setdefault(row["id"], {})[row["sign"]] = url
    return {"terms": json.loads((assets / "terms.json").read_text(encoding="utf8")), "links": links,
            "videos": sign_media.video_map(), "video_notice": sign_media.NOTICE if sign_media.enabled() else None}


@app.get("/")
async def index():
    return FileResponse(HERE / "static" / "demo.html")


@app.get("/ui")
@app.get("/index.html")
async def customer_ui():
    return FileResponse(HERE / "static" / "index.html")


@app.post("/reset")
async def reset(room: str = Query(None)):
    """그 상담방을 처음부터 다시 ([처음으로 돌아가기], 테스트). 다른 방은 건드리지 않는다"""
    try:
        r = get_room(room_id(room))
    except SessionError as e:
        return JSONResponse(e.to_message(), status_code=400)
    r.reset()
    await send_both(r, r.session.snapshot())
    return {"ok": True}


@app.get("/rooms")
async def room_count():
    """지금 열린 상담 수 (내용은 보여 주지 않음). 발표 중 몇 명이 쓰는지 볼 때"""
    purge_idle()
    return {"rooms": len(rooms), "active": sum(not r.empty() for r in rooms.values()), "max": MAX_ROOMS}


@app.websocket("/ws/{role}")
async def ws_endpoint(ws: WebSocket, role: str, room: str = Query(None)):
    if role not in ROLES:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        r = get_room(room_id(room))
        if len(r.clients[role]) >= MAX_TABS:
            raise SessionError("busy", "같은 상담 화면이 너무 많이 열려 있어요. 다른 탭을 닫아 주세요")
    except SessionError as e:
        await ws.send_json(e.to_message())  # 화면이 안내를 띄울 수 있게 알려 주고 닫음
        await ws.close(code=1008)
        return
    r.clients[role].add(ws)
    if role == "customer":
        r.stopped = False  # 새로 접속한 화면에는 늦게 올 프레임이 없다
    await ws.send_json(r.session.snapshot())
    if role == "staff":
        await ws.send_json({"type": "card_list", "cards": load_cards()})
    try:
        while True:
            text = await ws.receive_text()
            r.seen = time.monotonic()
            if len(text) > MAX_MSG_CHARS:
                await ws.send_json(SessionError("too_big", "메시지가 너무 커요").to_message())
                continue
            try:
                msg = json.loads(text)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await ws.send_json(SessionError("bad_json", "JSON 형식이 아니에요").to_message())
                continue
            try:
                await handle(r, role, msg)
                if msg.get("type") == "stream_start" and r.stream is not None:
                    r.stream["ws"] = ws  # 이 연결이 끊기면 하던 단어(임시 버퍼)를 버리려고 기억해 둔다
            except SessionError as e:
                log_event("session_error", role=role, type=msg.get("type"), code=e.code, retry=e.retry)
                await ws.send_json(e.to_message())
    except WebSocketDisconnect:
        pass
    except RuntimeError as e:
        # 다른 메시지를 보내다가 이 연결이 끊긴 걸 먼저 알게 된 경우 (탭을 닫음 등). 오류가 아니라 정상 종료
        if "not connected" not in str(e).lower():
            raise
    finally:
        r.clients[role].discard(ws)
        r.seen = time.monotonic()  # 마지막 탭이 닫힌 때부터 ROOM_IDLE_SEC를 셈 (새로고침하면 그대로 이어짐)
        # 스트림 도중 끊기면 하던 단어만 버린다. 인식된 단어 목록(session)은 그대로라 새로고침해도 남는다.
        # 새 연결이 이미 새 스트림을 시작했다면(다른 ws) 건드리지 않는다.
        if r.stream is not None and r.stream.get("ws") is ws:
            log_event("stream_dropped", frames=r.stream["seg"].n)
            r.stream = None
