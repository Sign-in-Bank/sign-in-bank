"""시연 서버 속도 재기 (체크리스트 A~F).

서버를 먼저 켜 두고 (sign-in-bank 폴더에서, 다른 터미널):
    uvicorn src.server.app:app
그다음:
    python -m src.tools.server_bench

가짜 웹캠 좌표(손을 올렸다 내리기)를 실시간 속도로 보내서 잽니다. 진짜 사람 좌표는 쓰지 않습니다.
서버의 상담 상태는 /reset 으로 여러 번 처음부터 다시 합니다 (시연 중에는 돌리지 마세요).

    --only A,B,C      일부만 (A 서버 시작, B 단어, C 문장, D 카드, E 복구, F 장시간)
    --words 10        B에서 잴 단어 수
    --sentences 12    C에서 LLM에 보낼 단어 묶음 수
    --soak-min 10     F 연속 사용 시간(분). 0이면 건너뜀
    --log PATH        서버 로그 (기본: logs/ 에서 가장 최근 파일)

결과는 화면 표 + data/bench/bench_날짜_시각.json (data/는 GitHub에 안 올라감)
LLM(C)은 Ollama가 켜져 있어야 진짜 시간이 나옵니다. A의 "LLM 첫 호출"은 서버를 막 켠 직후에 돌려야 의미가 있습니다.
"""
import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    import websockets
except ImportError:
    sys.exit("websockets가 없어요: python -m pip install websockets")

try:
    import psutil
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parents[2]
FPS = 20
W, H = 1280, 720

# 합격선 (체크리스트)
PASS = {
    "llm_first_s": 10.0,     # A: LLM 첫 호출
    "model_avg_s": 0.5,      # B: 모델 추론 평균
    "felt_s": 2.0,           # B: 손 내림 → 단어 표시
    "summary_s": 5.0,        # C: send → summary
}

FALLBACK_SENTENCES = [
    ["카드", "잃어버리다"], ["카드", "정지", "원하다"], ["새롭다", "카드", "만들다", "원하다"],
    ["돈", "보내다", "막히다"], ["오늘", "여기", "돈", "보내다", "원하다"], ["적금", "해지", "원하다"],
    ["돈", "급하다", "필요"], ["어제", "카드", "잃어버리다"], ["통장", "만들다", "원하다"],
    ["돈", "잘못", "보내다"], ["일본", "돈", "바꾸다"], ["월급", "통장", "필요"],
]


# ---------- 가짜 좌표 (demo.html의 가짜 웹캠과 같은 모양) ----------

def frame(raised=False, empty=False):
    """MediaPipe 75점 = 몸 33 + 왼손 21 + 오른손 21. raised면 손이 어깨 위로"""
    if empty:
        return [[None, None, None]] * 75
    f = [[0.5, 0.95, 0.0] for _ in range(75)]
    f[11], f[12] = [0.6, 0.4, 0.0], [0.4, 0.4, 0.0]      # 어깨
    f[13], f[14] = [0.62, 0.6, 0.0], [0.38, 0.6, 0.0]    # 팔꿈치
    y = 0.3 if raised else 0.9
    f[15], f[16] = [0.6, y, 0.0], [0.4, y, 0.0]          # 손목
    for i in range(33, 75):
        f[i] = [0.6 if i < 54 else 0.4, y + (i % 5) * 0.005, 0.0]
    return f


# ---------- 연결 ----------

class Panel:
    """WebSocket 하나. 받은 메시지를 받은 시각과 함께 쌓아 둔다"""

    def __init__(self, ws, role):
        self.ws, self.role = ws, role
        self.inbox = asyncio.Queue()
        self.task = asyncio.create_task(self._read())

    @classmethod
    async def open(cls, base, role):
        ws = await websockets.connect(f"{base}/ws/{role}", max_size=None)
        return cls(ws, role)

    async def _read(self):
        try:
            async for text in self.ws:
                await self.inbox.put((time.perf_counter(), json.loads(text)))
        except Exception:
            pass

    async def send(self, msg):
        await self.ws.send(json.dumps(msg))
        return time.perf_counter()

    async def wait(self, kind, timeout=40, pred=None):
        """kind 메시지가 올 때까지 기다린다 → (받은 시각, 메시지). 오류 메시지는 따로 알린다"""
        end = time.perf_counter() + timeout
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                raise TimeoutError(f"{self.role}: {kind}를 {timeout}초 동안 못 받음")
            t, m = await asyncio.wait_for(self.inbox.get(), left)
            if m.get("type") == kind and (pred is None or pred(m)):
                return t, m
            if m.get("type") == "error" and kind != "error":
                raise RuntimeError(f"{self.role} 서버 오류: {m.get('code')} {m.get('message')}")

    def drain(self):
        while not self.inbox.empty():
            self.inbox.get_nowait()

    async def close(self):
        await self.ws.close()
        self.task.cancel()


def reset(http):
    req = urllib.request.Request(f"{http}/reset", method="POST")
    urllib.request.urlopen(req, timeout=10).read()


async def fresh(http, ws_base):
    """처음부터 + 고객·직원 연결. 첫 state(직원은 card_list까지)를 받고 돌려준다"""
    reset(http)
    c = await Panel.open(ws_base, "customer")
    s = await Panel.open(ws_base, "staff")
    await c.wait("state")
    _, card_list = await s.wait("card_list")
    await asyncio.sleep(0.1)
    c.drain(); s.drain()
    return c, s, card_list.get("cards", [])


# ---------- 서버 프로세스 (CPU, 메모리) ----------

def find_server(port):
    if psutil is None:
        return None
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN and conn.pid:
                return psutil.Process(conn.pid)
    except Exception:
        pass
    return None


def rss_mb(proc):
    try:
        return round(proc.memory_info().rss / 2**20, 1) if proc else None
    except Exception:
        return None


# ---------- 통계 ----------

def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    return {"n": len(xs), "avg": round(statistics.mean(xs), 3), "median": round(statistics.median(xs), 3),
            "p90": round(xs[min(len(xs) - 1, int(len(xs) * 0.9))], 3), "max": round(xs[-1], 3)}


def fmt(st, unit="초"):
    if not st:
        return "-"
    return f"평균 {st['avg']}{unit} · 중간 {st['median']} · 90% {st['p90']} · 최대 {st['max']} (n={st['n']})"


def mark(value, limit):
    if value is None:
        return "  "
    return "✅" if value <= limit else "❌"


# ---------- B. 단어 하나 ----------

async def one_word(c, rest=10, up=16, down=30):
    """손 올렸다 내리기 한 번을 실시간으로 보내고 시간을 잰다"""
    t_down = t_motion_off = None
    for i in range(rest + up + down):
        raised = rest <= i < rest + up
        t = await c.send({"type": "stream_frames", "frames": [frame(raised)]})
        if i == rest + up:
            t_down = t
        await asyncio.sleep(1 / FPS)
    t_result, result = await c.wait("word_result", timeout=20)
    # motion 꺼짐 시각은 word_result 전에 왔어야 함 → 받은 기록에서 찾기 어려우므로 word_result 기준으로만
    return {"felt_s": round(t_result - t_down, 3),
            "model_s": round((result.get("latency_ms") or 0) / 1000, 3),
            "status": result.get("status"), "word": result.get("word") or (result.get("candidates") or [{}])[0].get("word")}


async def bench_words(http, ws_base, n, proc):
    c, s, _ = await fresh(http, ws_base)
    await c.send({"type": "stream_start", "fps": FPS, "width": W, "height": H})
    rows = []
    if proc:
        proc.cpu_percent(None)
    t0 = time.perf_counter()
    for _ in range(n):
        rows.append(await one_word(c))
    sent_fps = round(n * 56 / (time.perf_counter() - t0), 1)
    cpu = proc.cpu_percent(None) if proc else None
    await c.send({"type": "stream_end"})
    await c.close(); await s.close()
    return {"rows": rows, "felt": stats([r["felt_s"] for r in rows]),
            "model": stats([r["model_s"] for r in rows]), "cpu_percent": cpu, "sent_fps": sent_fps,
            "first_model_s": rows[0]["model_s"] if rows else None}


# ---------- C. 문장 ----------

def sentences(k, scenarios=None):
    """sequences_plan1204.csv 앞에서부터 k개. scenarios(예: {"S3", "S5"})를 주면 그 시나리오 줄만 전부"""
    path = ROOT / "assets" / "scenarios" / "sequences_plan1204.csv"
    out = []
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            out = [row["words"].split() for row in csv.DictReader(f)
                   if row.get("words") and (not scenarios or row.get("scenario") in scenarios)]
    if scenarios:
        return out
    out = out or FALLBACK_SENTENCES
    return (out * (k // len(out) + 1))[:k]


async def one_sentence(http, ws_base, words):
    c, s, cards = await fresh(http, ws_base)
    for w in words:  # 테스트 버튼과 같은 가짜 인식(확정)으로 단어를 넣음 → LLM 시간만 잼
        await c.send({"type": "word_segment", "frames": [], "fps": 30, "width": W, "height": H,
                      "test": "confirmed", "test_word": w})
        await c.wait("word_result")
    await c.send({"type": "done"})
    await c.wait("review")
    t0 = await c.send({"type": "send"})
    t_sum, summary = await s.wait("summary", timeout=60)
    t_sent, _ = await c.wait("sent", timeout=10)
    return c, s, cards, {"words": words, "summary_s": round(t_sum - t0, 3), "sent_s": round(t_sent - t0, 3),
                         "guard": summary.get("guard"), "source": summary.get("source"),
                         "gen_ms": summary.get("gen_ms")}


async def bench_sentences(http, ws_base, k, scenarios=None):
    rows = []
    for words in sentences(k, scenarios):
        c, s, _, row = await one_sentence(http, ws_base, words)
        rows.append(row)
        await c.close(); await s.close()
    first, rest = rows[:1], rows[1:]
    guards = {}
    for r in rows:
        guards[r["guard"]] = guards.get(r["guard"], 0) + 1
    return {"rows": rows, "first": first[0] if first else None,
            "rest": stats([r["summary_s"] for r in rest]), "guards": guards}


# ---------- D. 카드 ----------

async def bench_cards(http, ws_base, times=5):
    c, s, cards, _ = await one_sentence(http, ws_base, ["카드", "잃어버리다"])
    usable = [x for x in cards if x.get("options")] or cards
    card_s, answer_s = [], []
    for i in range(min(times, len(usable))):
        card = usable[i]
        t0 = await s.send({"type": "card", "card_id": card["id"]})
        t1, shown = await c.wait("card")
        card_s.append(t1 - t0)
        value = (shown["card"].get("options") or [{}])[0].get("value")
        t2 = await c.send({"type": "card_answer", "card_id": card["id"], "answer": value})
        t3, _ = await s.wait("card_answer")
        answer_s.append(t3 - t2)
    t4 = await c.send({"type": "handoff"})
    t5, _ = await s.wait("handoff")
    await c.close(); await s.close()
    return {"card": stats(card_s), "card_answer": stats(answer_s), "handoff_s": round(t5 - t4, 3)}


# ---------- E. 복구 ----------

async def bench_recovery(http, ws_base):
    out = {}
    # 1) 새로고침: 단어 2개 넣고 고객 연결을 끊었다가 다시 → 첫 state까지, 단어 유지?
    c, s, _ = await fresh(http, ws_base)
    for w in ("카드", "잃어버리다"):
        await c.send({"type": "word_segment", "frames": [], "fps": 30, "width": W, "height": H,
                      "test": "confirmed", "test_word": w})
        await c.wait("word_result")
    await c.close()
    t0 = time.perf_counter()
    c2 = await Panel.open(ws_base, "customer")
    t1, st = await c2.wait("state")
    out["reconnect_s"] = round(t1 - t0, 3)
    out["words_kept"] = [w["word"] for w in st["words"]] == ["카드", "잃어버리다"]
    await c2.close(); await s.close()

    # 2) 스트림 중 끊김 → 서버가 정리했는지 (다시 연결해서 stream_start 없이 프레임 → bad_state)
    c, s, _ = await fresh(http, ws_base)
    await c.send({"type": "stream_start", "fps": FPS, "width": W, "height": H})
    for _ in range(5):
        await c.send({"type": "stream_frames", "frames": [frame(True)]})
    await c.close()
    t0 = time.perf_counter()
    c2 = await Panel.open(ws_base, "customer")
    await c2.wait("state")
    await asyncio.sleep(0.2)  # 서버가 옛 연결 닫힘을 처리할 시간
    await c2.send({"type": "stream_frames", "frames": [frame(False)]})
    try:
        t1, err = await c2.wait("error", timeout=5)
        out["dropped_cleanup_s"] = round(t1 - t0, 3)
        out["dropped_ok"] = err.get("code") == "bad_state"
    except (TimeoutError, asyncio.TimeoutError):
        out["dropped_cleanup_s"], out["dropped_ok"] = None, False  # 옛 스트림이 남아 있음
    await c2.close(); await s.close()

    # 3) no_body: 몸이 안 잡히는 프레임을 실시간으로 → 몇 초 뒤에 오나 (기대 약 2초)
    c, s, _ = await fresh(http, ws_base)
    await c.send({"type": "stream_start", "fps": FPS, "width": W, "height": H})
    t0 = None
    got = None
    for i in range(int(FPS * 4)):
        t = await c.send({"type": "stream_frames", "frames": [frame(empty=True)]})
        t0 = t0 or t
        await asyncio.sleep(1 / FPS)
        while not c.inbox.empty():
            tm, m = c.inbox.get_nowait()
            if m.get("type") == "no_body" and m.get("lost"):
                got = tm
        if got:
            break
    out["no_body_s"] = round(got - t0, 3) if got else None
    await c.send({"type": "stream_end"})
    await c.close(); await s.close()
    return out


# ---------- F. 장시간 ----------

async def bench_soak(http, ws_base, minutes, proc):
    rows = []
    end = time.perf_counter() + minutes * 60
    words = sentences(1000)
    i = 0
    while time.perf_counter() < end:
        c, s, _ = await fresh(http, ws_base)
        await c.send({"type": "stream_start", "fps": FPS, "width": W, "height": H})
        felt = [(await one_word(c))["felt_s"] for _ in range(3)]
        await c.send({"type": "stream_end"})
        await c.close(); await s.close()
        c, s, _, sent = await one_sentence(http, ws_base, words[i % len(words)])
        await c.close(); await s.close()
        rows.append({"t_min": round(minutes - (end - time.perf_counter()) / 60, 2),
                     "felt_avg": round(statistics.mean(felt), 3), "summary_s": sent["summary_s"],
                     "rss_mb": rss_mb(proc)})
        print(f"  F {rows[-1]}")
        i += 1
    third = max(1, len(rows) // 3)
    early, late = rows[:third], rows[-third:]
    return {"rows": rows,
            "felt_early": stats([r["felt_avg"] for r in early]), "felt_late": stats([r["felt_avg"] for r in late]),
            "summary_early": stats([r["summary_s"] for r in early]),
            "summary_late": stats([r["summary_s"] for r in late]),
            "rss_start": rows[0]["rss_mb"] if rows else None, "rss_end": rows[-1]["rss_mb"] if rows else None}


# ---------- 서버 로그 ----------

def read_log(path):
    if path is None:
        files = sorted((ROOT / "logs").glob("server_*.jsonl"))
        if not files:
            return None
        path = files[-1]
    path = Path(path)
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    words = [e for e in events if e.get("event") == "word_result" and e.get("segment_frames")]
    sums = [e for e in events if e.get("event") == "summary"]
    model = [e["model_ms"] / 1000 for e in words if e.get("model_ms") is not None]
    wall = [e["wall_ms"] / 1000 for e in words if e.get("wall_ms") is not None]
    over = [(e["wall_ms"] - e["model_ms"]) / 1000 for e in words
            if e.get("wall_ms") is not None and e.get("model_ms") is not None]
    gen = [e["gen_ms"] / 1000 for e in sums if e.get("gen_ms") is not None]
    return {"file": str(path), "word_model": stats(model), "word_wall": stats(wall), "word_overhead": stats(over),
            "summary_gen": stats(gen), "summary_first_gen_s": gen[0] if gen else None,
            "errors": sum(1 for e in events if e.get("event") in ("recognize_error", "summary_error"))}


# ---------- 실행 ----------

async def main(args):
    http = args.url.rstrip("/")
    ws_base = http.replace("http://", "ws://").replace("https://", "wss://")
    port = int(http.rsplit(":", 1)[-1]) if http.rsplit(":", 1)[-1].isdigit() else 80
    only = set(args.only.upper().split(",")) if args.only else set("ABCDEF")
    proc = find_server(port)
    try:
        reset(http)
    except Exception as e:
        sys.exit(f"서버에 연결하지 못했어요 ({http}). 먼저 uvicorn src.server.app:app 으로 켜 주세요: {e}")
    print(f"서버 {http} · 서버 프로세스 {'찾음 (pid ' + str(proc.pid) + ')' if proc else '못 찾음 (CPU·메모리는 건너뜀)'}")

    out = {"time": datetime.now().isoformat(timespec="seconds"), "url": http, "rss_start_mb": rss_mb(proc)}
    if "C" in only or "A" in only:
        print(f"\n[C] 문장 {args.sentences}개를 LLM에 보내는 중… (첫 호출 = A의 LLM 콜드 스타트)")
        scen = {x.strip().upper() for x in args.scenarios.split(",") if x.strip()} or None
        out["C"] = await bench_sentences(http, ws_base, args.sentences, scen)
    if "B" in only:
        print(f"\n[B] 가짜 웹캠으로 단어 {args.words}개 (실시간 20fps)…")
        out["B"] = await bench_words(http, ws_base, args.words, proc)
    if "D" in only:
        print("\n[D] 카드 보내기·답하기·직원 연결…")
        out["D"] = await bench_cards(http, ws_base)
    if "E" in only:
        print("\n[E] 새로고침·끊김·no_body…")
        out["E"] = await bench_recovery(http, ws_base)
    if "F" in only and args.soak_min > 0:
        print(f"\n[F] {args.soak_min}분 연속 사용…")
        out["F"] = await bench_soak(http, ws_base, args.soak_min, proc)
    out["rss_end_mb"] = rss_mb(proc)
    out["log"] = read_log(args.log)
    reset(http)
    report(out)
    folder = ROOT / "data" / "bench"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"bench_{datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n자세한 결과: {path}")


def report(out):
    print("\n" + "=" * 70)
    C, B, D, E, F, L = (out.get(k) for k in ("C", "B", "D", "E", "F", "log"))
    if C:
        first = C["first"]
        print("A. 서버 시작")
        print(f"  {mark(first['summary_s'], PASS['llm_first_s'])} LLM 첫 호출 send→summary: {first['summary_s']}초 "
              f"(합격 {PASS['llm_first_s']}초 이내, 서버를 막 켠 직후일 때만 의미 있음)")
        if L and L.get("summary_first_gen_s") is not None:
            print(f"     로그의 오늘 첫 LLM 생성 시간: {L['summary_first_gen_s']}초")
    if B:
        felt, model = B["felt"], B["model"]
        print("B. 단어 하나")
        print(f"  {mark(felt and felt['avg'], PASS['felt_s'])} 손 내림 → 단어 도착 (체감, 화면 그리기 제외): {fmt(felt)} (합격 {PASS['felt_s']}초)")
        print(f"  {mark(model and model['avg'], PASS['model_avg_s'])} 모델 추론: {fmt(model)} (합격 평균 {PASS['model_avg_s']}초)")
        if felt and model:
            print(f"     → 그중 '손 내린 뒤 끝났다고 판단할 때까지 기다림'이 대부분 (segment.py end_sec, 지금 0.7초 임시값)")
        print(f"     첫 단어 모델 시간 {B.get('first_model_s')}초 (나머지보다 크면 첫 추론이 느린 것)")
        print(f"     실제로 보낸 프레임 속도 {B.get('sent_fps')}fps (20보다 낮으면 손 내림 판단·no_body가 그만큼 늦게 잡힘)")
        if B.get("cpu_percent") is not None:
            print(f"     서버 CPU 사용률(단어 재는 동안): {B['cpu_percent']}%")
    if L:
        print(f"  로그 {Path(L['file']).name} (웹캠 단어만): 모델 {fmt(L['word_model'])}")
        print(f"     서버 자체 처리(wall−model): {fmt(L['word_overhead'])}")
    if C:
        rest = C["rest"]
        print("C. 문장 만들기")
        print(f"  {mark(rest and rest['avg'], PASS['summary_s'])} 두 번째 이후 send→summary: {fmt(rest)} (합격 {PASS['summary_s']}초)")
        total = sum(C["guards"].values())
        print(f"     결과: {C['guards']} → 통과율 {round(100 * C['guards'].get('pass', 0) / total)}% ({total}개)")
        src = {r['source'] for r in C['rows']}
        if src <= {"template"}:
            print("     ⚠ source가 template뿐 → 진짜 LLM이 아니라 가짜 문장이에요 (Ollama·모델 확인)")
        for r in C["rows"]:  # 한 줄씩: 어떤 순서가 막혔는지 (막힌 문장과 이유는 직원 화면에 안 가서 여기도 없음)
            print(f"     {r['guard']:>7}  {' '.join(r['words'])}")
        if C["guards"].get("fail", 0) == total:
            print("     ⚠ 전부 fail → LLM이 문장을 못 만들고 있어요 (Ollama가 꺼져 있거나 모델이 없음). 시간도 의미 없음")
    if D:
        print("D. 대화 단계")
        print(f"  카드 → 고객 표시: {fmt(D['card'])}")
        print(f"  카드 답 → 직원 표시: {fmt(D['card_answer'])}")
        print(f"  직원 연결 → 직원 표시: {D['handoff_s']}초")
    if E:
        print("E. 복구·안정성")
        print(f"  {'✅' if E['words_kept'] else '❌'} 새로고침 후 첫 state: {E['reconnect_s']}초, 단어 유지 {E['words_kept']}")
        print(f"  {'✅' if E['dropped_ok'] else '❌'} 스트림 중 끊김 → 정리 확인: {E['dropped_cleanup_s']}초")
        nb = E["no_body_s"]
        print(f"  {'✅' if nb and 1.7 <= nb <= 2.6 else '❌'} no_body 알림: {nb}초 뒤 (기대 약 2초)")
    if F:
        print("F. 장시간")
        print(f"  단어 체감 처음 {fmt(F['felt_early'])}")
        print(f"            끝   {fmt(F['felt_late'])}")
        print(f"  문장      처음 {fmt(F['summary_early'])}")
        print(f"            끝   {fmt(F['summary_late'])}")
        print(f"  서버 메모리 {F['rss_start']} → {F['rss_end']} MB")
    print("  동시 접속 2명: 지금 서버는 창구 1개(상담 1건)만 다뤄요. 두 번째 고객은 같은 상담을 같이 보게 됨 → 따로 재지 않음")
    print("=" * 70)


def parse():
    p = argparse.ArgumentParser(description="시연 서버 속도 재기 (A~F)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--only", default="", help="예: B,C")
    p.add_argument("--words", type=int, default=10)
    p.add_argument("--sentences", type=int, default=12)
    p.add_argument("--scenarios", default="", help="C에서 이 시나리오 순서만 전부 (예: S3,S5)")
    p.add_argument("--soak-min", type=float, default=0)
    p.add_argument("--log", default=None)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse()))
