"""수어 영상 준비 (시연 전에 한 번). 서버는 여기서 만든 파일만 읽는다.

1) CSV에 영상이 없는 단어를 API로 찾아 저장 → data/sign_api_found.csv
2) 시연에 쓰는 영상을 그대로(바꾸지 않고) 내려받음 → data/sign_videos/*.mp4
   서버가 GET /sign-videos/파일이름 으로 내보내서, 시연 때 인터넷이 없어도 영상이 나온다.
data/ 와 *.mp4 는 .gitignore에 있어서 GitHub에 올라가지 않는다.

실행 (sign-in-bank 폴더에서):
    python -m src.tools.sign_videos --find        # CSV에 없는 단어를 API로 찾기 (키 필요)
    python -m src.tools.sign_videos --download    # 시연 영상 내려받기 (공통·카드 분실·이체한도·적금)
    python -m src.tools.sign_videos --download --all   # 영상 전부 (용량 큼)
    --ids 카드,돈 처럼 일부만 할 수도 있다.

API 키: .env 의 SIB_CULTURE_API_KEY (없으면 SIGN_API_KEY). 키는 화면이나 로그에 찍지 않는다.
영상 저작권: 국립국어원 한국수어사전, CC BY-NC-ND 2.0 KR (출처 표시, 비영리, 변경 금지) → 파일을 바꾸지 않는다.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlparse
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "assets" / "sign_sources.csv"
FOUND = ROOT / "data" / "sign_api_found.csv"
VIDEO_DIR = ROOT / "data" / "sign_videos"
CARDS = ROOT / "src" / "server" / "cards" / "cards.json"
TERMS = ROOT / "assets" / "terms.json"
SEQUENCES = ROOT / "assets" / "scenarios" / "sequences_plan1204.csv"

ENDPOINT = "https://api.kcisa.kr/API_CNV_054/request"
VIDEO_HOSTS = ("sldict.korean.go.kr",)
DEMO_SCENARIOS = {"공통", "카드 분실", "이체한도 초과", "적금 해지"}   # cards.json의 scenario
DEMO_STEPS = {"S1", "S3", "S5"}                                         # sequences의 scenario
FOUND_FIELDS = ["type", "id", "sign", "title", "video_url", "source_url", "source"]
UA = {"User-Agent": "Mozilla/5.0 (Sign-in Bank student project)"}


# ---------- 공통 ----------

def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def api_key():
    for name in ("SIB_CULTURE_API_KEY", "SIGN_API_KEY"):
        if os.getenv(name):
            return os.environ[name]
    env = ROOT / ".env"
    if env.is_file():
        values = {}
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            values[k.strip()] = v.strip().strip("\"'")
        for name in ("SIB_CULTURE_API_KEY", "SIGN_API_KEY"):
            if values.get(name):
                return values[name]
    sys.exit(".env에 SIB_CULTURE_API_KEY=... 를 넣어 주세요 (키는 채팅이나 GitHub에 올리지 않기)")


def video_ok(url):
    u = urlparse(url or "")
    return u.scheme in ("http", "https") and u.netloc in VIDEO_HOSTS and u.path.endswith(".mp4")


def local_name(url):
    """영상 주소 → 저장 파일 이름 (주소의 마지막 부분 그대로, 예: MOV000257612_700X466.mp4)"""
    return Path(urlparse(url).path).name


# ---------- 1) API로 찾기 ----------

def api_lookup(word, key):
    """API에서 제목에 word가 정확히 들어간 영상 하나 (probe_sign_api.py와 같은 규칙)"""
    params = urlencode(dict(serviceKey=unquote(key), numOfRows=100, pageNo=1, keyword=word))
    req = urllib.request.Request(ENDPOINT + "?" + params, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        root = ElementTree.fromstring(r.read())
    code = root.findtext("header/resultCode")
    if code != "0000":
        raise RuntimeError(f"API 오류 코드 {code}")
    for item in root.findall(".//item"):
        title = item.findtext("title") or ""
        url = (item.findtext("subDescription") or "").replace("http://", "https://", 1)
        if word in [s.strip() for s in title.split(",")] and video_ok(url):
            return {"title": title, "video_url": url, "source_url": item.findtext("url") or ""}
    return None


def find_missing(ids, delay):
    rows = read_csv(SOURCES)
    found = {(r["id"], r["sign"]): r for r in read_csv(FOUND)}
    missing = [r for r in rows if not r.get("video_url") and (r["id"], r["sign"]) not in found
               and (not ids or r["id"] in ids) and r.get("status") not in ("picture",)]
    words = list(dict.fromkeys(r["sign"] for r in missing))
    print(f"CSV에 영상이 없는 줄 {len(missing)}개 · 찾을 단어 {len(words)}개")
    if not words:
        return
    key = api_key()
    hits = {}
    for i, w in enumerate(words, 1):
        try:
            hits[w] = api_lookup(w, key)
        except HTTPError as e:
            print(f"  ! {w}: HTTP {e.code}")
        except (URLError, OSError, ElementTree.ParseError, RuntimeError) as e:
            print(f"  ! {w}: {type(e).__name__}")   # 키가 들어간 주소는 찍지 않는다
        time.sleep(delay)
    new = []
    for r in missing:
        hit = hits.get(r["sign"])
        if hit:
            new.append({"type": r["type"], "id": r["id"], "sign": r["sign"], "title": hit["title"],
                        "video_url": hit["video_url"], "source_url": hit["source_url"],
                        "source": "국립국어원 한국수어사전 (API)"})
    FOUND.parent.mkdir(parents=True, exist_ok=True)
    first = not FOUND.exists()
    with FOUND.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FOUND_FIELDS)
        if first:
            w.writeheader()
        w.writerows(new)
    got = sorted({r["sign"] for r in new})
    still = sorted(set(words) - set(got))
    print(f"API로 찾음 {len(got)}개: {', '.join(got[:20])}{' …' if len(got) > 20 else ''}")
    print(f"그래도 없음 {len(still)}개: {', '.join(still[:20])}{' …' if len(still) > 20 else ''}")
    print(f"저장: {FOUND}")


# ---------- 2) 내려받기 ----------

def demo_pairs():
    """시연(공통·S1·S3·S5)에 나오는 (id, sign) 묶음: 카드 수어, 카드 용어의 수어, 시나리오 단어"""
    pairs = set()
    cards = json.loads(CARDS.read_text(encoding="utf-8")) if CARDS.exists() else []
    terms = json.loads(TERMS.read_text(encoding="utf-8")) if TERMS.exists() else {}
    names = set()
    for c in cards:
        if c.get("scenario") not in DEMO_SCENARIOS:
            continue
        for w in c.get("signs", []):
            for part in (c.get("sign_components") or {}).get(w, [w]):
                pairs.add((c["id"], part))
        names.update(c.get("terms", []))
        for links in [c.get("option_terms", {}), *c.get("terms_by_previous_answer", {}).values()]:
            for v in links.values():
                names.update(v)
    for name in names:
        for w in (terms.get(name) or {}).get("signs", []):
            pairs.add((name, w))
    for s in read_csv(SEQUENCES):
        if s.get("scenario") in DEMO_STEPS:
            for w in s.get("words", "").split():
                pairs.add((w, w))
    return pairs


def all_video_rows():
    """CSV + API로 찾은 것 중 영상 주소가 있는 줄"""
    rows = [r for r in read_csv(SOURCES) if video_ok(r.get("video_url"))]
    rows += [r for r in read_csv(FOUND) if video_ok(r.get("video_url"))]
    return rows


def download(ids, everything, delay):
    rows = all_video_rows()
    if ids:
        rows = [r for r in rows if r["id"] in ids or r["sign"] in ids]
    elif not everything:
        pairs = demo_pairs()
        words = {s for _, s in pairs}
        rows = [r for r in rows if (r["id"], r["sign"]) in pairs or (r["type"] == "word" and r["sign"] in words)]
    urls = list(dict.fromkeys(r["video_url"] for r in rows))
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    todo = [u for u in urls if not (VIDEO_DIR / local_name(u)).exists()]
    print(f"영상 {len(urls)}개 · 이미 있음 {len(urls) - len(todo)}개 · 이번에 받을 것 {len(todo)}개")
    total = 0
    for i, url in enumerate(todo, 1):
        dest = VIDEO_DIR / local_name(url)
        tmp = dest.with_suffix(".part")
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r, tmp.open("wb") as f:
                kind = r.headers.get_content_type()
                if "video" not in kind and "octet-stream" not in kind:
                    raise ValueError(f"영상이 아님 ({kind})")
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if tmp.stat().st_size == 0:
                raise ValueError("빈 파일")
            tmp.replace(dest)   # 받은 그대로 저장 (변경 금지)
            total += dest.stat().st_size
        except Exception as e:
            tmp.unlink(missing_ok=True)
            print(f"  ! {local_name(url)}: {type(e).__name__} {e}")
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} · {round(total / 2**20, 1)} MB")
        time.sleep(delay)
    have = sum(p.stat().st_size for p in VIDEO_DIR.glob("*.mp4"))
    print(f"저장 폴더: {VIDEO_DIR} (모두 {round(have / 2**20, 1)} MB)")


def main():
    p = argparse.ArgumentParser(description="수어 영상 준비 (API로 찾기, 내려받기)")
    p.add_argument("--find", action="store_true", help="CSV에 영상이 없는 단어를 API로 찾기")
    p.add_argument("--download", action="store_true", help="시연 영상 내려받기")
    p.add_argument("--all", action="store_true", help="--download와 같이: 시연 말고 전부")
    p.add_argument("--ids", default="", help="쉼표로 구분한 id·단어만")
    p.add_argument("--delay", type=float, default=0.5, help="요청 사이 쉬는 시간(초)")
    a = p.parse_args()
    ids = {s.strip() for s in a.ids.split(",") if s.strip()}
    if not (a.find or a.download):
        p.print_help()
        return
    if a.find:
        find_missing(ids, a.delay)
    if a.download:
        download(ids, a.all, a.delay)


if __name__ == "__main__":
    main()
