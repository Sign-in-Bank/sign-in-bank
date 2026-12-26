"""수어 영상 주소 (GET /card-resources 의 videos). 국립국어원 한국수어사전, CC BY-NC-ND 2.0 KR.

영상 주소는 assets/sign_sources.csv + data/sign_api_found.csv(API로 미리 찾은 것)에서 읽는다.
시연 전에 python -m src.tools.sign_videos --download 로 받아 둔 파일(data/sign_videos/)이 있으면
서버 주소(/sign-videos/…)를 주고, 없으면 원래 주소를 준다. 서버는 API를 직접 부르지 않는다 (빠르고, 인터넷이 없어도 됨).

SIB_SIGN_VIDEOS=0 이면 영상을 하나도 내보내지 않는다 (저작권 등 문제가 생겼을 때 바로 끄기).
"""
import csv
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "assets" / "sign_sources.csv"
FOUND = ROOT / "data" / "sign_api_found.csv"
VIDEO_DIR = ROOT / "data" / "sign_videos"
VIDEO_HOSTS = ("sldict.korean.go.kr",)
LICENSE = "CC BY-NC-ND 2.0 KR"
NOTICE = "수어 영상 출처: 국립국어원 한국수어사전 (CC BY-NC-ND 2.0 KR, 비영리·변경 금지)"


def enabled():
    return os.environ.get("SIB_SIGN_VIDEOS", "1") != "0"


def _rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _video_ok(url):
    u = urlparse(url or "")
    return u.scheme in ("http", "https") and u.netloc in VIDEO_HOSTS and u.path.endswith(".mp4")


def video_map(sources=SOURCES, found=FOUND, video_dir=VIDEO_DIR):
    """{id: {수어 단어: {"url", "local", "source", "page", "license"}}}. 카드·용어·단어 모두 같은 모양
    (단어 칸은 id와 수어 단어가 같음: videos["카드"]["카드"])"""
    if not enabled():
        return {}
    out = {}
    for r in _rows(sources) + _rows(found):  # API로 찾은 것은 CSV에 없는 칸만 채움
        url = (r.get("video_url") or "").replace("http://", "https://", 1)
        if not _video_ok(url) or not r.get("id") or not r.get("sign"):
            continue
        slot = out.setdefault(r["id"], {})
        if r["sign"] in slot:
            continue
        name = Path(urlparse(url).path).name
        local = (Path(video_dir) / name).is_file()
        slot[r["sign"]] = {"url": f"/sign-videos/{name}" if local else url, "local": local,
                           "source": r.get("source") or "국립국어원 한국수어사전",
                           "page": r.get("source_url") or None, "license": LICENSE}
    return out
