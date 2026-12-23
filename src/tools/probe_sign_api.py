"""Probe the official integrated KSL API without printing the service key."""
import argparse
import os
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

from src.tools.check_cards import ROOT, check_video, valid_url

ENDPOINT = "https://api.kcisa.kr/API_CNV_054/request"


def service_key():
    if os.getenv("SIGN_API_KEY"):
        return os.environ["SIGN_API_KEY"]
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "SIGN_API_KEY":
                return value.strip().strip(chr(34) + chr(39))
    raise SystemExit("SIGN_API_KEY 설정 필요")


def lookup(word):
    params = urlencode(dict(serviceKey=unquote(service_key()), numOfRows=100, pageNo=1, keyword=word))
    with urlopen(ENDPOINT + "?" + params, timeout=20) as response:
        root = ElementTree.fromstring(response.read())
    if root.findtext("header/resultCode") != "0000":
        raise SystemExit("API 오류 코드 " + str(root.findtext("header/resultCode")))
    for row in root.findall(".//item"):
        title = row.findtext("title") or ""
        url = (row.findtext("subDescription") or "").replace("http://", "https://", 1)
        if word in [s.strip() for s in title.split(",")] and valid_url(url) and url.endswith(".mp4"):
            yield title, url, row.findtext("url")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word")
    args = parser.parse_args()
    try:
        results = list(lookup(args.word))
        if not results:
            raise SystemExit("첫 100건에 정확히 일치하는 영상 없음")
        for title, url, source in results:
            print(title, url, source, "MP4" if check_video(url) else "확인 실패")
    except HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}") from None
    except (URLError, OSError, ElementTree.ParseError):
        raise SystemExit("연결 또는 응답 형식 오류") from None


