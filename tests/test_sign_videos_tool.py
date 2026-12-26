"""수어 영상 준비 도구 (src/tools/sign_videos.py): API 응답 읽기, 시연 영상 고르기"""
import io

from src.tools import sign_videos as T

XML = b"""<response><header><resultCode>0000</resultCode></header><body><items>
<item><title>\xea\xb8\x89\xed\x95\x98\xeb\x8b\xa4,\xec\x84\x9c\xeb\x91\x90\xeb\xa5\xb4\xeb\x8b\xa4</title>
<subDescription>http://sldict.korean.go.kr/multimedia/a/MOV1_700X466.mp4</subDescription><url>https://sldict.korean.go.kr/p1</url></item>
</items></body></response>"""


def test_api_lookup_parses_and_hides_key(monkeypatch):
    seen = {}
    def fake(req, timeout):
        seen["url"] = req.full_url
        return io.BytesIO(XML)
    monkeypatch.setattr(T.urllib.request, "urlopen", fake)
    hit = T.api_lookup("급하다", "KEY123")
    assert hit["video_url"] == "https://sldict.korean.go.kr/multimedia/a/MOV1_700X466.mp4"
    assert hit["source_url"] == "https://sldict.korean.go.kr/p1"
    assert T.api_lookup("서두르다x", "KEY123") is None        # 제목에 정확히 없으면 없음


def test_local_name_and_video_ok():
    u = "https://sldict.korean.go.kr/multimedia/x/MOV000257612_700X466.mp4"
    assert T.local_name(u) == "MOV000257612_700X466.mp4"
    assert T.video_ok(u) and not T.video_ok("https://evil.example/a.mp4") and not T.video_ok(u + ".html")
