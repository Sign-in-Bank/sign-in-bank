"""파일로 연 화면(file://, Origin: null)이나 다른 노트북 화면도 서버 응답을 읽을 수 있는지 (CORS)

실행 (sign-in-bank 폴더에서): python -m pytest tests/test_cors.py -q
"""
from fastapi.testclient import TestClient

from src.server import app as A


def test_file_page_can_read_card_resources():
    client = TestClient(A.app)
    r = client.get("/card-resources", headers={"Origin": "null"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "*"


def test_reset_preflight_allowed():
    client = TestClient(A.app)
    r = client.options("/reset", headers={"Origin": "http://10.1.168.235:5500",
                                          "Access-Control-Request-Method": "POST",
                                          "Access-Control-Request-Headers": "content-type"})
    assert r.status_code == 200
    assert "POST" in r.headers["access-control-allow-methods"]
