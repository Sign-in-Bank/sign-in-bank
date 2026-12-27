"""수어 영상 주소 (src/server/sign_media.py, GET /card-resources의 videos)"""
import csv

from src.server import sign_media as M

URL = "https://sldict.korean.go.kr/multimedia/multimedia_files/convert/20191024/630549/MOV000257612_700X466.mp4"
FIELDS = ["type", "id", "sign", "status", "title", "video_url", "source_url", "source", "usage", "policy_url"]


def write(path, rows, fields=FIELDS):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def test_csv_remote_then_local(tmp_path):
    src, vids = tmp_path / "s.csv", tmp_path / "v"
    write(src, [{"type": "word", "id": "카드", "sign": "카드", "video_url": URL, "source_url": "https://sldict.korean.go.kr/p",
                 "source": "국립국어원 한국수어사전"},
                {"type": "word", "id": "없음", "sign": "없음", "status": "not_found"},
                {"type": "word", "id": "이상함", "sign": "이상함", "video_url": "https://evil.example/x.mp4"}])
    m = M.video_map(src, tmp_path / "none.csv", vids)
    assert list(m) == ["카드"]                              # 영상 없는 줄, 다른 사이트 주소는 빼기
    v = m["카드"]["카드"]
    assert v["url"] == URL and v["local"] is False and v["license"] == "CC BY-NC-ND 2.0 KR"
    vids.mkdir()
    (vids / "MOV000257612_700X466.mp4").write_bytes(b"x")
    v = M.video_map(src, tmp_path / "none.csv", vids)["카드"]["카드"]
    assert v["url"] == "/sign-videos/MOV000257612_700X466.mp4" and v["local"] is True


def test_api_found_fills_only_missing(tmp_path):
    src, found = tmp_path / "s.csv", tmp_path / "f.csv"
    write(src, [{"type": "word", "id": "카드", "sign": "카드", "video_url": URL}])
    other = URL.replace("MOV000257612", "MOV000999999")
    write(found, [{"type": "word", "id": "카드", "sign": "카드", "video_url": other},      # CSV가 이김
                  {"type": "word", "id": "급하다", "sign": "급하다", "video_url": other}],
          ["type", "id", "sign", "title", "video_url", "source_url", "source"])
    m = M.video_map(src, found, tmp_path / "v")
    assert m["카드"]["카드"]["url"] == URL and m["급하다"]["급하다"]["url"] == other


def test_switch_off(tmp_path, monkeypatch):
    src = tmp_path / "s.csv"
    write(src, [{"type": "word", "id": "카드", "sign": "카드", "video_url": URL}])
    monkeypatch.setenv("SIB_SIGN_VIDEOS", "0")
    assert M.video_map(src, tmp_path / "f.csv", tmp_path / "v") == {}
