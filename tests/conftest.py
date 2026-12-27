import pytest


@pytest.fixture(autouse=True)
def isolated_loader_cache(tmp_path, monkeypatch):
    """시험이 진짜 data/cache를 건드리지 않게 한다."""
    monkeypatch.setenv("SIGNBANK_CACHE_DIR", str(tmp_path / "loader_cache"))
