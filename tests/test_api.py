import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings


@pytest.fixture
def client(service, tmp_path, monkeypatch):
    (tmp_path / "uploads").mkdir()
    settings = Settings(data_dir=str(tmp_path), api_key="secret", max_upload_mb=1)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    main.app.dependency_overrides[main.get_service] = lambda: service
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


H = {"X-API-Key": "secret"}


def test_rejects_missing_api_key(client):
    assert client.post("/ask", json={"question": "hello"}).status_code == 401


def test_upload_ask_delete_flow(client):
    files = {"file": ("policy.md", b"Annual leave is 21 days.\n\nSick leave is 14 days.", "text/markdown")}
    r = client.post("/documents", files=files, headers=H)
    assert r.status_code == 200 and r.json()["chunks"] >= 1

    assert "policy.md" in client.get("/documents", headers=H).json()["documents"]

    r = client.post("/ask", json={"question": "How much sick leave?"}, headers=H)
    assert r.status_code == 200 and r.json()["sources"]

    client.delete("/documents/policy.md", headers=H)
    assert client.get("/documents", headers=H).json()["documents"] == {}


def test_rejects_unsupported_file_type(client):
    files = {"file": ("virus.exe", b"MZ...", "application/octet-stream")}
    assert client.post("/documents", files=files, headers=H).status_code == 400


def test_rejects_too_large_file(client):
    files = {"file": ("big.txt", b"a" * (2 * 1024 * 1024), "text/plain")}
    assert client.post("/documents", files=files, headers=H).status_code == 413


def test_path_traversal_name_is_cleaned():
    assert main.safe_filename("../../etc/passwd.txt") == "passwd.txt"
    assert main.safe_filename("سياسة الأمن.pdf") == "سياسة الأمن.pdf"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["ollama"] == "up"
