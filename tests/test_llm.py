import pytest

from app.llm import LLMError
from tests.conftest import FakeOllama, make_client


def test_chat_uses_main_model():
    fake = FakeOllama()
    answer, model = make_client(fake).chat([{"role": "user", "content": "hi"}])
    assert model == "main"
    assert "main" in answer


def test_falls_back_to_small_model_when_main_fails():
    fake = FakeOllama(fail_models={"main"})
    answer, model = make_client(fake).chat([{"role": "user", "content": "hi"}])
    assert model == "small"
    # main was tried 3 times (1 + 2 retries) before falling back
    assert fake.calls.count(("/api/chat", "main")) == 3


def test_no_retry_on_client_error():
    fake = FakeOllama(fail_models={"main"}, status_on_fail=404)
    make_client(fake).chat([{"role": "user", "content": "hi"}])
    assert fake.calls.count(("/api/chat", "main")) == 1


def test_raises_when_all_models_fail():
    fake = FakeOllama(fail_models={"main", "small"})
    with pytest.raises(LLMError):
        make_client(fake).chat([{"role": "user", "content": "hi"}])


def test_health_reports_models():
    health = make_client(FakeOllama()).health()
    assert health == {"ollama": "up", "models": {"main": True, "small": True, "embed": True}}


def test_health_when_ollama_is_down():
    import httpx
    from app.llm import OllamaClient

    def refuse(request):
        raise httpx.ConnectError("connection refused")

    client = OllamaClient("http://x", "main", "embed", transport=httpx.MockTransport(refuse))
    assert client.health()["ollama"] == "down"
