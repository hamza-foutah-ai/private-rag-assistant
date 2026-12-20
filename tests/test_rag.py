from pathlib import Path

from app.rag import NOT_FOUND, detect_language

SAMPLES = Path(__file__).parent.parent / "sample_docs"


def test_ingest_and_answer_with_sources(service):
    assert service.ingest_file(SAMPLES / "hr_policy_en.md", "hr_policy_en.md") > 0
    result = service.ask("How many days of sick leave do I get?")
    assert result["model"] == "main"
    assert result["sources"][0]["source"] == "hr_policy_en.md"
    assert "sick" in result["sources"][0]["preview"].lower()


def test_arabic_question_finds_arabic_document(service):
    service.ingest_file(SAMPLES / "hr_policy_en.md", "hr_policy_en.md")
    service.ingest_file(SAMPLES / "it_security_ar.md", "it_security_ar.md")
    result = service.ask("كم حرف لازم تكون كلمة المرور؟")
    assert result["sources"][0]["source"] == "it_security_ar.md"


def test_no_relevant_context_means_no_model_call(service, fake):
    service.ingest_file(SAMPLES / "hr_policy_en.md", "hr_policy_en.md")
    fake.calls.clear()
    result = service.ask("What is the capital of Brazil?")
    assert result["answer"] == NOT_FOUND["en"]
    assert result["model"] is None
    assert ("/api/chat", "main") not in fake.calls


def test_not_found_message_matches_question_language(service):
    result = service.ask("ما هي عاصمة البرازيل؟")
    assert result["answer"] == NOT_FOUND["ar"]


def test_reupload_replaces_old_chunks(service):
    n = service.ingest_file(SAMPLES / "hr_policy_en.md", "policy.md")
    service.ingest_file(SAMPLES / "hr_policy_en.md", "policy.md")
    assert service.store.sources() == {"policy.md": n}


def test_detect_language():
    assert detect_language("كم يوم إجازة؟") == "ar"
    assert detect_language("How many days?") == "en"
