from app.ingest import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", size=100, overlap=20) == ["Hello world."]


def test_long_text_is_split_with_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c) <= 300 + 50 + 1 for c in chunks)


def test_overlap_repeats_end_of_previous_chunk():
    text = "\n\n".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_text(text, size=120, overlap=40)
    last_word = chunks[0].split()[-1]
    assert last_word in chunks[1]


def test_arabic_sentences_are_split():
    sentence = "هذه جملة عربية طويلة نوعا ما لاختبار التقسيم؟ "
    chunks = chunk_text(sentence * 30, size=200, overlap=30)
    assert len(chunks) > 1
    assert all("�" not in c for c in chunks)


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []
