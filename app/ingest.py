"""Reads documents and splits them into chunks.

Why chunks? A model cannot read a 100-page file at once, and search works
better on small pieces. Each chunk overlaps a little with the previous one,
so a sentence cut at the border is not lost.
"""
import re
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}

# Sentence endings in English and Arabic (؟ is the Arabic question mark).
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


def load_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). Page is None for non-PDF files."""
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    if ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        return [(None, "\n\n".join(p.text for p in doc.paragraphs))]
    raise ValueError(f"Unsupported file type: {ext}")


def _split_long(paragraph: str, size: int) -> list[str]:
    pieces = []
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > size:
            pieces.append(sentence[:size])
            sentence = sentence[size:]
        if sentence.strip():
            pieces.append(sentence.strip())
    return pieces


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of about `size` characters with `overlap`."""
    text = re.sub(r"[ \t]+", " ", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for p in paragraphs:
        pieces.extend([p] if len(p) <= size else _split_long(p, size))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if " " in tail:  # start the overlap at a whole word
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {piece}".strip()
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks
