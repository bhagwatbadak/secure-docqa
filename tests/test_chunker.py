import pytest
from src.chunker import chunk_text


def test_chunks_overlap_and_cover_text():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, size=40, overlap=10)
    assert len(chunks) >= 3
    # last 10 words of chunk 0 are the first 10 words of chunk 1
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert "w99" in chunks[-1]


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=5, overlap=5)
