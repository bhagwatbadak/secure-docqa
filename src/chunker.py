"""
chunker.py - STEP 2: cut long text into small overlapping pieces ("chunks").

Why? A question usually needs one paragraph, not a whole 50-page PDF.
Small chunks make retrieval precise. Overlap stops a sentence being cut in half
and losing its meaning.
"""


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """
    Split text into chunks of `size` words; each chunk repeats the last
    `overlap` words of the previous one.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words = text.split()                 # split on whitespace -> list of words
    step = size - overlap                # how far we move forward each time
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):   # reached the end, stop
            break
    return chunks


def chunk_documents(records: list[dict], size: int = 120, overlap: int = 30) -> list[dict]:
    """Chunk every page record and keep track of where each chunk came from."""
    chunks = []
    for rec in records:
        for i, piece in enumerate(chunk_text(rec["text"], size, overlap)):
            chunks.append({"source": rec["source"], "page": rec["page"],
                           "chunk_id": i, "text": piece})
    return chunks
