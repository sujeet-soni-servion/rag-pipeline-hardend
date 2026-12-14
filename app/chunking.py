"""Two chunking strategies (pure Python)."""
import os

SEPARATORS = ["\n\n", "\n", ". ", " "]


def fixed_chunks(text: str, size=int(os.getenv("CHUNK_WORDS", 60)), overlap=int(os.getenv("CHUNK_OVERLAP", 10))):
    """Fixed-size: N words per chunk with overlap. Ignores sentence/paragraph boundaries."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def _split(text: str, max_chars: int, seps: list[str]) -> list[str]:
    if len(text) <= max_chars or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    out = []
    for part in text.split(sep):
        if part.strip():
            out.extend(_split(part, max_chars, rest) if len(part) > max_chars else [part])
    return out


def recursive_chunks(text: str, max_chars=int(os.getenv("RECURSIVE_MAX_CHARS", 250))):
    """Recursive: split on paragraph -> line -> sentence -> word, keeping natural boundaries.
    Each unit stays one chunk (no merging) so one fact/paragraph = one chunk."""
    return [p.strip() for p in _split(text, max_chars, SEPARATORS) if p.strip()]


STRATEGIES = {"fixed": fixed_chunks, "recursive": recursive_chunks}
