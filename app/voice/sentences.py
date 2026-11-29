"""Split a reply into speakable chunks, so speech can start before the whole reply is synthesised."""
import re

# a full stop after these doesn't end a sentence ("Dr. Ayesha", "9 a.m. to 7 p.m.")
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "vs", "etc", "e.g", "i.e", "a.m", "p.m", "no"}
MIN_CHUNK_CHARS = 20   # shorter pieces are joined to the next one, so speech doesn't sound choppy

_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    sentences, start = [], 0
    for match in _BOUNDARY.finditer(text):
        before = text[start:match.start()].split()
        last_word = before[-1].lower().rstrip(".") if before else ""
        following = text[match.end():match.end() + 1]
        if last_word in ABBREVIATIONS or following.islower():
            continue  # "Dr. Ayesha", "a.m. to"
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    if text[start:].strip():
        sentences.append(text[start:].strip())

    chunks: list[str] = []
    pending = ""
    for sentence in sentences:
        pending = f"{pending} {sentence}".strip()
        if len(pending) >= MIN_CHUNK_CHARS:
            chunks.append(pending)
            pending = ""
    if pending:
        if chunks:
            chunks[-1] = f"{chunks[-1]} {pending}"
        else:
            chunks.append(pending)
    return chunks
