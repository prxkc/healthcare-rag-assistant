import uuid


def generate_doc_id() -> str:
    return str(uuid.uuid4())


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    words = text.split()

    if not words:
        return []

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        # Step forward by chunk_size - overlap so consecutive chunks share context.
        start += chunk_size - overlap

    return chunks


def sanitise_filename(filename: str) -> str:
    safe = filename.replace("/", "_").replace("\\", "_").replace("\x00", "")
    return safe or "unnamed"
