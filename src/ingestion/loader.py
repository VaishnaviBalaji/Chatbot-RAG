from pathlib import Path


def load_and_chunk(file_path: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    text = Path(file_path).read_text(encoding="utf-8")
    words = text.split()

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
