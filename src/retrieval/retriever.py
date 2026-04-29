import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingestion.embedder import EMBED_MODEL, load_index

_model = None
_index = None
_chunks = None


def _load():
    global _model, _index, _chunks
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
        _index, _chunks = load_index()


def retrieve(query: str, top_k: int = 3) -> list[str]:
    _load()
    query_embedding = _model.encode([query], convert_to_numpy=True).astype(np.float32)
    _, indices = _index.search(query_embedding, top_k)
    return [_chunks[i] for i in indices[0] if i < len(_chunks)]
