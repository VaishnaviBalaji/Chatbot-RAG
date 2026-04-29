import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
INDEX_PATH = "data/faiss.index"
CHUNKS_PATH = "data/chunks.pkl"


def build_index(chunks: list[str]) -> None:
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, INDEX_PATH)
    Path(CHUNKS_PATH).write_bytes(pickle.dumps(chunks))

    print(f"Indexed {len(chunks)} chunks → {INDEX_PATH}")


def load_index() -> tuple[faiss.Index, list[str]]:
    index = faiss.read_index(INDEX_PATH)
    chunks = pickle.loads(Path(CHUNKS_PATH).read_bytes())
    return index, chunks
