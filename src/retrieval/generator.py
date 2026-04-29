import os

from huggingface_hub import InferenceClient

from src.retrieval.retriever import retrieve

HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def build_prompt(query: str, context_chunks: list[str]) -> str:
    context = "\n\n".join(context_chunks)
    return (
        f"You are a helpful customer support assistant. "
        f"Answer the question using only the information in the context below. "
        f"If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )


def answer(query: str, top_k: int = 3) -> dict:
    chunks = retrieve(query, top_k=top_k)
    prompt = build_prompt(query, chunks)

    client = InferenceClient(token=os.environ["HF_TOKEN"])
    response = client.text_generation(
        prompt,
        model=HF_MODEL,
        max_new_tokens=300,
        temperature=0.2,
    )

    return {
        "query": query,
        "answer": response.strip(),
        "retrieved_chunks": chunks,
    }
