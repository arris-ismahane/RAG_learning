import numpy as np
from sentence_transformers import SentenceTransformer

from document_loader import load_and_chunk_documents, DOCUMENTS_DIR
from embedder import embed_chunks, MODEL_NAME


def cosine_similarity(query_vector: np.ndarray, chunk_vectors: np.ndarray) -> np.ndarray:
    """Return a similarity score (1 chunk = 1 score) between the query and every chunk vector."""
    query_norm = query_vector / np.linalg.norm(query_vector)
    chunk_norms = chunk_vectors / np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    return chunk_norms @ query_norm


def retrieve_top_k(query: str, chunks: list[dict], model: SentenceTransformer, k: int = 3) -> list[dict]:
    """Return the k chunks most similar in meaning to the query."""
    query_vector = model.encode(query)
    chunk_vectors = np.array([chunk["embedding"] for chunk in chunks])

    scores = cosine_similarity(query_vector, chunk_vectors)
    top_indices = np.argsort(scores)[::-1][:k]

    return [{**chunks[i], "score": float(scores[i])} for i in top_indices]


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    chunks = embed_chunks(chunks, MODEL_NAME)

    query = "What is this thesis about?"
    results = retrieve_top_k(query, chunks, model, k=3)

    print(f"Query: {query}\n")
    for r in results:
        print(f"--- score={r['score']:.3f} | {r['source']} chunk {r['chunk_index']} ---")
        print(r["text"])
        print()
