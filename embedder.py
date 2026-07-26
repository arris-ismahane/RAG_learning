from sentence_transformers import SentenceTransformer
from document_loader import load_and_chunk_documents, DOCUMENTS_DIR

MODEL_NAME = "all-MiniLM-L6-v2"


def embed_chunks(chunks: list[dict], model_name: str = MODEL_NAME) -> list[dict]:
    """Add an 'embedding' vector to every chunk dict, using the given model."""
    model = SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(texts)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    return chunks


if __name__ == "__main__":
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    chunks = embed_chunks(chunks)

    print(f"Embedded {len(chunks)} chunks")
    print(f"Vector dimension: {len(chunks[0]['embedding'])}")
    print(f"First 5 numbers of chunk 0's vector: {chunks[0]['embedding'][:5]}")
