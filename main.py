from sentence_transformers import SentenceTransformer

from document_loader import DOCUMENTS_DIR, load_and_chunk_documents
from embedder import MODEL_NAME as EMBED_MODEL_NAME
from embedder import embed_chunks
from generator import generate_answer
from retriever import retrieve_top_k


def main():
    print("Loading and embedding documents...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    chunks = embed_chunks(chunks, EMBED_MODEL_NAME)
    print(f"Ready. {len(chunks)} chunks loaded from {DOCUMENTS_DIR}/\n")

    while True:
        query = input("Ask a question (or 'quit'): ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        top_chunks = retrieve_top_k(query, chunks, embed_model, k=3)
        answer = generate_answer(query, top_chunks)

        print(f"\nAnswer: {answer}\n")
        print("Sources:", ", ".join(f"{c['source']}#chunk{c['chunk_index']}" for c in top_chunks))
        print()


if __name__ == "__main__":
    main()
