
import os
import re
import numpy as np
import chromadb

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# Configuration
DOCUMENTS_PATH = "documents"
DB_PATH = "chroma_db"
COLLECTION_NAME = "retrieval_documents"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


# 1. Load Documents
def load_documents():
    documents = []

    folder_path = os.path.abspath(DOCUMENTS_PATH)

    print("\nDocuments folder:", folder_path)

    if not os.path.exists(folder_path):
        print("Documents folder does not exist!")
        return documents

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if filename.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8-sig") as file:
                text = file.read().strip()

                print("Reading:", filename)
                print("Characters found:", len(text))

                if text:
                    documents.append({
                        "text": text,
                        "source": filename
                    })
                else:
                    print("Warning: Empty file:", filename)

    return documents


# 2. Create Chunks
def create_chunks(documents):
    chunks = []

    for document in documents:
        text = document["text"]

        # Split text using sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)

        for sentence in sentences:
            sentence = sentence.strip()

            if sentence:
                chunks.append({
                    "text": sentence,
                    "source": document["source"]
                })

        # Fallback if sentence splitting creates no chunks
        if not sentences and text.strip():
            chunks.append({
                "text": text.strip(),
                "source": document["source"]
            })

    return chunks


# 3. Load Embedding Model
def load_embedding_model():
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    return model


# 4. Create Vector Store
def create_vector_store(chunks, model):
    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(texts).tolist()

    ids = [
        f"{chunk['source']}_{i}"
        for i, chunk in enumerate(chunks)
    ]

    metadatas = [
        {"source": chunk["source"]}
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("\nDocuments stored in ChromaDB successfully!")
    print("Total chunks stored:", len(chunks))

    return collection


# 5. Similarity Search
def similarity_search(collection, model, query):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K
    )

    print("\n--- Similarity Search Results ---")

    for i, document in enumerate(results["documents"][0]):
        print(f"\nResult {i + 1}")
        print("Document:", document)
        print("Source:", results["metadatas"][0][i]["source"])


# 6. Similarity Search With Score
def similarity_search_with_score(collection, model, query):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )

    print("\n--- Similarity Search with Score ---")

    for i, document in enumerate(results["documents"][0]):
        print(f"\nResult {i + 1}")
        print("Document:", document)
        print("Source:", results["metadatas"][0][i]["source"])
        print("Cosine Distance:",
              round(results["distances"][0][i], 4))


# 7. Metadata Filtering
def metadata_filter_search(collection, model, query, source):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        where={"source": source}
    )

    print("\n--- Metadata Filtering Results ---")

    if not results["documents"][0]:
        print("No matching documents found!")
        return

    for i, document in enumerate(results["documents"][0]):
        print(f"\nResult {i + 1}")
        print("Document:", document)
        print("Source:", results["metadatas"][0][i]["source"])


# 8. Maximum Marginal Relevance
def mmr_search(collection, model, query, lambda_param=0.5):
    query_embedding = model.encode([query])[0]

    results = collection.get(
        include=["documents", "embeddings", "metadatas"]
    )

    documents = results["documents"]
    embeddings = np.array(results["embeddings"])

    if len(documents) == 0:
        print("No documents found!")
        return

    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(embeddings, axis=1)

    if query_norm == 0 or np.any(document_norms == 0):
        print("Cannot calculate similarity for zero embeddings!")
        return

    similarity_to_query = np.dot(
        embeddings, query_embedding
    ) / (document_norms * query_norm)

    selected = []
    candidates = list(range(len(documents)))

    while candidates and len(selected) < TOP_K:
        mmr_scores = []

        for idx in candidates:
            if not selected:
                diversity = 0
            else:
                similarities = []

                for j in selected:
                    similarity = np.dot(
                        embeddings[idx], embeddings[j]
                    ) / (
                        document_norms[idx] * document_norms[j]
                    )

                    similarities.append(similarity)

                diversity = max(similarities)

            score = (
                lambda_param * similarity_to_query[idx]
                - (1 - lambda_param) * diversity
            )

            mmr_scores.append((score, idx))

        best_idx = max(mmr_scores)[1]

        selected.append(best_idx)
        candidates.remove(best_idx)

    print("\n--- MMR Search Results ---")

    for i, idx in enumerate(selected):
        print(f"\nResult {i + 1}")
        print("Document:", documents[idx])
        print("Source:", results["metadatas"][idx]["source"])


# 9. Hybrid Search Using Vector Search and BM25
def hybrid_search(collection, model, query):
    query_embedding = model.encode([query]).tolist()

    vector_results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K
    )

    all_results = collection.get(
        include=["documents", "metadatas"]
    )

    documents = all_results["documents"]
    metadatas = all_results["metadatas"]
    ids = all_results["ids"]

    if not documents:
        print("No documents found!")
        return

    tokenized_documents = [
        doc.lower().split() for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    keyword_scores = bm25.get_scores(query.lower().split())

    combined_scores = {}

    # Vector ranking contribution
    for rank, doc_id in enumerate(vector_results["ids"][0]):
        combined_scores[doc_id] = 1 / (60 + rank + 1)

    # BM25 ranking contribution
    keyword_order = np.argsort(keyword_scores)[::-1]

    for rank, idx in enumerate(keyword_order):
        doc_id = ids[idx]

        combined_scores[doc_id] = (
            combined_scores.get(doc_id, 0)
            + 1 / (60 + rank + 1)
        )

    sorted_results = sorted(
        combined_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:TOP_K]

    print("\n--- Hybrid Search Results ---")

    for i, (doc_id, score) in enumerate(sorted_results):
        idx = ids.index(doc_id)

        print(f"\nResult {i + 1}")
        print("Document:", documents[idx])
        print("Source:", metadatas[idx]["source"])
        print("Combined Score:", round(float(score), 6))


# 10. Main Function
def main():
    print("\n===================================")
    print("     RAG DATA RETRIEVAL PIPELINE")
    print("===================================")

    # Load documents
    documents = load_documents()

    if not documents:
        print("\nNo valid text documents found!")
        return

    print("\nDocuments loaded:", len(documents))

    # Create chunks
    chunks = create_chunks(documents)

    if not chunks:
        print("No chunks created!")
        return

    print("Chunks created:", len(chunks))

    # Load model
    model = load_embedding_model()

    # Create vector database
    collection = create_vector_store(chunks, model)

    available_sources = sorted(
        {document["source"] for document in documents}
    )

    # Retrieval menu
    while True:
        print("\n========== RETRIEVAL MENU ==========")
        print("1. Similarity Search")
        print("2. Similarity Search with Score")
        print("3. Metadata Filtering")
        print("4. MMR Search")
        print("5. Hybrid Search")
        print("6. Exit")

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == "6":
            print("\nThank you for using the pipeline!")
            break

        if choice not in ["1", "2", "3", "4", "5"]:
            print("Invalid choice!")
            continue

        query = input("\nEnter your search query: ").strip()

        if not query:
            print("Query cannot be empty!")
            continue

        if choice == "1":
            similarity_search(collection, model, query)

        elif choice == "2":
            similarity_search_with_score(collection, model, query)

        elif choice == "3":
            print("\nAvailable documents:")

            for source in available_sources:
                print("-", source)

            source = input("\nEnter document filename: ").strip()

            if source not in available_sources:
                print("Invalid filename!")
                continue

            metadata_filter_search(
                collection, model, query, source
            )

        elif choice == "4":
            mmr_search(collection, model, query)

        elif choice == "5":
            hybrid_search(collection, model, query)


if __name__ == "__main__":
    main()
