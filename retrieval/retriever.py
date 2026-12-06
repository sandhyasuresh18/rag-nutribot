
from langchain_community.vectorstores import FAISS

from ingestion.embedding import create_embedding_model


def load_vector_database():
    """
    Load the previously saved FAISS vector database.
    """

    embedding_model = create_embedding_model()

    vector_store = FAISS.load_local(
        folder_path="vectorstore/nutritionist_faiss",
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )

    print("FAISS database loaded successfully!")

    return vector_store


def retrieve_documents(query, vector_store, k=3):
    """
    Retrieve the top k relevant documents for a user query.
    """

    if not query.strip():
        raise ValueError("Please enter a valid question!")

    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    print("\nRetrieved documents:", len(results))

    return results


if __name__ == "__main__":

    print("\n========== RETRIEVAL PHASE ==========")

    # Step 1: Load FAISS database
    vector_store = load_vector_database()

    # Step 2: Ask a sample question
    query = "What are the benefits of drinking water?"

    print("\nUser Question:", query)

    # Step 3: Retrieve relevant documents
    retrieved_docs = retrieve_documents(
        query=query,
        vector_store=vector_store,
        k=3
    )

    # Step 4: Display retrieved results
    print("\n========== RETRIEVED CONTENT ==========")

    for i, doc in enumerate(retrieved_docs, start=1):

        print(f"\nDocument {i}")
        print("----------------------------")

        print("Content:")
        print(doc.page_content)

        print("\nMetadata:")
        print(doc.metadata)

    print("\n========== RETRIEVAL COMPLETED ==========")
