
import os

from langchain_community.vectorstores import FAISS


def create_vector_database(chunks, embedding_model):

    if not chunks:
        raise ValueError("No chunks available!")

    # Create FAISS vector database
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    # Save database
    save_path = "vectorstore/nutritionist_faiss"

    os.makedirs("vectorstore", exist_ok=True)

    vector_store.save_local(save_path)

    print("FAISS database created successfully!")

    print("Database saved at:", save_path)

    print("Total vectors:", vector_store.index.ntotal)

    return vector_store


# Independent testing
if __name__ == "__main__":

    from ingestion.document_loader import load_pdf
    from ingestion.text_cleaner import clean_documents
    from ingestion.chunking import split_documents
    from ingestion.embedding import create_embedding_model

    documents = load_pdf("data/nutritionist_complete_guide.pdf")


    cleaned_documents = clean_documents(documents)

    chunks = split_documents(cleaned_documents)

    embedding_model = create_embedding_model()

    vector_store = create_vector_database(
        chunks,
        embedding_model
    )

    print("\nVector database testing completed!")
