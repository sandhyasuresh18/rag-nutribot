
import os

from ingestion.document_loader import load_pdf
from ingestion.text_cleaner import clean_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embedding_model
from ingestion.vector_database import create_vector_database


def run_ingestion():

    pdf_path = "data/nutritionist_complete_guide.pdf"

    # Step 1: Document Loading
    print("\n========== STEP 1: PDF LOADING ==========")

    documents = load_pdf(pdf_path)

    # Step 2: Text Cleaning
    print("\n========== STEP 2: TEXT CLEANING ==========")

    cleaned_documents = clean_documents(documents)

    if not cleaned_documents:
        raise ValueError("No usable PDF text found!")

    # Step 3: Chunking
    print("\n========== STEP 3: TEXT CHUNKING ==========")

    chunks = split_documents(cleaned_documents)

    if not chunks:
        raise ValueError("No chunks created!")

    # Step 4: Embedding Generation
    print("\n========== STEP 4: EMBEDDINGS ==========")

    embedding_model = create_embedding_model()

    # Step 5: Vector Database
    print("\n========== STEP 5: FAISS DATABASE ==========")

    vector_store = create_vector_database(
        chunks,
        embedding_model
    )

    # Final Output
    print("\n======================================")
    print("INGESTION COMPLETED SUCCESSFULLY!")
    print("======================================")

    print("Total PDF pages:", len(documents))
    print("Total cleaned pages:", len(cleaned_documents))
    print("Total chunks:", len(chunks))
    print("Total vectors:", vector_store.index.ntotal)


if __name__ == "__main__":
    if not os.path.exists("data/nutritionist_complete_guide.pdf"):
        raise FileNotFoundError(
            "Please add nutritionist.pdf inside the data folder!"
        )

    run_ingestion()
