
from langchain_huggingface import HuggingFaceEmbeddings


def create_embedding_model():

    embedding_model = HuggingFaceEmbeddings(

        model_name="sentence-transformers/all-MiniLM-L6-v2",

        model_kwargs={
            "device": "cpu"
        },

        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    print("Embedding model loaded successfully!")

    return embedding_model


# Independent testing
if __name__ == "__main__":

    from ingestion.document_loader import load_pdf
    from ingestion.text_cleaner import clean_documents
    from ingestion.chunking import split_documents

    documents = load_pdf("data/nutritionist_complete_guide.pdf")


    cleaned_documents = clean_documents(documents)

    chunks = split_documents(cleaned_documents)

    embedding_model = create_embedding_model()

    # Convert first chunk into a vector
    vector = embedding_model.embed_query(
        chunks[0].page_content
    )

    print("\nEmbedding generated successfully!")

    print("Vector dimensions:", len(vector))

    print("First 10 values:", vector[:10])
