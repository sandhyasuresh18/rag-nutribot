
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=500,

        chunk_overlap=100,

        separators=["\n\n", "\n", " ", ""]

    )

    chunks = text_splitter.split_documents(documents)

    print("Chunking completed!")
    print("Total chunks:", len(chunks))

    return chunks


# Independent testing
if __name__ == "__main__":

    from ingestion.document_loader import load_pdf
    from ingestion.text_cleaner import clean_documents

    documents = load_pdf("data/nutritionist.pdf")

    cleaned_documents = clean_documents(documents)

    chunks = split_documents(cleaned_documents)

    print("\nFirst chunk:")
    print(chunks[0].page_content)

    print("\nFirst chunk metadata:")
    print(chunks[0].metadata)

    print("\nFirst chunk length:")
    print(len(chunks[0].page_content))
