
import re

from langchain_core.documents import Document


def clean_documents(documents):

    cleaned_documents = []

    for doc in documents:

        text = doc.page_content

        # Remove extra spaces and tabs
        text = re.sub(r"[ \t]+", " ", text)

        # Remove excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove leading and trailing spaces
        text = text.strip()

        # Keep only non-empty pages
        if text:

            cleaned_doc = Document(
                page_content=text,
                metadata=doc.metadata.copy()
            )

            cleaned_documents.append(cleaned_doc)

    print("Text cleaning completed!")
    print("Documents after cleaning:", len(cleaned_documents))

    return cleaned_documents


# Independent testing
if __name__ == "__main__":

    from ingestion.document_loader import load_pdf

    documents = load_pdf("data/nutritionist_complete_guide.pdf")


    cleaned_documents = clean_documents(documents)

    print("\nCleaned first page:")
    print(cleaned_documents[0].page_content[:1000])

    print("\nMetadata:")
    print(cleaned_documents[0].metadata)
