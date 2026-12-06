
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path):

    # Load PDF
    loader = PyPDFLoader(file_path)

    # Extract documents page by page
    documents = loader.load()

    if not documents:
        raise ValueError("No content found in PDF!")

    print("PDF loaded successfully!")
    print("Total pages:", len(documents))

    return documents


# Independent testing
if __name__ == "__main__":
    pdf_path = "data/nutritionist_complete_guide.pdf"

    documents = load_pdf(pdf_path)

    print("\nFirst page content:")
    print(documents[0].page_content[:1000])

    print("\nFirst page metadata:")
    print(documents[0].metadata)
