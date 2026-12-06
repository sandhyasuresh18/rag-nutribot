
from langchain_core.output_parsers import StrOutputParser

from generation.llm import get_llm
from generation.prompt_template import create_prompt

from retrieval.retriever import (
    load_vector_database,
    retrieve_documents
)


# --------------------------------
# 1. FORMAT RETRIEVED DOCUMENTS
# --------------------------------

def format_documents(documents):

    context = ""

    for i, doc in enumerate(documents, start=1):

        page = doc.metadata.get("page_label")

        if page is None:
            page = doc.metadata.get("page", "Unknown")

            if isinstance(page, int):
                page += 1

        context += f"""
Document {i}
Page: {page}

Content:
{doc.page_content}

"""

    return context


# --------------------------------
# 2. GENERATE ANSWER
# --------------------------------

def generate_answer(question, vector_store):

    # Step 1: Retrieve relevant documents

    retrieved_docs = retrieve_documents(
        query=question,
        vector_store=vector_store,
        k=3
    )

    if not retrieved_docs:

        return (
            "I could not find relevant information "
            "in the provided nutritionist document.",
            []
        )

    # Step 2: Prepare context

    context = format_documents(retrieved_docs)

    # Step 3: Load Google Gemini

    llm = get_llm()

    # Step 4: Create prompt template

    prompt = create_prompt()

    # Step 5: Create LangChain chain

    chain = prompt | llm | StrOutputParser()

    # Step 6: Generate answer

    answer = chain.invoke({

        "context": context,
        "question": question

    })

    return answer, retrieved_docs


# --------------------------------
# 3. TEST GENERATION PHASE
# --------------------------------

if __name__ == "__main__":

    print("\n========== GENERATION PHASE ==========")

    # Load FAISS database

    vector_store = load_vector_database()

    # Sample question

    question = "What are the benefits of calcium?"

    print("\nUser Question:", question)

    # Generate answer

    answer, source_documents = generate_answer(
        question,
        vector_store
    )

    print("\n========== GENERATED ANSWER ==========")

    print(answer)

    print("\n========== SOURCE DOCUMENTS ==========")

    for i, doc in enumerate(source_documents, start=1):

        print(f"\nSource {i}")

        print("Content:")
        print(doc.page_content)

        print("Metadata:")
        print(doc.metadata)

    print("\n========== GENERATION COMPLETED ==========")
