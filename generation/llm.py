
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


def get_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. "
            "Please check your .env file."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )

    print("Google Gemini connected successfully!")

    return llm


if __name__ == "__main__":

    llm = get_llm()

    response = llm.invoke(
        "Explain what a balanced diet means in simple words."
    )

    print("\nGemini Response:")
    print(response.content)
