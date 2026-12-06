
from langchain_core.prompts import ChatPromptTemplate


def create_prompt():

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a helpful nutrition assistant.

            Answer the user's question using ONLY the
            context provided from the nutritionist PDF.

            Follow these rules:

            1. Give clear and simple answers.
            2. Use only the information in the context.
            3. Do not invent nutritional facts.
            4. If the answer is not available in tahe context,
               say:
               "I could not find this information in the
               provided nutritionist document."
            5. Explain technical terms in simple language.
            6. Do not diagnose medical conditions or replace
               advice from a qualified healthcare professional.

            Context:
            {context}
            """
        ),

        (
            "human",
            """
            Question: {question}

            Please answer based on the provided context.
            """
        )

    ])

    return prompt


if __name__ == "__main__":

    prompt = create_prompt()

    print("Prompt template created successfully!")
    print(prompt)
