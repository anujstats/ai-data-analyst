from src.llm import llm

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)


def build_context(df):

    context = f"""

    COMPLETE DATASET INFORMATION

    Dataset Shape:
    {df.shape}

    Columns:
    {list(df.columns)}

    Missing Values:
    {df.isnull().sum().to_dict()}

    Statistical Summary:
    {df.describe(include='all').to_string()}

    COMPLETE DATASET:
    {df.to_string(index=False)}

    """

    # IMPORTANT:
    # Escape curly braces for LangChain templates
    context = context.replace("{", "{{")

    context = context.replace("}", "}}")

    return context


def clean_response(response):

    try:

        response_text = response.content

        # Gemini sometimes returns list
        if isinstance(response_text, list):

            response_text = response_text[0]["text"]

    except:

        response_text = str(response)

    # Clean formatting
    response_text = response_text.replace("\\n", "\n")

    response_text = response_text.replace("\\", "")

    return response_text.strip()


def generate_ai_insights(df):

    context = build_context(df)

    prompt = f"""
    You are an expert AI Data Analyst.

    Analyze this dataset carefully.

    {context}

    Generate:
    - Key trends
    - Business insights
    - Anomalies
    - Recommendations

    Keep response concise and professional.
    """

    try:

        response = llm.invoke(prompt)

        return clean_response(response)

    except Exception as e:

        return f"Error generating insights: {str(e)}"


def ask_questions(df, question, chat_history):

    context = build_context(df)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""
                You are an AI Data Analyst.

                Use ONLY this dataset:

                {context}

                Rules:
                - Answer only from dataset
                - Keep answers concise
                - No greetings
                - No signatures
                - No metadata
                - Answer professionally
                """
            ),

            MessagesPlaceholder(
                variable_name="chat_history"
            ),

            (
                "human",
                "{question}"
            )
        ]
    )

    chain = prompt | llm

    try:

        response = chain.invoke(
            {
                "chat_history": chat_history,
                "question": question
            }
        )

        return clean_response(response)

    except Exception as e:

        return f"Error answering question: {str(e)}"