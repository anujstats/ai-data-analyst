from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os

# Load environment variables
load_dotenv()

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.5
)

# Ask question
response = llm.invoke(
    "Explain machine learning in one sentence."
)

# Print response
print("\nMODEL RESPONSE:\n")
print(response.content)