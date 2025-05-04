import os
import re

import google.generativeai as genai
from dotenv import load_dotenv
from trulens.apps.custom import TruCustomApp, instrument

from utils.trulens_custom import feedbacks
from utils.vector_store import get_relevant_context

# Load environment variables from .env file
load_dotenv()

# Get Google API key from environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure the Gemini AI client with the API key
genai.configure(api_key=GOOGLE_API_KEY)

# Initialize the Gemini model (using 1.5 Flash version)
gemini = genai.GenerativeModel("gemini-1.5-flash")


class RAG_from_scratch:
    """
    A custom RAG (Retrieval-Augmented Generation) implementation that:
    1. Retrieves relevant context from a vector store
    2. Uses Gemini to generate responses based on the retrieved context
    """

    @instrument
    def retrieve(self, query: str, k: int = 10):
        """
        Retrieves relevant text chunks from the vector store based on the query.

        Args:
            query (str): The search query
            k (int): Number of relevant chunks to retrieve (default: 10)

        Returns:
            tuple: (context, documents) where:
                - context: concatenated relevant text
                - documents: source documents with metadata
        """
        return get_relevant_context(query, k=k)

    @instrument
    def generate_completion(self, query: str, context: str):
        """
        Generates an answer using Gemini model with the provided context.

        Args:
            query (str): The user's question/query
            context (str): Relevant context retrieved from vector store

        Returns:
            tuple: (cleaned_answer, raw_answer) where:
                - cleaned_answer: response with metadata removed
                - raw_answer: original model response
        """
        # Prepare prompt variables
        prompt_contents = {"query": query, "context": context}

        # Load and format the prompt template
        with open("utils/prompt.txt", "r", encoding="utf-8") as file:
            prompt_txt = file.read()
        prompt = prompt_txt.format(**prompt_contents)
        print(f"prompt: {prompt}")

        # Generate response from Gemini
        response = gemini.generate_content(prompt)
        answer = response.text

        print(f"answer: {answer}")

        # Clean the response (remove chunk IDs etc.)
        cleaned_answer = clean_llm_response(answer)

        return cleaned_answer, answer

    @instrument
    def query(self, query: str, k: int = None):
        """
        End-to-end RAG pipeline: retrieve context with dynamic retrieval size
        then generate completion.

        Args:
            query (str): The user's question/query
            k (int): Number of relevant chunks to retrieve (default: None)

        Returns:
            tuple: (cleaned_answer, raw_answer, docs) where:
                - cleaned_answer: final cleaned response
                - raw_answer: original model response
                - docs: source documents used for context
        """
        # Step 1: Retrieve relevant context
        context, docs = self.retrieve(query, k)  # Pass through the k parameter

        # Step 2: Generate completion using the context
        cleaned_answer, answer = self.generate_completion(query, context)

        return cleaned_answer, answer, docs, context


# Initialize the RAG pipeline
rag = RAG_from_scratch()

# Set up TruLens for monitoring and evaluation
tru_rag = TruCustomApp(
    rag,
    app_name="RAG",  # Application name for tracking
    app_version="v1",  # Version identifier
    feedbacks=feedbacks,  # Custom feedback functions
)


def clean_llm_response(text):
    """
    Cleans LLM response by removing chunk references and other artifacts.
    Args:
        text (str): Raw LLM response text

    Returns:
        str: Cleaned text with chunk references removed
    """

    stripped_text = re.sub(r'\s*\[Chunk ID: [^\]]+\]', '', text)
    cleaned_text =  stripped_text.replace("\n", "\n\n")
    formatted_text = re.sub(r'\s*\*', r'\n\n*', cleaned_text)

    return formatted_text


def get_clarifying_question(query,context):
    prompt_contents = {"query": query, "context": context}

    with open('utils/clarification_prompt.txt', 'r', encoding='utf-8') as file:
        prompt_txt = file.read()
    prompt = prompt_txt.format(**prompt_contents)
    print(f"prompt: {prompt}")
    response = gemini.generate_content(prompt)
    clarification_question = response.text

    print(f"clarification_question: {clarification_question}")

    return clarification_question