import re
import subprocess
import sys

import spacy
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def setup_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading language model...")
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        return spacy.load("en_core_web_sm")


nlp = setup_spacy()


def load_vectorstore():
    """
    Loads and returns a Chroma vector store with pre-configured embeddings.

    The vector store is persisted on disk and contains resume data with:
    - HuggingFace's 'all-MiniLM-L6-v2' embeddings for semantic search
    - Metadata including chunk IDs and applicant names

    Returns:
        Chroma: Initialized vector store instance ready for querying
    """
    # Initialize embeddings model for text vectorization
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load Chroma vector store from persistent directory
    vectorstore = Chroma(
        persist_directory="./vectorstore/chroma_resume_db",  # Location of stored vectors
        embedding_function=embeddings,  # Embedding model to use
    )
    return vectorstore


def get_relevant_context(query, k=None):
    """
    Retrieves the most relevant resume chunks for a given query
    with dynamic k value based on query type

    Args:
        query (str): Search query (e.g., "Python developer with AWS experience")
        k (int): Number of document chunks to retrieve (default:  None)

    Returns:
        tuple: (retrieved_context, docs) where:
            - retrieved_context: Formatted string containing all relevant chunks with metadata
            - docs: Raw document objects with full metadata

    Each returned chunk includes:
    - Chunk ID for reference
    - Applicant name for attribution
    - The actual content text
    """

    # Determine optimal k based on query analysis
    if k is None:
        k = calculate_optimal_k(query)

    # Initialize retriever with specified number of results
    retriever = load_vectorstore().as_retriever(search_kwargs={"k": k})

    # Execute semantic search
    docs = retriever.invoke(query)

    # Format results with metadata
    retrieved_context = ""
    for doc in docs:
        # Extract and format metadata
        resume_source = f"Chunk ID: {doc.metadata['chunk_id']}"
        resume_name = f"Resume Application Name: {doc.metadata['cv_applicant_name']}"

        # Combine metadata with content
        doc_content = (
            resume_source + "\n" + resume_name + "\n" + doc.page_content + "\n\n\n"
        )
        retrieved_context += doc_content

    return retrieved_context, docs


def calculate_optimal_k(query):
    """
    Dynamically determines number of documents to retrieve based on query type

    Returns:
        int: Optimal k value for retrieval
    """
    # First analyze with NLP
    doc = nlp(query.lower())

    # 1. Questions about specific people (smallest k)
    if any(ent.label_ == "PERSON" for ent in doc.ents):
        return 3

    # 2. Questions indicating need for broad context (largest k)
    if any(
        token.text in {"many", "several", "various", "all", "overall"} for token in doc
    ):
        return 15

    # 3. Explicit patterns (medium k)
    # Specific candidate queries
    if (
        "candidate named" in query
        or "applicant called" in query
        or re.search(r"\[id:.+\]", query)
    ):
        return 3

    # Comparison queries
    elif "compare" in query or "difference between" in query or "similarities" in query:
        return 8

    # General analysis queries (largest k)
    elif (
        "trends" in query
        or "overview" in query
        or "summary" in query
        or "generally" in query
        or "most common" in query
    ):
        return 15

    # Skill-based queries
    elif (
        "who knows" in query
        or "experience with" in query
        or "skilled in" in query
        or "proficient in" in query
    ):
        return 10

    # List-type questions
    elif "list" in query or "show me all" in query or "which candidates" in query:
        return 12

    # Default for other queries (increased from original)
    return 8
