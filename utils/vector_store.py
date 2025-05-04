from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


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


def get_relevant_context(query, k=10):
    """
    Retrieves the most relevant resume chunks for a given query.

    Args:
        query (str): Search query (e.g., "Python developer with AWS experience")
        k (int): Number of document chunks to retrieve (default: 10)

    Returns:
        tuple: (retrieved_context, docs) where:
            - retrieved_context: Formatted string containing all relevant chunks with metadata
            - docs: Raw document objects with full metadata

    Each returned chunk includes:
    - Chunk ID for reference
    - Applicant name for attribution
    - The actual content text
    """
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
