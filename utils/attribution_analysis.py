import re

import numpy as np
from keybert import KeyBERT
from langchain_huggingface import HuggingFaceEmbeddings

from utils.vector_store import load_vectorstore


def get_section_content(chunk_id, docs):
    """
    Retrieves the full content of a section and the specific chunk content based on chunk ID.

    Args:
        chunk_id (str): The ID of the chunk to find
        docs (list): List of document chunks to search through

    Returns:
        tuple: (full_section_text, chunk_content) where:
            - full_section_text: concatenated content of all chunks in the same section
            - chunk_content: content of the specific requested chunk
    """
    # Find the chunk with matching chunk_id
    chunk = next(
        (chunk for chunk in docs if chunk.metadata["chunk_id"] == chunk_id), None
    )

    if not chunk:
        return "Chunk ID not found."

    # Extract metadata from the found chunk
    cv_id = chunk.metadata["cv_id"]
    section_heading = chunk.metadata["section_heading"]
    chunk_content = chunk.page_content

    # Load vector store and get all documents
    vectorstore = load_vectorstore()
    collection = vectorstore._collection
    all_docs = collection.get()

    # Filter documents by cv_id and section_heading
    section_chunks = [
        {"content": doc, "metadata": meta}
        for doc, meta in zip(all_docs["documents"], all_docs["metadatas"])
        if meta["cv_id"] == cv_id and meta["section_heading"] == section_heading
    ]

    for section in section_chunks:
        print(section)

    # Sort chunks by section part number
    section_chunks_sorted = sorted(
        section_chunks, key=lambda c: c["metadata"]["section_part_number"]
    )

    # Combine all chunks in section into single text
    full_section_text = " ".join(chunk["content"] for chunk in section_chunks_sorted)

    return full_section_text.replace("\n", "\n\n"), chunk_content, section_heading


def attribution_analysis(phrase_chunk_dict, docs):
    """
    Performs attribution analysis by mapping phrases to their source sections and chunks.

    Args:
        phrase_chunk_dict (dict): Dictionary mapping phrases to list of chunk IDs
        docs (list): List of document chunks to search through

    Returns:
        dict: Dictionary mapping each phrase to its source sections and chunks
    """
    attribution_analysis_dict = {}
    for phrase, chunk_ids in phrase_chunk_dict.items():
        print(phrase)
        for chunk_id in chunk_ids:
            full_section_text, chunk_content, section_heading = get_section_content(chunk_id,docs)
            if phrase not in attribution_analysis_dict.keys():
                attribution_analysis_dict[phrase] = []
                attribution_analysis_dict[phrase].append(
                    {
                        "section_heading": section_heading,
                        "full_section_text": full_section_text,
                        "chunk_content": chunk_content,
                    }
                )
            else:
                attribution_analysis_dict[phrase].append(
                    {
                        "section_heading":section_heading,
                        "full_section_text": full_section_text,
                        "chunk_content": chunk_content,
                    }
                )

    return attribution_analysis_dict


def extract_phrase_chunkid_map(text):
    """
    Extracts a mapping of phrases to chunk IDs from formatted text.

    The expected text format is "phrase [Chunk ID: id1,id2,...]"

    Args:
        text (str): Input text containing phrases and chunk IDs

    Returns:
        dict: Dictionary mapping each phrase to its associated chunk IDs
    """
    pattern = re.compile(r"(.*?)(?:\s*\[Chunk ID: ([^\]]+)\])", re.DOTALL)

    phrase_chunk_map = {}

    for match in pattern.finditer(text):
        phrase = match.group(1).strip()
        phrase = re.sub(r"^\.", "", phrase).strip()
        raw_ids = match.group(2)

        # Split multiple chunk IDs
        chunk_ids = re.split(r",", raw_ids)
        chunk_ids = [chunk_id.strip() for chunk_id in chunk_ids if chunk_id.strip()]

        if phrase:
            phrase_chunk_map[phrase] = chunk_ids

    return phrase_chunk_map


def compute_cosine_similarity(phrase, chunk_content):
    """
    Computes cosine similarity between a phrase and chunk content using embeddings.

    Args:
        phrase (str): The input phrase
        chunk_content (str): The content to compare against

    Returns:
        float: Cosine similarity score between the phrase and chunk embeddings
    """
    # Initialize embedding model
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Generate embeddings
    phrase_embedding = embedder.embed_query(phrase)
    chunk_embedding = embedder.embed_query(chunk_content)

    # Normalize embeddings
    phrase_embedding /= np.linalg.norm(phrase_embedding)
    chunk_embedding /= np.linalg.norm(chunk_embedding)

    # Compute cosine similarity
    similarity_score = np.dot(phrase_embedding, chunk_embedding)

    return similarity_score


def get_top_keywords(text, top_n=5):
    """
    Extracts top keywords from text using KeyBERT model.

    Args:
        text (str): Input text to analyze
        top_n (int): Number of top keywords to return

    Returns:
        list: List of top keywords with their scores
    """
    # Initialize KeyBERT model
    kw_model = KeyBERT("all-MiniLM-L6-v2")

    # Extract keywords
    keywords = kw_model.extract_keywords(text, top_n=top_n)

    return keywords
