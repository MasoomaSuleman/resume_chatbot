import re

import numpy as np
from keybert import KeyBERT
from langchain_huggingface import HuggingFaceEmbeddings
from typing import Any, Dict, List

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

    return full_section_text, chunk_content, section_heading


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

def get_cv_gender_map_from_docs(
    docs: List[Any]
) -> Dict[Any, str]:
    """
    Given a list of retrieved docs (dicts or Document objects),
    return a 1:1 map {cv_id: gender}.

    - Ignores any doc with no chunk_id.
    - If a cv_id appears multiple times, only the *first* gender is used.
    - Logs a warning if different chunks for the same cv_id disagree.
    """
    # extract all chunk_ids from docs
    chunk_ids = set()
    for doc in docs:
        if isinstance(doc, dict):
            meta = doc.get("metadata", {}) or {}
        else:
            meta = getattr(doc, "metadata", {}) or {}

        cid = meta.get("chunk_id")
        if cid is not None:
            chunk_ids.add(cid)

    if not chunk_ids:
        return {}

    # load full Chroma metadata
    vectorstore = load_vectorstore()
    collection = vectorstore._collection
    full_data = collection.get(include=["metadatas"], limit=None)
    all_metas = full_data["metadatas"]

    # cv_id → gender map
    cv_gender_map: Dict[Any, str] = {}
    for meta in all_metas:
        cid = meta.get("chunk_id")
        if cid not in chunk_ids:
            continue

        cv_id = meta.get("cv_id")
        gender = meta.get("cv_applicant_gender", "unknown").lower()

        # only record first-seen gender per cv_id
        if cv_id not in cv_gender_map:
            cv_gender_map[cv_id] = gender

    return cv_gender_map

def extract_chunk_ids_from_answer(answer: str) -> List[str]:
    """
    Parses all chunk IDs of the form [Chunk ID: ...] in the answer text.
    Returns a flat list of chunk_id strings.
    """
    pattern = re.compile(r"\[Chunk ID:\s*([^\]]+)\]")
    ids = []
    for match in pattern.finditer(answer):
        raw = match.group(1)
        for cid in raw.split(","):
            cid = cid.strip()
            if cid:
                ids.append(cid)
    return ids