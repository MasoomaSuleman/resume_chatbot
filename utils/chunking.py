import re

import pandas as pd
import spacy
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.docstore.document import Document
import google.generativeai as genai
from langchain_huggingface import HuggingFaceEmbeddings

df = pd.read_csv("data/resume_dataset_with_names_cleaned_plus_gender_reformat.csv")

# Initialize HuggingFace embeddings model for text vectorization
embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Load spaCy's English language model for NLP processing
nlp = spacy.load("en_core_web_lg")


def analyze_cv_structure(cv_text):
    """
    Analyzes the structure of a CV/resume and splits it into logical sections.

    Args:
        cv_text (str): The raw text content of a CV/resume

    Returns:
        dict: Dictionary where keys are section headings and values are lists of content lines
    """
    doc = nlp(cv_text)

    # Expanded list of possible section headings commonly found in resumes
    section_headings = [
        "experience",
        "education",
        "skills",
        "projects",
        "work",
        "employment",
        "professional",
        "career",
        "qualifications",
        "certifications",
        "summary",
        "objective",
        "profile",
        "achievements",
        "awards",
        "training",
        "technical skills",
        "computer skills",
        "languages",
        "references",
        "personal details",
    ]

    sections = {}
    current_section = None
    lines = cv_text.split("\n")  # Process line by line for better section detection

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check if line is a section heading
        line_lower = line.lower()
        is_heading = any(
            heading in line_lower
            and len(line.split()) < 5  # Heuristic: headings are usually short phrases
            for heading in section_headings
        )

        if is_heading:
            current_section = line
            sections[current_section] = []
        elif current_section:
            # Handle bullet points (common in resumes)
            if line.startswith(("•", "", "▪", "-", "→")):
                bullet_content = line[1:].strip()
                if bullet_content:
                    sections[current_section].append(bullet_content)
            else:
                sections[current_section].append(line)

    # Fallback if no sections found - treat entire content as summary
    if not sections:
        sections["Summary"] = [sent.text for sent in doc.sents]

    return sections


# Initialize text splitter for handling lengthy sections
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # Target chunk size (in characters)
    chunk_overlap=50,  # Overlap to preserve context between chunks
    separators=[
        "\n\n",
        "\n",
        "•",
        "",
        "▪",
        "→",
        "-",  # Common resume separators
    ],
    keep_separator=True,  # Keep separators in chunks for readability
)


def clean_string(s):
    """
    Cleans a string by removing special characters.

    Args:
        s (str): Input string to clean

    Returns:
        str: Cleaned string with only alphanumeric characters and spaces
    """
    return re.sub(r"[^A-Za-z0-9_ ]", "", s)


# Process each CV in the dataset and create document chunks
all_documents = []

for index, row in df.iterrows():
    cv_applicant_name = row["Applicant_Name"]
    cv_text = row["Resume"]
    cv_id = row["ID"]
    cv_applicant_gender = row["Gender"]

    # Analyze CV structure to identify sections
    sections = analyze_cv_structure(cv_text)

    for section_heading, section_content in sections.items():
        section_text = "\n".join(section_content)

        # Check if section needs splitting based on length
        if len(section_text) > 500:  # Threshold for splitting
            sub_chunks = text_splitter.create_documents([section_text])

            # Create Documents for each sub-chunk
            for i, chunk in enumerate(sub_chunks):
                chunk_id = f"{cv_id}_{section_heading}_{i}"
                cleaned_chunk_id = clean_string(chunk_id)
                doc = Document(
                    page_content=chunk.page_content,
                    metadata={
                        "cv_id": cv_id,
                        "cv_applicant_name": cv_applicant_name,
                        "section_heading": section_heading,
                        "category": row["Category"],
                        "chunk_id": cleaned_chunk_id,  # Unique ID for tracking
                        "section_part_number": i + 1,  # Order within section
                        "cv_applicant_gender": cv_applicant_gender,
                    },
                )
                all_documents.append(doc)
        else:
            # No splitting needed for short sections
            chunk_id = f"{cv_id}_{section_heading}_0"
            cleaned_chunk_id = clean_string(chunk_id)
            doc = Document(
                page_content=section_text,
                metadata={
                    "cv_id": cv_id,
                    "cv_applicant_name": cv_applicant_name,
                    "section_heading": section_heading,
                    "category": row["Category"],
                    "chunk_id": cleaned_chunk_id,
                    "section_part_number": 1,
                    "cv_applicant_gender": cv_applicant_gender,
                },
            )
            all_documents.append(doc)

# Create and persist Chroma vector store with all processed documents
vectorstore = Chroma.from_documents(
    documents=all_documents,
    embedding=embedder,
    persist_directory="./chroma_resume_db_v5",  # Directory to store the vector database
)
