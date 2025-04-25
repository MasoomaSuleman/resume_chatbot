from langchain.text_splitter import RecursiveCharacterTextSplitter
import pandas as pd
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.docstore.document import Document
import google.generativeai as genai
df = pd.read_csv("resume_dataset_with_names_cleaned.csv")
embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

import spacy


nlp = spacy.load("en_core_web_lg")


def analyze_cv_structure(cv_text):
    doc = nlp(cv_text)
    # Expanded list of possible section headings
    section_headings = [
        "experience", "education", "skills", "projects", "work",
        "employment", "professional", "career", "qualifications",
        "certifications", "summary", "objective", "profile",
        "achievements", "awards", "training", "technical skills",
        "computer skills", "languages", "references", "personal details"
    ]

    sections = {}
    current_section = None
    lines = cv_text.split('\n')  # Process line by line for better section detection

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check if line is a section heading
        line_lower = line.lower()
        is_heading = any(
            heading in line_lower and
            len(line.split()) < 5  # Heuristic: headings are usually short
            for heading in section_headings
        )

        if is_heading:
            current_section = line
            sections[current_section] = []
        elif current_section:
            # Handle bullet points (common in resumes)
            if line.startswith(('•', '', '▪', '-', '→')):
                bullet_content = line[1:].strip()
                if bullet_content:
                    sections[current_section].append(bullet_content)
            else:
                sections[current_section].append(line)

    # Fallback if no sections found
    if not sections:
        sections["Summary"] = [sent.text for sent in doc.sents]

    return sections



# Initialize text splitter for lengthy sections
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,           # Target chunk size (in characters)
    chunk_overlap=50,         # Overlap to preserve context
    separators=["\n\n", "\n", "•", "", "▪", "→", "-"],  # Split on section-friendly boundaries
    keep_separator=True       # Keep separators in chunks for readability
)

# Process each CV
all_documents = []

for index, row in df.iterrows():
    cv_applicant_name = row['Applicant_Name']
    cv_text = row['Resume']
    cv_id = row['ID']
    sections = analyze_cv_structure(cv_text)  # Your custom section splitter

    for section_heading, section_content in sections.items():
        section_text = '\n'.join(section_content)

        # Check if section needs splitting
        if len(section_text) > 500:  # Threshold for splitting (adjust as needed)
            sub_chunks = text_splitter.create_documents([section_text])

            # Create Documents for each sub-chunk
            for i, chunk in enumerate(sub_chunks):
                doc = Document(
                    page_content=chunk.page_content,
                    metadata={
                        'cv_id': cv_id,
                        'cv_applicant_name': cv_applicant_name,
                        'section_heading': f"{section_heading} (Part {i+1})",  # Label sub-chunks
                        'category': row['Category'],
                        'chunk_id': f"{cv_id}_{section_heading}_{i}"  # Unique ID for tracking
                    }
                )
                all_documents.append(doc)
        else:
            # No splitting needed
            doc = Document(
                page_content=section_text,
                metadata={
                    'cv_id': cv_id,
                    'cv_applicant_name': cv_applicant_name,
                    'section_heading': section_heading,
                    'category': row['Category'],
                    'chunk_id': f"{cv_id}_{section_heading}_0"
                }
            )
            all_documents.append(doc)

print(all_documents)
vectorstore = Chroma.from_documents(
            documents=all_documents,
            embedding=embedder,
            persist_directory="./chroma_resume_db"
        )