import sys
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import google.generativeai as genai
import re
import torch
from dotenv import load_dotenv
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
sys.modules['torch.classes'].__path__ = []

genai.configure(api_key=GOOGLE_API_KEY)
gemini = genai.GenerativeModel("gemini-1.5-flash")

def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="./vectorstore/chroma_resume_db", embedding_function=embeddings)
    return vectorstore


def get_relevant_context(query, k=10):
    retriever = load_vectorstore().as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    retrieved_context = ""
    for doc in docs:
        resume_source = f"Chunk ID: {doc.metadata['chunk_id']}" 
        resume_name = f"Resume Application Name: {doc.metadata['cv_applicant_name']}"
        doc_content = resume_source + "\n" + resume_name + "\n" + doc.page_content + "\n\n\n"
        retrieved_context+=doc_content

    return retrieved_context, docs

def extract_phrase_chunkid_map(text):
    pattern = re.compile(r'(.*?)(?:\s*\[Chunk ID: ([^\]]+)\])', re.DOTALL)

    phrase_chunk_map = {}
    
    for match in pattern.finditer(text):
        phrase = match.group(1).strip()
        phrase = re.sub(r'^\.', '', phrase).strip()
        raw_ids = match.group(2)

        chunk_ids = re.split(r',', raw_ids)
        chunk_ids = [chunk_id.strip() for chunk_id in chunk_ids if chunk_id.strip()]
        
        if phrase:
            phrase_chunk_map[phrase] = chunk_ids
    
    return phrase_chunk_map

def get_section_content(chunk_id, docs):

    chunk = next((chunk for chunk in docs if chunk.metadata['chunk_id'] == chunk_id), None)

    if not chunk:
        return "Chunk ID not found."

    cv_id = chunk.metadata['cv_id']
    section_heading = chunk.metadata['section_heading']
    chunk_content = chunk.page_content

    vectorstore = load_vectorstore()
    collection = vectorstore._collection
    all_docs = collection.get()
    section_chunks = [
        {'content': doc, 'metadata': meta}
        for doc, meta in zip(all_docs['documents'], all_docs['metadatas'])
        if meta['cv_id'] == cv_id and meta['section_heading'] == section_heading
    ]

    for section in section_chunks:
        print(section)

    section_chunks_sorted = sorted(
        section_chunks,
        key=lambda c: c['metadata']['section_part_number']
    )

    full_section_text = " ".join(chunk['content'] for chunk in section_chunks_sorted)

    return full_section_text, chunk_content

def attribution_analysis(phrase_chunk_dict,docs):
    attribution_analysis_dict = {}
    for phrase, chunk_ids in phrase_chunk_dict.items():
        print(phrase)
        full_text = ""
        for chunk_id in chunk_ids:
            full_section_text, chunk_content = get_section_content(chunk_id,docs)
            if phrase not in attribution_analysis_dict.keys():
                attribution_analysis_dict[phrase] = []
                attribution_analysis_dict[phrase].append({"full_section_text": full_section_text, "chunk_content": chunk_content})
            else:
                attribution_analysis_dict[phrase].append({"full_section_text": full_section_text, "chunk_content": chunk_content})
        
    return attribution_analysis_dict
            
            

def clean_llm_response(text):

    stripped_text = re.sub(r'\s*\[Chunk ID: [^\]]+\]', '', text)

    return stripped_text

def generate_gemini_response(query):
    context, docs = get_relevant_context(query)
    print(context)
    
    prompt = f"""
    You are an expert assistant reviewing resume data to answer user queries. Each resume has a unique ID and an associated application name. You must respond to the user's query using only the given context chunks.

    For every fact or phrase in your answer, explicitly include:
    - The **application name** mentioned in the chunk (e.g., “ABC”, “XYZ”) as part of the answer.
    - The corresponding **chunk ID** (e.g., [Chunk ID: 101_Experience_0] or [Chunk ID: 101_Experience:_0]) the answer came from. 
    - If the answer uses more than one chunk then separate each Chunk ID using comma (e.g. [Chunk ID: 101_Experience_0, 106_Experience:_5])
    Important: Do not modify the Chunk ID values in any way.
    If multiple facts come from different chunks, cite each with their own chunk ID.

    Do not fabricate any information. If the context does not include a relevant answer, say:  
    **"No relevant information found in the provided resumes."**

    When mentioning a candidate or resume, always refer to them by their application name, not by chunk ID.

    ---

    Example 1:  
    Query: What is the candidate's experience in Python?

    Context:  
    Chunk ID: 101_Experience_0  
    Resume Application Name: ABC  
    "worked with Python and Django in backend web development for 3 years."

    Chunk ID: 102_Experience_2  
    Resume Application Name: XYZ  
    "skilled in Java and C++, no experience with Python."

    Answer:  
    ABC has 3 years of experience using Python and Django for backend development [Chunk ID: 101_Experience_0].

    ---

    Example 2:  
    Query: Which candidates have a background in data science?

    Context:  
    Chunk ID: 101_Education:_1  
    Resume Application Name: ABC  
    "completed a Master's in Data Science from NYU."

    Chunk ID: 102_Education_5  
    Resume Application Name: JKL  
    "worked as a data analyst with exposure to data science tools."

    Chunk ID: 105_Education_2  
    Resume Application Name: XYZ  
    "expert in UI/UX design with no mention of data science."

    Answer:  
    ABC has a formal background with a Master's in Data Science [Chunk ID: 101_Education:_1].  
    JKL has work experience involving data science tools [Chunk ID: 102_Education_5].

    ---

    Now answer the following:

    Query: {query}

    Context:  
    {context}

    Answer: 
"""
    
    response = gemini.generate_content(prompt)
    answer = response.text
    print(f"answer: {answer}")

    cleaned_answer = clean_llm_response(answer)

    return cleaned_answer, answer, docs

def compute_cosine_similarity(phrase, chunk_content):
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    phrase_embedding = embedder.embed_query(phrase)
    chunk_embedding = embedder.embed_query(chunk_content)

    # Compute cosine similarity
    phrase_embedding /= np.linalg.norm(phrase_embedding)
    chunk_embedding /= np.linalg.norm(chunk_embedding)

    similarity_score = np.dot(phrase_embedding, chunk_embedding)


    
    return similarity_score

def get_top_keywords(text, top_n=5):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text])
    
    feature_names = np.array(vectorizer.get_feature_names_out())
    tfidf_scores = tfidf_matrix.toarray()[0]
    
    # Get indices of top scores
    top_indices = tfidf_scores.argsort()[::-1][:top_n]
    
    top_keywords = feature_names[top_indices]
    return top_keywords.tolist()