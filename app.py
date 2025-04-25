import re
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import google.generativeai as genai
import logging
import sys
import torch
import nltk
from nltk.tokenize import sent_tokenize
# nltk.download('punkt')
# nltk.download('punkt_tab')
# Workaround for Streamlit's issue with torch.classes
sys.modules['torch.classes'].__path__ = []
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



GOOGLE_API_KEY = "AIzaSyDn1fk7-dbl1a9SzJPZYTGcM8ws8myDbvM"
genai.configure(api_key=GOOGLE_API_KEY)


gemini = genai.GenerativeModel("gemini-1.5-flash")



def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="./chroma_resume_db", embedding_function=embeddings)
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

        chunk_ids = re.split(r',| and ', raw_ids)
        chunk_ids = [chunk_id.strip() for chunk_id in chunk_ids if chunk_id.strip()]
        
        if phrase:
            phrase_chunk_map[phrase] = chunk_ids
    
    return phrase_chunk_map

def get_section_content(chunk_id, docs):

   # Step 1: Find the metadata for the given chunk_id
    chunk = next((chunk for chunk in docs if chunk.metadata['chunk_id'] == chunk_id), None)

    if not chunk:
        return "Chunk ID not found."

    cv_id = chunk.metadata['cv_id']
    section_heading = chunk.metadata['section_heading']
    chunk_content = chunk.page_content

    # # Step 2: Load the Chroma VectorStore and get all stored data
    # vectorstore = load_vectorstore()
    # collection = vectorstore._collection  # Access Chroma collection
    # all_docs = collection.get()

    # # Step 3: Gather all chunks from the same cv_id and section_heading
    # section_chunks = [
    #     {'content': doc, 'metadata': meta}
    #     for doc, meta in zip(all_docs['documents'], all_docs['metadatas'])
    #     if meta['cv_id'] == cv_id and meta['section_heading'] == section_heading
    # ]

    # # Step 4: Sort chunks based on numeric part of chunk_id
    # section_chunks_sorted = sorted(
    #     section_chunks,
    #     key=lambda c: int(c['metadata']['chunk_id'].rsplit('_', 1)[-1])
    # )

    # # Step 5: Combine the content of all relevant chunks
    # full_section_text = " ".join(chunk['content'] for chunk in section_chunks_sorted)

    # return full_section_text
    return chunk_content

def attribution_analysis(phrase_chunk_dict,docs):

    for phrase, chunk_ids in phrase_chunk_dict.items():
        print(docs)
        for chunk_id in chunk_ids:
            full_text = get_section_content(chunk_id,docs)
            print(chunk_id)
            print(full_text)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def clean_llm_response(text):

    stripped_text = re.sub(r'\s*\[Chunk ID: [^\]]+\]', '', text)

    return stripped_text

def generate_gemini_response(query):
    context, docs = get_relevant_context(query)
    logger.info(context)
    
    prompt = f"""
    You are an expert assistant reviewing resume data to answer user queries. Each resume has a unique ID and an associated application name. You must respond to the user's query using only the given context chunks.

    For every fact or phrase in your answer, explicitly include:
    - The **application name** mentioned in the chunk (e.g., “ABC”, “XYZ”) as part of the answer.
    - The corresponding **chunk ID** (e.g., [Chunk ID: 101_Experience_0] or [Chunk ID: 101_Experience:_0]) after the phrase or sentence it came from. Do not tweak the Chunk ID in answer.
    - If the answer uses more than one chunk then separate each Chunk ID using comma (e.g. [Chunk ID: 101_Experience_0, 106_Experience:_5])
    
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
    logger.info(answer)

    phrase_chunk_dict = extract_phrase_chunkid_map(answer)
    print(phrase_chunk_dict)
    attribution_analysis(phrase_chunk_dict,docs)

    cleaned_answer = clean_llm_response(answer)
    
    st.session_state.chat_history.append((query, cleaned_answer))

    return cleaned_answer


st.set_page_config(page_title="Resume Chatbot CIBC#1", layout="centered")
st.title("💼 Resume Chatbot")


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


for i, (q, a) in enumerate(st.session_state.chat_history):
    with st.chat_message("user", avatar="👤"):
        st.markdown(q)
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(a)


user_input = st.chat_input("Ask something about the resumes...")

if user_input:
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.spinner("Thinking..."):
        bot_response = generate_gemini_response(user_input)


    
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(bot_response)
