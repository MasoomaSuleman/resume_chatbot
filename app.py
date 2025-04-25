import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import google.generativeai as genai
import logging
import sys
import torch

# Workaround for Streamlit's issue with torch.classes
sys.modules['torch.classes'].__path__ = []
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



GOOGLE_API_KEY = "AIzaSyDn1fk7-dbl1a9SzJPZYTGcM8ws8myDbvM"
genai.configure(api_key=GOOGLE_API_KEY)


gemini = genai.GenerativeModel("gemini-1.5-flash")


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="./chroma_langchain_db", embedding_function=embeddings)
    return vectorstore


def get_relevant_context(query, k=10):
    retriever = load_vectorstore().as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    return "\n".join([doc.page_content for doc in docs])


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def generate_gemini_response(query):
    context = get_relevant_context(query)
    logger.info(context)
    
    history = "\n".join([f"User: {q}\nBot: {a}" for q, a in st.session_state.chat_history])
    
    prompt = f"""
    You are a helpful assistant answering questions based on resume data.

    Here is the past conversation:
    {history}

    Relevant resume context:
    {context}

    Current question: {query}

    Answer:"""
    
    response = gemini.generate_content(prompt)
    answer = response.text

    
    st.session_state.chat_history.append((query, answer))

    return answer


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
