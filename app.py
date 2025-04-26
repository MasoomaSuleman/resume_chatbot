import re
import streamlit as st
import logging
from utils.common_questions import common_questions
from utils.utils import *

# Setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Resume Chatbot CIBC#1", layout="wide")
st.title("💼 Resume Chatbot")


def highlight_chunk_in_text(full_text, chunk_content):
   
    escaped_chunk = re.escape(chunk_content)
    
    highlighted_text = re.sub(
        escaped_chunk, 
        f"<span style='background-color: #ffff00'>{chunk_content}</span>", 
        full_text, 
        count=1, 
        flags=re.IGNORECASE
    )
    return highlighted_text

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "preset_question" not in st.session_state:
    st.session_state.preset_question = ""

if "show_attribution" not in st.session_state:
    st.session_state.show_attribution = False

if "latest_interaction" not in st.session_state:
    st.session_state.latest_interaction = {"question": "", "answer": "", "raw_answer": "", "docs_used": None}

# Display common questions
with st.expander("💬 Common Questions You Can Ask"):
    for question in common_questions:
        if st.button(question, key=f"preset_{question}"):
            st.session_state.preset_question = question


if not st.session_state.show_attribution:
    user_input = st.chat_input("Ask something about the resumes...", key="chat_input")

    
    if st.session_state.preset_question:
        user_input = st.session_state.preset_question
        st.session_state.preset_question = ""

    if user_input:
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.spinner("Thinking..."):
            bot_response, raw_answer, docs_used = generate_gemini_response(user_input)

        # Save latest
        st.session_state.latest_interaction = {
            "question": user_input,
            "answer": bot_response,
            "raw_answer": raw_answer,
            "docs_used": docs_used,
        }

       
        st.session_state.chat_history.append((user_input, bot_response))

# Display Chat History
if not st.session_state.show_attribution:
    for q, a in st.session_state.chat_history:
        with st.chat_message("user", avatar="👤"):
            st.markdown(q)
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(a)
            
    
    if st.session_state.chat_history:
        col1, col2 = st.columns([3, 1])  

        with col2:
            if st.button("🧩 Attribution Analysis for Latest Answer"):
                st.session_state.show_attribution = True

# Attribution Analysis View
if st.session_state.show_attribution:
    st.markdown("---")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("🤖 Bot Answer")
        st.markdown(st.session_state.latest_interaction["answer"])

    with col2:
        st.subheader("🧩 Attribution Analysis")

        cancel_col1, cancel_col2 = st.columns([10, 1]) 
        with cancel_col2:
            if st.button("❌", key="cancel_button"):
                st.session_state.show_attribution = False
                st.rerun()

        with st.spinner("Generating Attribution..."):
            phrase_chunk_dict = extract_phrase_chunkid_map(st.session_state.latest_interaction["raw_answer"])
            attribution_analysis_dict = attribution_analysis(
                phrase_chunk_dict, st.session_state.latest_interaction["docs_used"]
            )

            for phrase, contexts in attribution_analysis_dict.items():
                with st.expander(f"📄 {phrase}"):
                    for chunk in contexts:
                        similarity = compute_cosine_similarity(phrase, chunk["chunk_content"])
                        phrase_keywords = get_top_keywords(phrase)
                        chunk_keywords = get_top_keywords(chunk["chunk_content"])

                        st.markdown(f"***Cosine Similarity***: {similarity}")
                        st.markdown(f"***Phrase Keywords***: {phrase_keywords}")
                        st.markdown(f"***Chunk Keywords***: {chunk_keywords}")

                        full_text_highlighted = highlight_chunk_in_text(chunk["full_section_text"], chunk["chunk_content"])
                        st.markdown(full_text_highlighted, unsafe_allow_html=True)
                        st.markdown("---")

                    
