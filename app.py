import re
import sys
import streamlit as st
import logging
from utils.attribution_analysis import *
from utils.common_questions import common_questions
from utils.RAG import *
import torch

import trulens.dashboard.streamlit as trulens_st
from trulens.core import TruSession
from utils.RAG import *


# Setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
sys.modules['torch.classes'].__path__ = []

session = TruSession()

st.set_page_config(page_title="Resume Chatbot CIBC#1", layout="wide")
st.title("💼 Resume Chatbot")


def highlight_chunk_in_fulltext(full_text, chunk_content):
   
    escaped_chunk = re.escape(chunk_content)
    
    highlighted_text = re.sub(
        escaped_chunk, 
        f"<span style='background-color: #ffff00'>{chunk_content}</span>", 
        full_text, 
        count=1, 
        flags=re.IGNORECASE
    )
    return highlighted_text

def highlight_phrases_in_answer(text, phrases):
    sorted_phrases = sorted(phrases, key=len, reverse=True)

    for phrase in sorted_phrases:
        escaped_phrase = re.escape(phrase)
        text = re.sub(
            escaped_phrase,
            f"<span style='background-color: #ccffcc'>{phrase}</span>",
            text,
            flags=re.IGNORECASE 
        )
    return text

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

for q, a in st.session_state.chat_history:
    with st.chat_message("user", avatar="👤"):
        st.markdown(q)
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(a)
            


if not st.session_state.show_attribution:
    user_input = st.chat_input("Ask something about the resumes...", key="chat_input")

    
    if st.session_state.preset_question:
        user_input = st.session_state.preset_question
        st.session_state.preset_question = ""

    if user_input:
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.spinner("Thinking..."):
            # bot_response, raw_answer, docs_used = generate_gemini_response(user_input)
            with tru_rag as recording:
                bot_response, raw_answer, docs_used = rag.query(user_input)

            record = recording.get()
            st.session_state.record = record


        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(bot_response)

        # Save latest
        st.session_state.latest_interaction = {
            "question": user_input,
            "answer": bot_response,
            "raw_answer": raw_answer,
            "docs_used": docs_used,
        }

       
        st.session_state.chat_history.append((user_input, bot_response))

    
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
        with st.spinner("Generating Attibution..."):
            phrase_chunk_dict = extract_phrase_chunkid_map(st.session_state.latest_interaction["raw_answer"])
        st.subheader("🤖 Bot Answer")
        st.markdown(f"***{st.session_state.latest_interaction['question']}***")

        highlighted_answer = highlight_phrases_in_answer(
            st.session_state.latest_interaction["answer"],
            phrase_chunk_dict.keys()
        )
        st.markdown(highlighted_answer, unsafe_allow_html=True)

    with col2:
        st.subheader("🧩 Attribution Analysis")
        cancel_col1, cancel_col2 = st.columns([10, 1]) 
        with cancel_col2:
            if st.button("❌", key="cancel_button"):
                st.session_state.show_attribution = False
                st.rerun()

        with st.spinner("Generating Attribution..."):
            attribution_analysis_dict = attribution_analysis(
                phrase_chunk_dict, st.session_state.latest_interaction["docs_used"]
            )

            for phrase, contexts in attribution_analysis_dict.items():
                with st.expander(f"📄 {phrase}"):
                    for chunk in contexts:
                        similarity = compute_cosine_similarity(phrase, chunk["chunk_content"])
                        phrase_keywords = get_top_keywords(phrase)
                        chunk_keywords = get_top_keywords(chunk["chunk_content"])

                        st.markdown(f"***Similarity***: {similarity}")
                        st.markdown(f"***Phrase Keywords***: {phrase_keywords}")
                        st.markdown(f"***Chunk Keywords***: {chunk_keywords}")

                        full_text_highlighted = highlight_chunk_in_fulltext(chunk["full_section_text"], chunk["chunk_content"])
                        st.markdown(full_text_highlighted, unsafe_allow_html=True)
                        st.markdown("---")

            with st.expander("See the trace of this record 👀"):
                trulens_st.trulens_trace(record=st.session_state.record)

            trulens_st.trulens_feedback(record=st.session_state.record)

                    
