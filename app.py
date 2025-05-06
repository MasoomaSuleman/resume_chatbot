import base64
import logging
import re
import sys
import streamlit as st
import logging
from utils.attribution_analysis import *
from utils.common_questions import common_questions
from utils.RAG import *
import torch
import asyncio
import trulens.dashboard.streamlit as trulens_st
from trulens.core import TruSession
from utils.RAG import *
from utils.trulens_custom import *

# Import custom utility functions
from utils.attribution_analysis import (
    attribution_analysis,
    compute_cosine_similarity,
    extract_phrase_chunkid_map,
    get_top_keywords,
)
from utils.common_questions import common_questions
from utils.RAG import rag, tru_rag
from utils.vector_store import calculate_optimal_k

# --- Setup and Configuration ---
# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Workaround for torch compatibility
sys.modules["torch.classes"].__path__ = []

# Initialize TruLens session for monitoring
session = TruSession()


def get_base64_image(image_path):
    """
    Converts an image file to base64 encoded string for HTML embedding.

    Args:
        image_path (str): Path to the image file

    Returns:
        str: Base64 encoded image string
    """
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


# Load and encode logo for the UI
logo_path = "images/cibc_logo.png"  # Adjust path as needed
logo_base64 = get_base64_image(logo_path)

# Configure Streamlit page settings
st.set_page_config(page_title="💼 CIBC#1 ExplainIT HR", layout="wide")

# Create page header with logo
st.markdown(
    f"""
    <div style='display: flex; justify-content: space-between; align-items: center;'>
        <h1 style='color:#4A90E2; margin: 0;'>💼 ExplainIT HR</h1>
        <img src='data:image/png;base64,{logo_base64}' height='80'/>
    </div>
    """,
    unsafe_allow_html=True,
)

# Add horizontal divider
st.markdown("<hr style='border: 1px solid #e0e0e0;'>", unsafe_allow_html=True)


# --- Utility Functions ---
def highlight_chunk_in_fulltext(full_text, chunk_content):
    """
    Highlights a specific chunk of text within the full text.

    Args:
        full_text (str): The complete text content
        chunk_content (str): The specific portion to highlight

    Returns:
        str: HTML formatted text with highlighted chunk
    """
    escaped_chunk = re.escape(chunk_content)
    highlighted_text = re.sub(
        escaped_chunk,
        f"<div style='background-color: #ffff00; padding: 0.2em; border-radius: 5px;'>{chunk_content}</div>",
        full_text,
        count=1,
        flags=re.IGNORECASE,
    )
    return highlighted_text


def highlight_phrases_in_answer(text, phrases):
    """
    Highlights multiple phrases in the given text.

    Args:
        text (str): The text content to process
        phrases (list): List of phrases to highlight

    Returns:
        str: HTML formatted text with highlighted phrases
    """
    # Sort phrases by length to handle nested phrases correctly
    sorted_phrases = sorted(phrases, key=len, reverse=True)
    for phrase in sorted_phrases:
        escaped_phrase = re.escape(phrase)
        text = re.sub(
            escaped_phrase,
            f"<span style='background-color: #d4edda; padding: 0.2em; border-radius: 5px;'>{phrase}</span>",
            text,
            flags=re.IGNORECASE,
        )
    return text


# --- Session State Initialization ---
# Initialize chat history if not present
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Track preset questions
if "preset_question" not in st.session_state:
    st.session_state.preset_question = ""

# Control attribution display state
if "show_attribution" not in st.session_state:
    st.session_state.show_attribution = False

# Store details of the latest interaction
if "latest_interaction" not in st.session_state:
    st.session_state.latest_interaction = {"question": "", "answer": "", "raw_answer": "", "docs_used": None}

if "needs_clarification" not in st.session_state:
    st.session_state.needs_clarification = {"is_needed": False, "for_query": ""}
# Sidebar for FAQs
with st.sidebar:
    st.markdown("### 💬 Try Asking:")
    for question in common_questions:
        if st.button(f"💡 {question}", key=f"preset_{question}"):
            st.session_state.preset_question = question

# --- Display Chat History ---
for q, a in st.session_state.chat_history:
    with st.chat_message("user", avatar="👤"):
        st.markdown(
            f"<div style='background-color:#f0f0f5; padding:10px; border-radius:10px'>{q}</div>",
            unsafe_allow_html=True,
        )
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(
            f"<div style='background-color:#e8f4fd; padding:10px; border-radius:10px'>{a}</div>",
            unsafe_allow_html=True,
        )

# --- Main Chat Interface ---
if not st.session_state.show_attribution:
    # Get user input
    user_input = st.chat_input("Ask something about the resumes...")

    # Handle preset questions
    if st.session_state.preset_question:
        user_input = st.session_state.preset_question
        st.session_state.preset_question = ""

    if user_input:
        # Display user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(
                f"<div style='background-color:#f0f0f5; padding:10px; border-radius:10px'>{user_input}</div>",
                unsafe_allow_html=True,
            )

        # Add the searching message here
        with st.chat_message("assistant", avatar="🤖"):
            k = calculate_optimal_k(user_input)  # Get the dynamic K value
            st.markdown(f"*Searching across {k} relevant contexts...*")

        # Generate bot response
        with st.spinner("🤔 Thinking..."):
            if st.session_state.needs_clarification['is_needed']:
                user_input = st.session_state.needs_clarification['for_query'] + " "+ user_input
            with tru_rag as recording:
                bot_response, raw_answer, docs_used, retrieved_context = rag.query(user_input)
            record = recording.get()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                needs_clarification = loop.run_until_complete(
                    check_clarification_needed(record)
                )
            finally:
                loop.close()
            st.session_state.record = record

            if needs_clarification:
                st.session_state.needs_clarification['for_query'] = user_input
                st.session_state.needs_clarification['is_needed'] = True
                clarification_question = get_clarifying_question(user_input,retrieved_context)
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(f"<div style='background-color:#e8f4fd; padding:10px; border-radius:10px'>{clarification_question}</div>", unsafe_allow_html=True)
                st.session_state.chat_history.append((user_input, clarification_question))
            else:
                st.session_state.needs_clarification['is_needed'] = False
                st.session_state.needs_clarification['for_query'] = ""     
                   
        if not st.session_state.needs_clarification['is_needed']:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(f"<div style='background-color:#e8f4fd; padding:10px; border-radius:10px'>{bot_response}</div>", unsafe_allow_html=True)

            st.session_state.latest_interaction = {
                "question": user_input,
                "answer": bot_response,
                "raw_answer": raw_answer,
                "docs_used": docs_used,
            }
            st.session_state.chat_history.append((user_input, bot_response))

# --- Attribution Analysis Button ---
if st.session_state.chat_history:
    st.markdown("<hr>", unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col2:
        if st.button("🧩 Evaluate Latest Answer"):
            st.session_state.show_attribution = True

# --- Attribution Analysis View ---
if st.session_state.show_attribution:
    st.markdown("---")

    # Display TruLens evaluation metrics
    with st.expander("🔍 Trulens Evaluation:"):
        print(st.session_state.record)
        trulens_st.trulens_feedback(record=st.session_state.record)

    col1, col2 = st.columns([1, 2])

    with col1:
        # Display the original bot answer
        st.markdown("### 🤖 Bot Answer")
        st.markdown(f"**Question**: {st.session_state.latest_interaction['question']}")
        with st.spinner("Highlighting answer..."):
            # Extract phrases and their source chunks
            phrase_chunk_dict = extract_phrase_chunkid_map(
                st.session_state.latest_interaction["raw_answer"]
            )
        # Highlight key phrases in the answer
        highlighted_answer = highlight_phrases_in_answer(
            st.session_state.latest_interaction["answer"], phrase_chunk_dict.keys()
        )
        st.markdown(highlighted_answer, unsafe_allow_html=True)

    with col2:
        # Display detailed attribution analysis
        st.markdown("### 🧩 Attribution Analysis")
        cancel_col1, cancel_col2 = st.columns([10, 1])
        with cancel_col2:
            if st.button("❌", key="cancel_button"):
                st.session_state.show_attribution = False
                st.rerun()

        # Perform attribution analysis
        with st.spinner("Analyzing context..."):
            attribution_analysis_dict = attribution_analysis(
                phrase_chunk_dict, st.session_state.latest_interaction["docs_used"]
            )

            # Display analysis for each phrase
            for phrase, contexts in attribution_analysis_dict.items():
                with st.expander(f"📄 {phrase}"):
                    for chunk in contexts:
                        # Calculate similarity metrics
                        similarity = compute_cosine_similarity(
                            phrase, chunk["chunk_content"]
                        )
                        phrase_keywords = get_top_keywords(phrase)
                        chunk_keywords = get_top_keywords(chunk["chunk_content"])

                        # Display metrics
                        st.markdown(f"**🔗 Similarity**: `{similarity:.2f}`")
                        st.markdown(f"**🗝️ Phrase Keywords**: `{phrase_keywords}`")
                        st.markdown(f"**📌 Chunk Keywords**: `{chunk_keywords}`")

                        st.markdown(f"**Section: {chunk['section_heading']}**")
                        full_text_highlighted = highlight_chunk_in_fulltext(chunk["full_section_text"], chunk["chunk_content"])
                        # Display highlighted source text
                        full_text_highlighted = highlight_chunk_in_fulltext(
                            chunk["full_section_text"], chunk["chunk_content"]
                        )
                        st.markdown(full_text_highlighted.replace("\n","\n\n"), unsafe_allow_html=True)
                        st.markdown("---")

    
