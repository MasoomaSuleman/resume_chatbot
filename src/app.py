import streamlit as st
import trulens.dashboard.streamlit as trulens_st
from trulens.core import TruSession
from base import rag, tru_rag
import os
import google.generativeai as genai
import logging




import nltk, ssl
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('punkt', quiet=True)

session = TruSession()
genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Resume Chatbot CIBC#1", layout="centered")
st.title("💼 Resume Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for i, (q, a) in enumerate(st.session_state.chat_history):
    with st.chat_message("user", avatar="👤"):
        st.markdown(q)
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(a)

def generate_response(user_input):
    
    with tru_rag as recording:
        response = rag.query(user_input)
        logger.info(response)

    record = recording.get()
    logger.info(record)
    
    return record, response

with st.form("my_form"):
    text = st.text_area(
        "Enter text:", "When was the University of Washington founded?"
    )
    submitted = st.form_submit_button("Submit")
    if submitted:
        record, response = generate_response(text)
        st.info(response)

if submitted:
    with st.expander("See the trace of this record 👀"):
        trulens_st.trulens_trace(record=record)

    trulens_st.trulens_feedback(record=record)

user_input = st.chat_input("Ask something about the resumes...")

# if user_input:
    
#     with st.chat_message("user", avatar="👤"):
#         st.markdown(user_input)

#     with st.spinner("Thinking..."):
#         record, bot_response = generate_response(user_input)

    
#     with st.chat_message("assistant", avatar="🤖"):
#         st.markdown(bot_response)

#     # if submitted:
#     #     with st.expander("See the trace of this record 👀"):
#     #         trulens_st.trulens_trace(record=record)

#     #     trulens_st.trulens_feedback(record=record)


