import google.generativeai as genai
import logging
import os
import streamlit as st

from dotenv import load_dotenv

from trulens.apps.custom import instrument, TruCustomApp
from trulens.core import TruSession
from feedback import feedbacks
from vector_store import get_relevant_context
from trulens.providers.litellm import LiteLLM


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

session = TruSession()

GOOGLE_API_KEY = st.secrets['GOOGLE_API_KEY']
genai.configure(api_key=GOOGLE_API_KEY)
logger.info('Google API Key: %s', GOOGLE_API_KEY)

model = genai.GenerativeModel('gemini-1.5-flash')


class RAG_from_scratch:

    @instrument
    def retrieve(self, query: str, k: int=10) -> str:
        '''
        Retrieve relevant text from vector store.
        '''
        return get_relevant_context(query, k=k)


    @instrument
    def generate_completion(self, query: str, context: str) -> str:
        '''
        Generate answer from context.
        '''
        context_str = '\n'.join(context)
        prompt = f'''
        You are a helpful assistant answering questions based on resume data.

        Relevant context:
        {context_str}

        Question: {query}

        Answer:'''
        response = model.generate_content(prompt)
        logger.info('Generated response: %s', response.text)
        logger.info(type(response.text))
        
        return response.text


    @instrument
    def query(self, query: str, k: int = 10) -> str:
        '''
        End-to-end RAG: retrieve context then generate a completion.
        '''
        context = self.retrieve(query, k)
        logger.info('Retrieved context: %s', context)

        return self.generate_completion(query, context)


rag = RAG_from_scratch()

tru_rag = TruCustomApp(
    rag,
    app_name='RAG',
    app_version='v1',
    feedbacks=feedbacks,
)
