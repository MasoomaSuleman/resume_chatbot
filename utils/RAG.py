import google.generativeai as genai
import re
from dotenv import load_dotenv
import os
from utils.vector_store import *
from trulens.apps.custom import instrument, TruCustomApp
from trulens.core import TruSession
from utils.trulens_custom import feedbacks
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

genai.configure(api_key=GOOGLE_API_KEY)
gemini = genai.GenerativeModel("gemini-1.5-flash")


class RAG_from_scratch:

    @instrument
    def retrieve(self, query: str, k: int=10):
        '''
        Retrieve relevant text from vector store.
        '''
        return get_relevant_context(query, k=k)
    
    @instrument
    def generate_completion(self, query: str, context: str):
        '''
        Generate answer from context.
        '''
        prompt_contents = {"query": query, "context": context}

        with open('utils/prompt.txt', 'r', encoding='utf-8') as file:
            prompt_txt = file.read()
        prompt = prompt_txt.format(**prompt_contents)
        print(f"prompt: {prompt}")

        response = gemini.generate_content(prompt)
        answer = response.text

        print(f"answer: {answer}")

        cleaned_answer = clean_llm_response(answer)

        return cleaned_answer, answer
    
    @instrument
    def query(self, query: str, k: int = 30):
        '''
        End-to-end RAG: retrieve context then generate a completion.
        '''
        context, docs = self.retrieve(query, k)
        
        cleaned_answer, answer = self.generate_completion(query, context)

        return cleaned_answer, answer, docs, context
        
rag = RAG_from_scratch()

tru_rag = TruCustomApp(
    rag,
    app_name='RAG',
    app_version='v1',
    feedbacks=feedbacks,
)
        
def clean_llm_response(text):

    stripped_text = re.sub(r'\s*\[Chunk ID: [^\]]+\]', '', text)
    cleaned_text =  stripped_text.replace("\n", "\n\n")
    formatted_text = re.sub(r'\s*\*', r'\n\n*', cleaned_text)

    return formatted_text

def get_clarifying_question(query,context):
    prompt_contents = {"query": query, "context": context}

    with open('utils/clarification_prompt.txt', 'r', encoding='utf-8') as file:
        prompt_txt = file.read()
    prompt = prompt_txt.format(**prompt_contents)
    print(f"prompt: {prompt}")
    response = gemini.generate_content(prompt)
    clarification_question = response.text

    print(f"clarification_question: {clarification_question}")

    return clarification_question