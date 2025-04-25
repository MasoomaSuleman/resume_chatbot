import pandas as pd
import codecs
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.docstore.document import Document
import google.generativeai as genai


GEMINI_API_KEY = "AIzaSyDn1fk7-dbl1a9SzJPZYTGcM8ws8myDbvM"
genai.configure(api_key=GEMINI_API_KEY)


embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
df = pd.read_csv("extracted_resume_50_formatted.csv")
from transformers import AutoTokenizer

# Load tokenizer for all-MiniLM-L6-v2
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

# Your input string
text = df['Experience'][0]

# Tokenize and get number of tokens
tokens = tokenizer.tokenize(text)
print(f"Tokens: {tokens}")
print(f"Number of tokens: {len(tokens)}")
# def preprocess():

#     CSV_PATH = "resume_dataset.csv"  # Path to the CSV file with resume metadata (this is the one with 1219 resumes; and yes, we work with this one!)

#     # Load CSV data for metadata
#     try:
#         resume_df = pd.read_csv(CSV_PATH)
#         print(f"Loaded metadata for {len(resume_df)} resumes")
#     except Exception as e:
#         print(f"Warning: Could not load CSV file. Will proceed without metadata: {e}")
#         resume_df = None


#     def corrector(text):
#         escaped_str = text[2:-1]
#         decoded_str, _ = codecs.escape_decode(escaped_str.encode('latin-1'))
#         return decoded_str.decode('utf-8')


#     resume_df["Resume"] = [corrector(text) for text in resume_df["Resume"].values]

#     resume_df.to_csv("cleaned_resume.csv")

# preprocess()

# def create_vectorstore():
#     resume_df = preprocess()
#     docs = [
#         Document(
#             page_content=row["Resume"],
#             metadata={"id": str(idx)}
#         )
#         for idx, row in resume_df.iterrows()
#     ]
#     # Persistent DB 
#     vectorstore = Chroma.from_documents(
#         documents=docs,
#         embedding=embedder,
#         persist_directory="./chroma_langchain_db"
#     )

    

# # create_vectorstore()

# def retriever(top_k):
#     vectorstore = Chroma(
#         persist_directory="./chroma_langchain_db",  
#         embedding_function=embedder
#     )
#     results = vectorstore.similarity_search("Find resumes with computer vision experience", k=top_k)
#     print(results)
# # retriever(top_k=10)

# def RAG_chatbot():
#     vectorstore = Chroma(
#         persist_directory="./chroma_langchain_db",  
#         embedding_function=embedder
#     )
#     retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
#     model = genai.GenerativeModel("gemini-1.5-flash")

#     query = "Rank the candidates for a data science position?"

#     docs = retriever.invoke(query)
#     context = "\n\n".join(doc.page_content for doc in docs)

#     response = model.generate_content(f"""
#     You are an expert recruiter. Use the resumes below to answer the question.

#     Resumes:
#     {context}

#     Question: {query}
#     """)

#     print("Gemini:", response.text)

# RAG_chatbot()
