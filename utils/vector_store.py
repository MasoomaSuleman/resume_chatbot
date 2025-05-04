from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="./vectorstore/chroma_resume_db_v4", embedding_function=embeddings)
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