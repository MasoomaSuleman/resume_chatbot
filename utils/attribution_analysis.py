
import re
# from keybert import KeyBERT
from keybert import KeyBERT
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from utils.vector_store import load_vectorstore
from sklearn.feature_extraction.text import TfidfVectorizer

def get_section_content(chunk_id, docs):

    chunk = next((chunk for chunk in docs if chunk.metadata['chunk_id'] == chunk_id), None)

    if not chunk:
        return "Chunk ID not found."

    cv_id = chunk.metadata['cv_id']
    section_heading = chunk.metadata['section_heading']
    chunk_content = chunk.page_content

    vectorstore = load_vectorstore()
    collection = vectorstore._collection
    all_docs = collection.get()
    section_chunks = [
        {'content': doc, 'metadata': meta}
        for doc, meta in zip(all_docs['documents'], all_docs['metadatas'])
        if meta['cv_id'] == cv_id and meta['section_heading'] == section_heading
    ]

    for section in section_chunks:
        print(section)

    section_chunks_sorted = sorted(
        section_chunks,
        key=lambda c: c['metadata']['section_part_number']
    )

    full_section_text = " ".join(chunk['content'] for chunk in section_chunks_sorted)

    return full_section_text, chunk_content


def attribution_analysis(phrase_chunk_dict,docs):
    attribution_analysis_dict = {}
    for phrase, chunk_ids in phrase_chunk_dict.items():
        print(phrase)
        full_text = ""
        for chunk_id in chunk_ids:
            full_section_text, chunk_content = get_section_content(chunk_id,docs)
            if phrase not in attribution_analysis_dict.keys():
                attribution_analysis_dict[phrase] = []
                attribution_analysis_dict[phrase].append({"full_section_text": full_section_text, "chunk_content": chunk_content})
            else:
                attribution_analysis_dict[phrase].append({"full_section_text": full_section_text, "chunk_content": chunk_content})
        
    return attribution_analysis_dict


def extract_phrase_chunkid_map(text):
    pattern = re.compile(r'(.*?)(?:\s*\[Chunk ID: ([^\]]+)\])', re.DOTALL)

    phrase_chunk_map = {}
    
    for match in pattern.finditer(text):
        phrase = match.group(1).strip()
        phrase = re.sub(r'^\.', '', phrase).strip()
        raw_ids = match.group(2)

        chunk_ids = re.split(r',', raw_ids)
        chunk_ids = [chunk_id.strip() for chunk_id in chunk_ids if chunk_id.strip()]
        
        if phrase:
            phrase_chunk_map[phrase] = chunk_ids
    
    return phrase_chunk_map  



def compute_cosine_similarity(phrase, chunk_content):
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    phrase_embedding = embedder.embed_query(phrase)
    chunk_embedding = embedder.embed_query(chunk_content)

    # Compute cosine similarity
    phrase_embedding /= np.linalg.norm(phrase_embedding)
    chunk_embedding /= np.linalg.norm(chunk_embedding)

    similarity_score = np.dot(phrase_embedding, chunk_embedding)


    
    return similarity_score

def get_top_keywords(text, top_n=5):
    # vectorizer = TfidfVectorizer()
    # tfidf_matrix = vectorizer.fit_transform([text])
    
    # feature_names = np.array(vectorizer.get_feature_names_out())
    # tfidf_scores = tfidf_matrix.toarray()[0]
    
    # # Get indices of top scores
    # top_indices = tfidf_scores.argsort()[::-1][:top_n]
    
    # top_keywords = feature_names[top_indices]
    # return top_keywords.tolist()

    kw_model = KeyBERT('all-MiniLM-L6-v2')

    keywords = kw_model.extract_keywords(text, top_n=5)

    return keywords