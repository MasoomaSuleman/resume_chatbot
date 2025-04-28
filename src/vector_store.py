import logging

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PERSIST_DIRECTORY = './chroma_langchain_db'


def load_vectorstore() -> Chroma:
    '''
    Lazy-initialize and cache a single Chroma vectorstore instance.
    Subsequent calls return the same object.
    '''
 
    logger.info('Initializing Chroma vectorstore at %s', PERSIST_DIRECTORY)
    embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    
    return vectorstore


def get_relevant_context(query: str, k: int=10) -> str:
    '''
    Retrieve the top-k most similar documents to `query`
    from the vectorstore and concatenate them.
    '''
    retriever = load_vectorstore().as_retriever(search_kwargs={'k': k})
    docs = retriever.invoke(query)
    context = '\n'.join([doc.page_content for doc in docs])
    logger.info('Retrieved %d docs for context.', len(docs))
    
    return context
