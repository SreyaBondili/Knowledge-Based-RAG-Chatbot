import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever


@st.cache_resource
def load_embeddings():
    """Load and cache the Hugging Face embedding model for converting text into vectors."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def build_retrievers(chunks):
    """
    Builds two retrievers from document chunks:
    one semantic (FAISS) and one keyword-based (BM25).
    """
    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    faiss_retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4  # also return top 4 results
    return faiss_retriever, bm25
