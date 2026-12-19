import os
import tempfile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


def load_and_chunk_pdfs(uploaded_files, chunk_size=500, chunk_overlap=50):
    """
    Loads text content from uploaded Streamlit PDF files and splits it
    into overlapping document chunks.
    """
    documents = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:
            tmp.write(uploaded_file.read())
            loader = PyPDFLoader(tmp.name)
            documents.extend(loader.load())
        os.remove(tmp.name)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)
