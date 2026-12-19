import os
import tempfile
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

CHUNKING_STRATEGY = "word"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 20


def split_text_by_words(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """
    Splits a string into overlapping word-based chunks.
    Preserves the last chunk and avoids creating redundant trailing chunks
    when the end of the text is reached.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = chunk_size - chunk_overlap
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks


def load_and_chunk_pdfs(uploaded_files, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """
    Loads text content from uploaded Streamlit PDF files and splits each page
    into overlapping word-based Document chunks while preserving metadata.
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

    chunks = []
    for doc in documents:
        word_chunks = split_text_by_words(
            doc.page_content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        for chunk_text in word_chunks:
            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=doc.metadata.copy()
                )
            )
    return chunks
