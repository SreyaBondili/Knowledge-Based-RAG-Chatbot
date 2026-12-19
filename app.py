import streamlit as st
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from generator import clean_answer, load_llm, prompt
from retriever import build_retrievers, hybrid_retrieve, load_and_chunk_pdfs
from retriever.chunker import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKING_STRATEGY

# Loads variables from your .env file (e.g. GROQ_API_KEY) into the environment
load_dotenv()

# Session State Initialization
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "faiss" not in st.session_state:
    st.session_state.faiss = None
if "bm25" not in st.session_state:
    st.session_state.bm25 = None
if "current_files" not in st.session_state:
    st.session_state.current_files = None
if "chunking_config" not in st.session_state:
    st.session_state.chunking_config = None

st.set_page_config(
    page_title="Knowledge-Based RAG Chatbot",
    page_icon="📚",
    layout="wide"
)
st.title("📚 Knowledge-Based RAG Chatbot")

# Read each stored message from chat history and display it in the chat window
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input(
    "Ask anything about your document..."
)

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF(s)",
    type="pdf",
    accept_multiple_files=True
)


# PDF Processing Pipeline
def process_uploaded_files(files):
    chunks = load_and_chunk_pdfs(files)
    return build_retrievers(chunks)


# Trigger Processing When Files Are Uploaded or Chunking Config Changes
current_chunking_config = (CHUNKING_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP)
if uploaded_files:
    uploaded_names = tuple(file.name for file in uploaded_files)
    if (
        st.session_state.faiss is None
        or st.session_state.current_files != uploaded_names
        or st.session_state.chunking_config != current_chunking_config
    ):
        with st.spinner("Processing PDFs..."):
            faiss, bm25 = process_uploaded_files(uploaded_files)
            st.session_state.faiss = faiss
            st.session_state.bm25 = bm25
            st.session_state.current_files = uploaded_names
            st.session_state.chunking_config = current_chunking_config
            st.session_state.chat_history = []
        st.sidebar.success("Documents processed successfully!")

# Load the LLM (once, cached, safe at global scope)
llm = load_llm()

# Chat Handling
if question:
    if st.session_state.faiss is None:
        st.warning("Please upload at least one PDF.")
        st.stop()
    faiss_retriever = st.session_state.faiss
    bm25_retriever = st.session_state.bm25
    chat_history = "\n".join(
        f"{msg['role']}: {msg['content']}"
        for msg in st.session_state.chat_history
    )

    # Store user's query in session state to maintain chat history
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()  # a UI slot we can repeatedly overwrite
        answer = ""
        retrieval_chain = RunnablePassthrough.assign(
            context=RunnableLambda(
                lambda x: hybrid_retrieve(x["question"], faiss_retriever, bm25_retriever)
            )
        )

        # LCEL (LangChain Expression Language) pipeline: retrieval -> prompt -> LLM
        chain = retrieval_chain | prompt | llm

        response = chain.stream(
            {
                "history": chat_history,
                "question": question
            }
        )

        # Chat Streaming
        for chunk in response:
            if chunk.content:
                answer += chunk.content

                placeholder.markdown(answer + "▌")
        answer = clean_answer(answer)
        placeholder.markdown(answer)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    st.divider()
