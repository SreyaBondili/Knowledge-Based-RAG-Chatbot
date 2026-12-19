import re

# Regex patterns to detect answer format instructions from the user's query
FORMAT_INSTRUCTION_PATTERNS = [
    r"\bin \d+\s*(lines?|words?|sentences?|points?)\b",
    r"\bin (one|two|three|four|five|a few|short)\s*(lines?|words?|sentences?|points?)\b",
    r"\b(briefly|concisely|in short|in brief|in detail)\b",
]

STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "on", "to",
    "and", "define", "definition", "explain", "describe", "tell",
    "me", "about", "give", "for", "please", "with", "list",
    "line", "lines", "word", "words", "short", "brief", "briefly"
}


def clean_query_for_retrieval(question: str):
    """
    Removes formatting/length instructions from the user's question so the
    retriever searches based on the actual CONTENT being asked about, not
    incidental phrasing like "explain in 2 lines".
    """
    cleaned = question
    for pattern in FORMAT_INSTRUCTION_PATTERNS:
        cleaned = re.sub(
            pattern,
            "",
            cleaned,
            flags=re.IGNORECASE
        )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else question


def keyword_overlap_score(text, keywords):
    """
    Counts how many of the query's meaningful keywords appear in a given
    chunk of text. Used to re-rank retrieved chunks so the most keyword-
    relevant ones are prioritized.
    """
    text_words = set(
        re.findall(
            r"[a-zA-Z]+",
            text.lower()
        )
    )
    return len(text_words & keywords)  # set intersection size


def hybrid_retrieve(question, faiss_retriever, bm25_retriever):
    """
    The core retrieval function. Takes the user's question PLUS the two
    retriever objects (passed in explicitly rather than pulled from
    st.session_state), and returns a single combined
    string of the most relevant document chunks.

    IMPORTANT: faiss_retriever and bm25_retriever are passed in as
    ARGUMENTS instead of being read from st.session_state inside this
    function. This is because LangChain's LCEL chain runs this function
    in a background thread (via RunnablePassthrough.assign), and
    Streamlit's st.session_state is only accessible from the main
    script-run thread. Reading session_state from a worker thread throws
    an AttributeError, even though the value clearly exists. Passing the
    retrievers in as plain Python arguments sidesteps that entirely.
    """
    search_query = clean_query_for_retrieval(question)
    faiss_results = faiss_retriever.invoke(search_query)
    bm25_results = bm25_retriever.invoke(search_query)
    results = []
    seen = set()
    for doc in faiss_results + bm25_results:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            results.append(doc)

    # Extract meaningful keywords from the query (excluding stopwords)
    keywords = set(
        re.findall(
            r"[a-zA-Z]+",
            search_query.lower()
        )
    ) - STOPWORDS

    if keywords:
        results.sort(
            key=lambda d:
            keyword_overlap_score(
                d.page_content,
                keywords
            ),
            reverse=True
        )
    results = results[:6]
    return "\n\n".join(
        doc.page_content
        for doc in results
    )
