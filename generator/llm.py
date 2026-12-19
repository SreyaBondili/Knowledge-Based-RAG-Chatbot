import re
import streamlit as st
from langchain_groq import ChatGroq

# Remove filler sentences from model output
FILLER_PATTERNS = [
    r"^based on the (provided |given |supplied )?(context|document)s?,?\s*",
    r"^according to the (provided |given |supplied )?(context|document)s?,?\s*",
    r"^the (provided |given |supplied )?(context|document)\s*(states|says|mentions|shows)\s*",
    r"^i found\s*",
    r"^the answer is:?\s*"
]


@st.cache_resource
def load_llm():
    """Load and cache the Llama LLM through Groq for generating answers."""
    return ChatGroq(
        model="openai/gpt-oss-20b"
    )


def clean_answer(text):
    """
    Repeatedly strips any leading filler phrase from the model's answer
    until none of the FILLER_PATTERNS match anymore (handles cases where
    multiple filler phrases are stacked at the start, e.g.
    "Based on the context, I found that..."), then capitalizes the first
    letter of whatever remains.
    """
    cleaned = text.strip()
    changed = True
    while changed:
        changed = False
        for pattern in FILLER_PATTERNS:
            new_cleaned = re.sub(
                pattern,
                "",
                cleaned,
                flags=re.IGNORECASE
            ).strip()

            if new_cleaned != cleaned:
                cleaned = new_cleaned
                changed = True

    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned
