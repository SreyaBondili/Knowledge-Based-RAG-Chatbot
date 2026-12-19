from langchain_core.prompts import ChatPromptTemplate

# Prompt Template
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer ONLY using the supplied context.

If multiple chunks contain relevant information,
combine them naturally.

Do not make up facts.

If the answer cannot be found in the context,
reply exactly:

"I don't know based on the provided document."

Never mention things like:
- Based on the context
- According to the document
- The document says
- I found

Just answer directly.

Conversation History:
{history}

Context:
{context}

Question:
{question}

Answer:
""")
