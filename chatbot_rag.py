# =========================
# Imports
# =========================
import streamlit as st
import os
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import CTransformers

llm = CTransformers(
    model="models/mistral-7b-instruct.gguf",
    model_type="mistral",
    config={
        "max_new_tokens": 512,
        "temperature": 0.7
    }
)

# =========================
# Load env
# =========================
load_dotenv()

st.title("💬 RAG Chatbot (Local LLM)")

# =========================
# Pinecone setup
# =========================
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")
index = pc.Index(index_name)

# =========================
# Embeddings (same as ingestion)
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

# =========================
# Retriever
# =========================
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.5},
)

# =========================
# Local LLM (llama.cpp)
# =========================
llm = LlamaCpp(
    model_path="models/mistral-7b-instruct.gguf",  # 🔁 change path if needed
    temperature=0.7,
    max_tokens=512,
    n_ctx=2048,
    n_threads=4,
    verbose=False,
)

# =========================
# Chat history
# =========================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =========================
# Display previous messages
# =========================
for role, message in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(message)

# =========================
# User input
# =========================
prompt = st.chat_input("Ask something...")

if prompt:

    # show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.chat_history.append(("user", prompt))

    # =========================
    # Retrieval
    # =========================
    docs = retriever.invoke(prompt)

    context = "\n\n".join([doc.page_content for doc in docs])

    # =========================
    # Prompt for LLM
    # =========================
    final_prompt = f"""
You are a helpful assistant.

Use the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{prompt}

Answer:
"""

    # =========================
    # LLM response
    # =========================
    response = llm.invoke(final_prompt)

    # show assistant message
    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.chat_history.append(("assistant", response))