import streamlit as st
import os
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import CTransformers

# Load env
load_dotenv()

st.title("💬 RAG Chatbot")

# Pinecone setup
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vector_store = PineconeVectorStore(index=index, embedding=embeddings)

# Retriever
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.5},
)

# Local LLM
llm = CTransformers(
    model="models/mistral-7b-instruct.gguf",  # local file
    model_type="mistral",
    local_files_only=True,  
    config={
        "max_new_tokens": 512,
        "temperature": 0.7
    }
)
# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat
for role, msg in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(msg)

# Input
prompt = st.chat_input("Ask your question...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.chat_history.append(("user", prompt))

    # Retrieve context
    docs = retriever.invoke(prompt)
    context = "\n\n".join([d.page_content for d in docs])

    # Prompt
    final_prompt = f"""
Answer the question using the context below.
If you don't know, say you don't know.

Context:
{context}

Question:
{prompt}

Answer:
"""

    # LLM response
    response = llm.invoke(final_prompt)

    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.chat_history.append(("assistant", response))