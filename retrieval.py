# =========================
# Imports
# =========================
import os
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

# =========================
# Load environment variables
# =========================
load_dotenv()

# =========================
# Initialize Pinecone
# =========================
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "sample-index"
index = pc.Index(index_name)

# =========================
# Embeddings (MUST match ingestion)
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# =========================
# Vector Store
# =========================
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

# =========================
# Retriever Setup
# =========================
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.6
    }
)

# =========================
# Query
# =========================
query = "what did you have for breakfast?"
results = retriever.invoke(query)

# =========================
# Output Results
# =========================
print("\n🔍 RESULTS:\n")

if not results:
    print("No relevant documents found.")
else:
    for i, res in enumerate(results, 1):
        print(f"{i}. {res.page_content}")
        print(f"   📌 Source: {res.metadata}")
        print("-" * 50)