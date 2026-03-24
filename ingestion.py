# =========================
# Imports
# =========================
import os
import time
from dotenv import load_dotenv

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# =========================
# Load environment variables
# =========================
load_dotenv()

# =========================
# Initialize Pinecone
# =========================
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "sample-index"

# =========================
# Create index if not exists
# =========================
existing_indexes = [idx["name"] for idx in pc.list_indexes()]

if index_name not in existing_indexes:
    pc.create_index(
        name=index_name,
        dimension=384,  # ✅ FIXED for HuggingFace embeddings
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    print("⏳ Creating index...")
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

    print("✅ Index ready")

# =========================
# Connect to index
# =========================
index = pc.Index(index_name)

# =========================
# Embeddings (FREE)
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
# Load Documents from Folder
# =========================
loader = DirectoryLoader(
    path="documents",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)

documents = loader.load()
print(f"📄 Loaded {len(documents)} raw documents")

# =========================
# Split Documents (IMPORTANT)
# =========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

documents = text_splitter.split_documents(documents)
print(f"✂️ Split into {len(documents)} chunks")

# =========================
# Generate IDs
# =========================
ids = [f"id{i+1}" for i in range(len(documents))]

# =========================
# Upload to Pinecone
# =========================
print("📤 Uploading to Pinecone...")
vector_store.add_documents(documents=documents, ids=ids)

print("✅ Ingestion complete!")