import os

os.environ["USER_AGENT"] = "my-langchain-app/1.0"

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ===== URLs =====
urls = [
    "https://birlainstitute.co.in/",
    "https://birlainstitute.co.in/academics/",
    "https://birlainstitute.co.in/campus-life/societies/",
    "https://birlainstitute.co.in/placements/",
    "https://birlainstitute.co.in/departments/cse/?a=faculty",
]

# ===== Load docs =====
docs = []

for url in urls:
    docs.extend(WebBaseLoader(url).load())

print(f"Loaded {len(docs)} docs")

# ===== Split =====
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

splits = splitter.split_documents(docs)

print(f"Created {len(splits)} chunks")

# ===== Embeddings =====
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ===== Create FAISS =====
vectorstore = FAISS.from_documents(splits, embeddings)

# ===== Save =====
vectorstore.save_local("data/faiss_index")

print("✅ FAISS index saved successfully")