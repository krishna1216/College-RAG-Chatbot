from fastapi import FastAPI
from pydantic import BaseModel

from app.rag.pipeline import chat
from app.rag.conversational_chain import build_conversational_chain
from app.vectorstore.db import load_vectorstore

from langchain_community.embeddings import HuggingFaceEmbeddings

app = FastAPI(title="College RAG Chatbot API")

# ===== Load embeddings + vectorstore once =====
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = load_vectorstore("data/faiss_index", embeddings)
conversation_chain = build_conversational_chain(vectorstore)


# ===== Request schema =====
class ChatRequest(BaseModel):
    query: str


# ===== Routes =====
@app.get("/")
def home():
    return {"message": "RAG Chatbot API is running 🚀"}


@app.post("/chat")
def chat_api(req: ChatRequest):

    try:

        response = conversation_chain.invoke(
            {
                "input": req.query
            },

            config={
                "configurable": {
                    "session_id": "user123"
                }
            }
        )

        return {
            "answer": response["answer"]
        }

    except Exception as e:
        return {
            "error": str(e)
        }