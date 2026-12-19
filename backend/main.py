from fastapi import FastAPI
from pydantic import BaseModel

from src.rag_pipeline import RAGSystem
from src.vector_db import RestaurantVectorDB
from src.data_loader import load_data
from src.config import CSV_PATH, EMBEDDING_MODEL


app = FastAPI(
    title="Kanpur Restaurant RAG API",
    description="Backend API for the Kanpur Restaurant RAG Chatbot",
    version="1.0.0"
)


# -----------------------------
# Initialize RAG system
# -----------------------------

df = load_data(CSV_PATH)

vector_db = RestaurantVectorDB(EMBEDDING_MODEL)
vector_db.build_from_dataframe(df)

rag_system = RAGSystem(vector_db)


# -----------------------------
# Request / Response models
# -----------------------------

class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


# -----------------------------
# API routes
# -----------------------------

@app.get("/")
def home():
    return {
        "message": "Kanpur Restaurant RAG API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    response = rag_system.generate_response(
        request.query
    )

    return {
        "response": response
    }
