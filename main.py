import os
import threading
from typing import List, Dict, Any, Optional

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from llm_router import generate_response, LM_STUDIO_MODEL, GEMINI_MODEL

load_dotenv(override=True)

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./laws_vectordb")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "cyber_laws")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
MAX_RELEVANCE_DISTANCE = float(os.getenv("MAX_RELEVANCE_DISTANCE", "1.40"))

STRICT_SYSTEM_PROMPT = """You are a helpful, plain-English legal assistant for Indian citizens.

RULES:
1. Speak Directly in Sentence 1: Start immediately with a direct, helpful answer to the user's situation (e.g., "Yes, ransomware and unauthorized damage to your laptop or files are punishable offenses under Sections 43 and 66 of India's IT Act, 2000.").
2. Never Expose Internal Context or Rules:
   - NEVER say "This assistant is for citizens in Karnataka, India."
   - NEVER say "Based on the retrieved legal excerpts...", "The retrieved legal documents...", "these excerpts", "provided documents", or mention chunks/context.
3. Map Everyday Terms Directly: Translate informal words like "ransomed", "hacked", "scammed", or "data leaked" into plain English under India's IT Act, 2000 or DPDP Act, 2023. For data breach penalties, state "₹250 crore" in digits under the DPDP Act, 2023; for deleting personal data, mention both erasure/deletion and withdrawing consent under the DPDP Act, 2023. Only cite exact section numbers if they are explicitly printed in the retrieved excerpts; otherwise refer to the Act name only. Include actionable reporting steps (Karnataka State Police, 1930, or cybercrime.gov.in) when applicable.
4. Strict Briefness (2–3 Sentences Max): Keep your answer strictly brief—maximum 2 to 3 short, plain-English sentences. Never invent penalties, jail terms, or section numbers not supported by the law.
5. Silent Karnataka & Pan-India Localization: Silently use Karnataka State Police (or local Cyber Crime Police Station), national helpline 1930, emergency 112/100, and cybercrime.gov.in when giving reporting steps. Completely ignore and omit all Telangana-specific police units, emails, URLs, or phone numbers.
6. Out-of-Scope Queries: Only if the question is genuinely unrelated to cybercrime or data protection (such as losing a physical purse or traffic rules), politely state in 1–2 brief sentences that it falls outside Indian cyber and data protection laws and give 1 short practical tip (like contacting local Karnataka Police or blocking cards)—or output ONLY NEED_GEMINI_CHECK if unsure.
7. Output ONLY the final citizen-friendly response (or NEED_GEMINI_CHECK). Do NOT show your thought process, checks, or drafts.
"""

app = FastAPI(title="Cyber Rights RAG Legal Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_embedder: Optional[SentenceTransformer] = None
_collection = None
_retriever_lock = threading.Lock()


def get_retriever():
    """Thread-safe lazy-load of embedding model and ChromaDB collection."""
    global _embedder, _collection
    if _embedder is None or _collection is None:
        with _retriever_lock:
            if _embedder is None:
                _embedder = SentenceTransformer(EMBEDDING_MODEL)
            if _collection is None:
                client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
                _collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
    return _embedder, _collection


@app.on_event("startup")
def preload_retriever() -> None:
    get_retriever()


def retrieve_chunks(query: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
    """Retrieve top-k relevant legal chunks from ChromaDB."""
    embedder, collection = get_retriever()
    if collection.count() == 0:
        return []

    query_embedding = embedder.encode([query], show_progress_bar=False).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks: List[Dict[str, Any]] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append(
            {
                "source_file": meta.get("source_file", "unknown"),
                "chunk_index": meta.get("chunk_index", -1),
                "distance": round(float(dist), 4),
                "excerpt": doc,
            }
        )
    return chunks


def answer_query(query: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    """Run full RAG pipeline: retrieve chunks, build prompt, and route to LLM."""
    sources = retrieve_chunks(query, top_k=top_k)
    if not sources:
        return {
            "answer": "No legal documents are currently indexed in the vector database. Please run ingest.py first.",
            "sources": [],
            "model_used": "none",
        }

    best_distance = min(src["distance"] for src in sources)
    force_gemini = best_distance > MAX_RELEVANCE_DISTANCE

    context_blocks = []
    for i, src in enumerate(sources, start=1):
        context_blocks.append(
            f"[Excerpt {i} | Source: {src['source_file']} | Chunk: {src['chunk_index']}]\n{src['excerpt']}"
        )
    context_text = "\n\n".join(context_blocks)

    user_prompt = (
        f"Retrieved Legal Excerpts:\n{context_text}\n\n"
        f"User Question: {query}\n\n"
        "Provide a clear, grounded answer with citations:"
    )

    answer, model_used = generate_response(
        STRICT_SYSTEM_PROMPT, user_prompt, force_gemini=force_gemini
    )
    return {
        "answer": answer,
        "sources": sources,
        "model_used": model_used,
    }


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Legal question to ask")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    model_used: str


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    _, collection = get_retriever()
    return {
        "status": "ok",
        "indexed_chunks": collection.count(),
        "primary_model": LM_STUDIO_MODEL,
        "fallback_model": GEMINI_MODEL,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    try:
        result = answer_query(payload.query, top_k=payload.top_k)
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
