"""Config - sagle settings ek thevli"""
import os
from dotenv import load_dotenv

load_dotenv()

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# Embeddings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Web Search
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# RAG
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "data", "chroma_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

os.environ["ANONYMIZED_TELEMETRY"] = "False"


def check_keys():
    missing = []
    if not GROQ_API_KEY or GROQ_API_KEY.startswith("gsk_ithe"):
        missing.append("GROQ_API_KEY")
    if not TAVILY_API_KEY or TAVILY_API_KEY.startswith("tvly-यह"):
        missing.append("TAVILY_API_KEY")
    return missing
