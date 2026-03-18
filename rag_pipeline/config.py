import os
from dotenv import load_dotenv

# .env.local (Next.js 표준) 우선, 없으면 .env 시도
load_dotenv(".env.local")
load_dotenv(".env")


def _require(key: str) -> str:
    val = os.getenv(key)
    if not val or val.startswith("your_"):
        raise EnvironmentError(f"환경변수 '{key}'가 설정되지 않았습니다. .env.local 파일을 확인하세요.")
    return val


def _optional(key: str, default: str = "") -> str:
    return os.getenv(key, default)


# Gemini — GOOGLE_API_KEY (Next.js 네이밍) 우선, GEMINI_API_KEY fallback
GEMINI_API_KEY: str = os.getenv("GOOGLE_API_KEY") or _require("GEMINI_API_KEY")
EMBEDDING_MODEL: str = _optional("GEMINI_EMBEDDING_MODEL", _optional("EMBEDDING_MODEL", "gemini-embedding-2-preview"))
EMBEDDING_DIMENSION: int = int(_optional("EMBEDDING_DIMENSION", "3072"))
VISION_MODEL: str = _optional("VISION_MODEL", "gemini-2.5-flash")

# Vector DB 백엔드
VECTOR_DB_BACKEND: str = _optional("VECTOR_DB_BACKEND", "supabase").lower()

# Pinecone
PINECONE_API_KEY: str = _optional("PINECONE_API_KEY")
PINECONE_INDEX_NAME: str = _optional("PINECONE_INDEX_NAME", "multimodal-rag")
PINECONE_CLOUD: str = _optional("PINECONE_CLOUD", "aws")
PINECONE_REGION: str = _optional("PINECONE_REGION", "us-east-1")

# Supabase — SUPABASE_SERVICE_ROLE_KEY (Next.js 네이밍) 우선, SUPABASE_SERVICE_KEY fallback
SUPABASE_URL: str = _optional("SUPABASE_URL")
SUPABASE_SERVICE_KEY: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or _optional("SUPABASE_SERVICE_KEY")
SUPABASE_DB_PASSWORD: str = _optional("SUPABASE_DB_PASSWORD")
