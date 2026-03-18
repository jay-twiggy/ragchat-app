"""
멀티모달 유사도 검색
- 텍스트 쿼리로 전체(텍스트/이미지/동영상) 검색
- 콘텐츠 타입별 필터링 지원

사용법:
    python search.py --query "강아지가 뛰어노는 장면" --top-k 5
    python search.py --query "machine learning" --type text
    python search.py --query "sunset" --type image --top-k 3
"""

from __future__ import annotations

import argparse
import json

import config
from embeddings.gemini_embedder import GeminiEmbedder


def _get_db_client():
    backend = config.VECTOR_DB_BACKEND
    if backend == "supabase":
        from vectordb.supabase_client import SupabaseVectorClient
        return SupabaseVectorClient()
    elif backend == "pinecone":
        from vectordb.pinecone_client import PineconeVectorClient
        return PineconeVectorClient()
    else:
        raise ValueError(f"지원하지 않는 백엔드: '{backend}'")


def search(
    query: str,
    top_k: int = 5,
    content_type: str | None = None,
    backend: str | None = None,
) -> list[dict]:
    """텍스트 쿼리로 멀티모달 유사도 검색.

    Args:
        query: 검색 쿼리 (자연어)
        top_k: 반환할 결과 수
        content_type: 필터 ('text' | 'image' | 'video' | None=전체)
        backend: 백엔드 오버라이드 ('supabase' | 'pinecone')

    Returns:
        [{content_type, source_path, content_text, similarity, metadata}, ...] 리스트
    """
    if backend:
        import config as _cfg
        _cfg.VECTOR_DB_BACKEND = backend.lower()

    embedder = GeminiEmbedder()
    db = _get_db_client()

    query_embedding = embedder.embed_query(query)
    results = db.query(query_embedding, top_k=top_k, content_type=content_type)
    return results


def _print_results(results: list[dict], query: str):
    print(f"\n🔍 검색: '{query}'")
    print(f"{'─' * 60}")
    if not results:
        print("결과 없음")
        return

    for i, r in enumerate(results, 1):
        similarity = r.get("similarity", 0)
        ctype = r.get("content_type", "?")
        source = r.get("source_path", "")
        text = r.get("content_text", "")[:100]
        meta = r.get("metadata", {})

        icon = {"text": "📄", "image": "🖼️", "video": "🎬"}.get(ctype, "❓")
        print(f"{i}. {icon} [{ctype}] 유사도: {similarity:.4f}")
        print(f"   소스: {source}")
        if text:
            print(f"   내용: {text}{'...' if len(r.get('content_text','')) > 100 else ''}")
        if meta.get("timestamp"):
            print(f"   타임스탬프: {meta['timestamp']}초")
        print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="멀티모달 RAG 검색")
    parser.add_argument("--query", "-q", required=True, help="검색 쿼리")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="반환할 결과 수 (기본: 5)")
    parser.add_argument(
        "--type", "-t",
        choices=["text", "image", "video"],
        default=None,
        help="콘텐츠 타입 필터 (기본: 전체)"
    )
    parser.add_argument("--backend", choices=["supabase", "pinecone"], help="벡터 DB 백엔드")
    parser.add_argument("--json", action="store_true", help="JSON 형식으로 출력")

    args = parser.parse_args()

    results = search(
        query=args.query,
        top_k=args.top_k,
        content_type=args.type,
        backend=args.backend,
    )

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        _print_results(results, args.query)


if __name__ == "__main__":
    main()
