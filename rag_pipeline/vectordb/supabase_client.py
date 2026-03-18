"""
Supabase pgvector 클라이언트
- 테이블: multimodal_embeddings
- 벡터+이미지 바이너리+메타데이터를 단일 행에 저장
- HNSW 인덱스로 코사인 유사도 검색
"""

from __future__ import annotations

import json
from typing import Any, Optional

from supabase import create_client, Client

import config

# Supabase SQL: 최초 1회 실행 필요 (Supabase SQL Editor에서)
SCHEMA_SQL = f"""
-- pgvector 확장 활성화
CREATE EXTENSION IF NOT EXISTS vector;

-- 멀티모달 임베딩 테이블
CREATE TABLE IF NOT EXISTS multimodal_embeddings (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content_type TEXT NOT NULL,        -- 'text' | 'image' | 'video'
    source_path  TEXT,                 -- 원본 파일 경로
    content_text TEXT,                 -- 텍스트 내용 (청크)
    thumbnail    BYTEA,                -- 이미지/동영상 썸네일 바이너리
    metadata     JSONB DEFAULT '{{}}'::jsonb,
    embedding    halfvec({config.EMBEDDING_DIMENSION}),
    created_at   TIMESTAMPTZ DEFAULT now()
);

-- HNSW 인덱스 (코사인 거리) - halfvec은 16000차원까지 지원
CREATE INDEX IF NOT EXISTS multimodal_embeddings_embedding_idx
    ON multimodal_embeddings
    USING hnsw (embedding halfvec_cosine_ops);

-- 유사도 검색 함수
CREATE OR REPLACE FUNCTION match_embeddings(
    query_embedding halfvec({config.EMBEDDING_DIMENSION}),
    match_count     INT DEFAULT 5,
    filter_type     TEXT DEFAULT NULL
)
RETURNS TABLE (
    id           UUID,
    content_type TEXT,
    source_path  TEXT,
    content_text TEXT,
    metadata     JSONB,
    similarity   FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.content_type,
        e.source_path,
        e.content_text,
        e.metadata,
        1 - (e.embedding <=> query_embedding) AS similarity
    FROM multimodal_embeddings e
    WHERE (filter_type IS NULL OR e.content_type = filter_type)
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
"""


class SupabaseVectorClient:
    """Supabase pgvector 래퍼."""

    def __init__(self):
        if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
            raise EnvironmentError(
                "SUPABASE_URL 또는 SUPABASE_SERVICE_KEY가 설정되지 않았습니다."
            )
        self.client: Client = create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_KEY)

    def print_schema_sql(self):
        """Supabase SQL Editor에서 실행할 스키마 SQL을 출력합니다."""
        print("=" * 60)
        print("아래 SQL을 Supabase SQL Editor에서 실행하세요:")
        print("=" * 60)
        print(SCHEMA_SQL)
        print("=" * 60)

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(
        self,
        embedding: list[float],
        content_type: str,
        source_path: str = "",
        content_text: str = "",
        thumbnail: Optional[bytes] = None,
        metadata: Optional[dict] = None,
    ) -> dict:
        """임베딩 + 데이터를 Supabase에 저장.

        Args:
            embedding: 임베딩 벡터 (float 리스트)
            content_type: 'text' | 'image' | 'video'
            source_path: 원본 파일 경로
            content_text: 텍스트 내용
            thumbnail: 이미지/동영상 썸네일 바이너리
            metadata: 추가 메타데이터 (dict)
        """
        row: dict[str, Any] = {
            "content_type": content_type,
            "source_path": source_path,
            "content_text": content_text,
            "metadata": metadata or {},
            "embedding": embedding,
        }
        if thumbnail:
            # BYTEA는 hex string으로 전달
            row["thumbnail"] = "\\x" + thumbnail.hex()

        result = self.client.table("multimodal_embeddings").insert(row).execute()
        return result.data[0] if result.data else {}

    def upsert_batch(self, records: list[dict]) -> list[dict]:
        """여러 레코드를 한 번에 저장.

        Args:
            records: upsert() 파라미터 딕셔너리 리스트
        """
        rows = []
        for r in records:
            row: dict[str, Any] = {
                "content_type": r["content_type"],
                "source_path": r.get("source_path", ""),
                "content_text": r.get("content_text", ""),
                "metadata": r.get("metadata", {}),
                "embedding": r["embedding"],
            }
            if r.get("thumbnail"):
                row["thumbnail"] = r["thumbnail"].hex()
            rows.append(row)

        result = self.client.table("multimodal_embeddings").insert(rows).execute()
        return result.data or []

    # ── Utility ───────────────────────────────────────────────────────────────

    def get_ingested_paths(self) -> set[str]:
        """DB에 이미 저장된 source_path 집합을 반환 (중복 체크용)."""
        result = self.client.table("multimodal_embeddings").select("source_path").execute()
        return {r["source_path"] for r in result.data if r.get("source_path")}

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        content_type: Optional[str] = None,
    ) -> list[dict]:
        """유사도 검색.

        Args:
            query_embedding: 쿼리 임베딩 벡터
            top_k: 반환할 결과 수
            content_type: 필터 (None이면 전체, 'text'/'image'/'video')
        """
        result = self.client.rpc(
            "match_embeddings",
            {
                "query_embedding": query_embedding,
                "match_count": top_k,
                "filter_type": content_type,
            },
        ).execute()
        return result.data or []
