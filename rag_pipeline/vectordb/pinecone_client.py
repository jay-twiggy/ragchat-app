"""
Pinecone 벡터 DB 클라이언트
- Serverless index (3072차원, cosine metric)
- namespace로 콘텐츠 타입 분리: text / image / video
"""

from __future__ import annotations

import uuid
from typing import Optional

from pinecone import Pinecone, ServerlessSpec

import config


class PineconeVectorClient:
    """Pinecone Serverless 래퍼."""

    def __init__(self):
        if not config.PINECONE_API_KEY:
            raise EnvironmentError("PINECONE_API_KEY가 설정되지 않았습니다.")

        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self.index_name = config.PINECONE_INDEX_NAME
        self.dimension = config.EMBEDDING_DIMENSION
        self._ensure_index()
        self.index = self.pc.Index(self.index_name)

    def _ensure_index(self):
        """인덱스가 없으면 Serverless 인덱스를 생성합니다."""
        existing = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing:
            print(f"Pinecone 인덱스 '{self.index_name}' 생성 중...")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=config.PINECONE_CLOUD,
                    region=config.PINECONE_REGION,
                ),
            )
            print(f"인덱스 '{self.index_name}' 생성 완료.")

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(
        self,
        embedding: list[float],
        content_type: str,
        source_path: str = "",
        content_text: str = "",
        metadata: Optional[dict] = None,
    ) -> str:
        """임베딩을 Pinecone에 저장.

        Args:
            embedding: 임베딩 벡터
            content_type: 'text' | 'image' | 'video' (namespace로 사용)
            source_path: 원본 파일 경로
            content_text: 텍스트 내용 (최대 40KB 메타데이터 제한 내)
            metadata: 추가 메타데이터

        Returns:
            생성된 벡터 ID
        """
        vector_id = str(uuid.uuid4())
        meta = {
            "content_type": content_type,
            "source_path": source_path,
            "content_text": content_text[:500],  # 메타데이터 크기 제한
            **(metadata or {}),
        }
        self.index.upsert(
            vectors=[{"id": vector_id, "values": embedding, "metadata": meta}],
            namespace=content_type,
        )
        return vector_id

    def upsert_batch(self, records: list[dict]) -> list[str]:
        """여러 레코드를 namespace별로 묶어서 저장.

        Args:
            records: upsert() 파라미터 딕셔너리 리스트

        Returns:
            생성된 벡터 ID 리스트
        """
        from collections import defaultdict

        ns_buckets: dict[str, list] = defaultdict(list)
        ids = []

        for r in records:
            vid = str(uuid.uuid4())
            ids.append(vid)
            ct = r["content_type"]
            meta = {
                "content_type": ct,
                "source_path": r.get("source_path", ""),
                "content_text": r.get("content_text", "")[:500],
                **(r.get("metadata") or {}),
            }
            ns_buckets[ct].append({"id": vid, "values": r["embedding"], "metadata": meta})

        for namespace, vectors in ns_buckets.items():
            self.index.upsert(vectors=vectors, namespace=namespace)

        return ids

    # ── Utility ───────────────────────────────────────────────────────────────

    def get_ingested_paths(self) -> set[str]:
        """DB에 이미 저장된 source_path 집합을 반환 (중복 체크용).

        index.list()로 모든 ID를 수집한 뒤 fetch()로 메타데이터를 가져옵니다.
        """
        paths = set()
        for ns in ["text", "image", "video"]:
            try:
                id_batches = list(self.index.list(namespace=ns))
                if not id_batches:
                    continue
                # list()는 ID 리스트의 리스트를 반환
                all_ids = [vid for batch in id_batches for vid in (batch if isinstance(batch, list) else [batch])]
                if not all_ids:
                    continue
                # Pinecone fetch는 최대 1000개씩 처리
                for i in range(0, len(all_ids), 1000):
                    chunk = all_ids[i:i + 1000]
                    fetched = self.index.fetch(ids=chunk, namespace=ns)
                    for vec in fetched.vectors.values():
                        sp = vec.metadata.get("source_path") if vec.metadata else None
                        if sp:
                            paths.add(sp)
            except Exception:
                pass
        return paths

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
            content_type: namespace 필터 (None이면 전체 검색)

        Returns:
            [{id, score, metadata}, ...] 형태의 결과 리스트
        """
        namespaces = (
            [content_type] if content_type else ["text", "image", "video"]
        )

        all_results = []
        for ns in namespaces:
            resp = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=ns,
                include_metadata=True,
            )
            for match in resp.matches:
                all_results.append(
                    {
                        "id": match.id,
                        "similarity": match.score,
                        "content_type": match.metadata.get("content_type", ns),
                        "source_path": match.metadata.get("source_path", ""),
                        "content_text": match.metadata.get("content_text", ""),
                        "metadata": match.metadata,
                    }
                )

        # 전체 결과를 유사도 순 정렬 후 top_k 반환
        all_results.sort(key=lambda x: x["similarity"], reverse=True)
        return all_results[:top_k]
