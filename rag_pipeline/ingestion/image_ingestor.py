"""
이미지 인제스터
- PNG / JPEG 이미지를 임베딩
- 썸네일 생성 (Supabase BYTEA 저장용)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

from PIL import Image

from embeddings.gemini_embedder import GeminiEmbedder


THUMBNAIL_SIZE = (256, 256)


def _make_thumbnail(image_path: Path) -> bytes:
    """이미지를 256×256 JPEG 썸네일로 변환."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail(THUMBNAIL_SIZE)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


class ImageIngestor:
    """이미지 파일을 임베딩하여 저장 가능한 레코드로 변환."""

    def __init__(self):
        self.embedder = GeminiEmbedder()

    def ingest_file(self, image_path: Union[str, Path], extra_metadata: dict | None = None) -> dict:
        """이미지 파일을 임베딩.

        Args:
            image_path: PNG 또는 JPEG 파일 경로
            extra_metadata: 추가 메타데이터

        Returns:
            vectordb upsert()용 레코드 딕셔너리
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {path}")

        embedding = self.embedder.embed_image(path)
        description = self.embedder.describe_image(path)
        thumbnail = _make_thumbnail(path)

        record = {
            "embedding": embedding,
            "content_type": "image",
            "source_path": str(path),
            "content_text": description,
            "thumbnail": thumbnail,
            "metadata": {
                "filename": path.name,
                "suffix": path.suffix.lower(),
                **(extra_metadata or {}),
            },
        }
        print(f"[ImageIngestor] '{path.name}' 임베딩 완료")
        return record

    def ingest_directory(self, dir_path: Union[str, Path]) -> list[dict]:
        """디렉토리 내 모든 이미지를 임베딩.

        Args:
            dir_path: 이미지 파일이 있는 디렉토리

        Returns:
            레코드 리스트
        """
        dir_path = Path(dir_path)
        extensions = {".jpg", ".jpeg", ".png"}
        image_files = [p for p in dir_path.iterdir() if p.suffix.lower() in extensions]

        records = []
        for img_path in sorted(image_files):
            try:
                records.append(self.ingest_file(img_path))
            except Exception as e:
                print(f"[ImageIngestor] 오류 ({img_path.name}): {e}")

        print(f"[ImageIngestor] '{dir_path}' → {len(records)}개 이미지 임베딩 완료")
        return records
