"""
Gemini Embedding 2 멀티모달 임베더
- 모델: gemini-embedding-2-preview
- SDK: google-genai (신규, google-generativeai 대체)
- 지원: 텍스트, 이미지(PNG/JPEG), 동영상(MP4/MOV, 최대 128초)
- 차원: 768 / 1536 / 3072 (Matryoshka)
"""

from pathlib import Path
from typing import Union

from google import genai
from google.genai import types

import config


class GeminiEmbedder:
    """gemini-embedding-2-preview 래퍼 클래스."""

    def __init__(self):
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.EMBEDDING_MODEL
        self.dimension = config.EMBEDDING_DIMENSION

    def _embed(self, contents, task_type: str | None = None) -> list[float]:
        """공통 임베딩 호출."""
        cfg = types.EmbedContentConfig(output_dimensionality=self.dimension)
        if task_type:
            cfg = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.dimension,
            )
        result = self.client.models.embed_content(
            model=self.model,
            contents=contents,
            config=cfg,
        )
        return result.embeddings[0].values

    # ── 텍스트 ────────────────────────────────────────────────────────────────

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """텍스트를 임베딩 벡터로 변환.

        Args:
            text: 임베딩할 텍스트 (최대 8192 토큰)
            task_type: RETRIEVAL_DOCUMENT (저장용) | RETRIEVAL_QUERY (검색용)
        """
        return self._embed(text, task_type=task_type)

    def embed_query(self, query: str) -> list[float]:
        """검색 쿼리 임베딩."""
        return self.embed_text(query, task_type="RETRIEVAL_QUERY")

    # ── 이미지 ────────────────────────────────────────────────────────────────

    def embed_image(self, image_path: Union[str, Path]) -> list[float]:
        """이미지 파일을 임베딩 벡터로 변환."""
        image_path = Path(image_path)
        suffix = image_path.suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
        mime_type = mime_map.get(suffix, "image/jpeg")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        return self.embed_image_bytes(image_bytes, mime_type=mime_type)

    def embed_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> list[float]:
        """이미지 바이트를 임베딩 벡터로 변환."""
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        return self._embed(part)

    # ── 동영상 ────────────────────────────────────────────────────────────────

    def embed_video_uri(self, video_uri: str, mime_type: str = "video/mp4") -> list[float]:
        """GCS URI 또는 공개 URL로 동영상 임베딩 (최대 128초)."""
        part = types.Part.from_uri(uri=video_uri, mime_type=mime_type)
        return self._embed(part)

    def embed_video_file(self, video_path: Union[str, Path]) -> list[float]:
        """로컬 동영상 파일을 Files API로 업로드 후 임베딩 (최대 128초)."""
        video_path = Path(video_path)
        suffix = video_path.suffix.lower()
        mime_map = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/avi"}
        mime_type = mime_map.get(suffix, "video/mp4")

        uploaded = self.client.files.upload(
            file=str(video_path),
            config=types.UploadFileConfig(mime_type=mime_type),
        )
        return self._embed(uploaded)

    # ── 시각적 설명 생성 (Vision) ──────────────────────────────────────────────

    def describe_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
        """이미지 바이트를 Gemini Vision으로 설명 텍스트 생성."""
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        response = self.client.models.generate_content(
            model=config.VISION_MODEL,
            contents=["이 이미지의 내용을 상세하게 설명해주세요.", part],
        )
        return response.text.strip()

    def describe_image(self, image_path: Union[str, Path]) -> str:
        """이미지 파일을 Gemini Vision으로 설명 텍스트 생성."""
        image_path = Path(image_path)
        suffix = image_path.suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
        mime_type = mime_map.get(suffix, "image/jpeg")
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        return self.describe_image_bytes(image_bytes, mime_type=mime_type)

    def describe_video_file(self, video_path: Union[str, Path]) -> str:
        """동영상을 Files API로 업로드 후 Gemini Vision으로 설명 텍스트 생성."""
        video_path = Path(video_path)
        suffix = video_path.suffix.lower()
        mime_map = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/avi"}
        mime_type = mime_map.get(suffix, "video/mp4")
        uploaded = self.client.files.upload(
            file=str(video_path),
            config=types.UploadFileConfig(mime_type=mime_type),
        )
        response = self.client.models.generate_content(
            model=config.VISION_MODEL,
            contents=["이 동영상의 내용을 상세하게 설명해주세요.", uploaded],
        )
        return response.text.strip()
