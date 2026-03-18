"""
동영상 인제스터
- 방법 A: OpenCV로 N초 간격 프레임 추출 → 각 프레임을 이미지 임베딩
- 방법 B: 동영상 전체를 Gemini Files API로 업로드 → 단일 임베딩 (128초 이하)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

from PIL import Image

from embeddings.gemini_embedder import GeminiEmbedder


THUMBNAIL_SIZE = (256, 256)


def _frame_to_bytes(frame_bgr) -> bytes:
    """OpenCV BGR 프레임을 JPEG bytes로 변환."""
    import cv2

    _, buf = cv2.imencode(".jpg", frame_bgr)
    return buf.tobytes()


def _frame_to_thumbnail(frame_bgr) -> bytes:
    """OpenCV BGR 프레임을 256×256 JPEG 썸네일로 변환."""
    import cv2

    h, w = frame_bgr.shape[:2]
    scale = min(THUMBNAIL_SIZE[0] / w, THUMBNAIL_SIZE[1] / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame_bgr, (new_w, new_h))
    _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


class VideoIngestor:
    """동영상을 프레임 단위로 임베딩하여 저장 가능한 레코드로 변환."""

    def __init__(self):
        self.embedder = GeminiEmbedder()

    # ── 방법 A: 프레임 추출 ───────────────────────────────────────────────────

    def ingest_by_frames(
        self,
        video_path: Union[str, Path],
        frame_interval: float = 5.0,
        extra_metadata: dict | None = None,
    ) -> list[dict]:
        """N초 간격으로 프레임을 추출하여 각각 임베딩.

        Args:
            video_path: 동영상 파일 경로
            frame_interval: 프레임 추출 간격 (초)
            extra_metadata: 추가 메타데이터

        Returns:
            각 프레임별 레코드 리스트
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("opencv-python을 설치하세요: pip install opencv-python")

        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"동영상을 찾을 수 없습니다: {path}")

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        step = int(fps * frame_interval)

        records = []
        frame_idx = 0

        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps
            frame_bytes = _frame_to_bytes(frame)
            thumbnail = _frame_to_thumbnail(frame)

            embedding = self.embedder.embed_image_bytes(frame_bytes, mime_type="image/jpeg")
            description = self.embedder.describe_image_bytes(frame_bytes, mime_type="image/jpeg")

            records.append(
                {
                    "embedding": embedding,
                    "content_type": "video",
                    "source_path": str(path),
                    "content_text": f"[{path.name} {timestamp:.1f}초] {description}",
                    "thumbnail": thumbnail,
                    "metadata": {
                        "filename": path.name,
                        "timestamp": round(timestamp, 2),
                        "frame_index": frame_idx,
                        "fps": round(fps, 2),
                        "duration": round(duration, 2),
                        "ingest_method": "frame_extraction",
                        **(extra_metadata or {}),
                    },
                }
            )

            frame_idx += step

        cap.release()
        print(
            f"[VideoIngestor] '{path.name}' → {len(records)}개 프레임 임베딩 완료 "
            f"({duration:.1f}초, {frame_interval}초 간격)"
        )
        return records

    # ── 방법 B: 동영상 전체 임베딩 (128초 이하) ───────────────────────────────

    def ingest_whole(
        self,
        video_path: Union[str, Path],
        extra_metadata: dict | None = None,
    ) -> dict:
        """동영상 전체를 단일 임베딩 (Gemini Files API, 128초 이하 권장).

        Args:
            video_path: 동영상 파일 경로

        Returns:
            단일 레코드 딕셔너리
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"동영상을 찾을 수 없습니다: {path}")

        print(f"[VideoIngestor] '{path.name}' 전체를 Gemini Files API로 업로드 중...")
        embedding = self.embedder.embed_video_file(path)
        description = self.embedder.describe_video_file(path)

        record = {
            "embedding": embedding,
            "content_type": "video",
            "source_path": str(path),
            "content_text": f"[{path.name}] {description}",
            "metadata": {
                "filename": path.name,
                "ingest_method": "whole_video",
                **(extra_metadata or {}),
            },
        }
        print(f"[VideoIngestor] '{path.name}' 전체 임베딩 완료")
        return record
