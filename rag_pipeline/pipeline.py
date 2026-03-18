"""
통합 RAG 인제스천 파이프라인
사용법:
    python pipeline.py --ingest-text docs/paper.pdf
    python pipeline.py --ingest-image assets/photo.jpg
    python pipeline.py --ingest-video assets/lecture.mp4 --frame-interval 5
    python pipeline.py --ingest-video assets/short.mp4 --whole
    python pipeline.py --print-schema   # Supabase SQL 출력
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config
from ingestion.text_ingestor import TextIngestor
from ingestion.image_ingestor import ImageIngestor
from ingestion.video_ingestor import VideoIngestor


def _get_db_client():
    """환경변수 VECTOR_DB_BACKEND에 따라 DB 클라이언트를 반환."""
    backend = config.VECTOR_DB_BACKEND
    if backend == "supabase":
        from vectordb.supabase_client import SupabaseVectorClient
        return SupabaseVectorClient()
    elif backend == "pinecone":
        from vectordb.pinecone_client import PineconeVectorClient
        return PineconeVectorClient()
    else:
        raise ValueError(f"지원하지 않는 백엔드: '{backend}'. 'supabase' 또는 'pinecone'을 설정하세요.")


class RAGPipeline:
    """멀티모달 RAG 인제스천 파이프라인."""

    def __init__(self, backend: str | None = None):
        if backend:
            # 런타임 백엔드 오버라이드
            import config as _cfg
            _cfg.VECTOR_DB_BACKEND = backend.lower()

        self.db = _get_db_client()
        self.text_ingestor = TextIngestor()
        self.image_ingestor = ImageIngestor()
        self.video_ingestor = VideoIngestor()

    # ── 텍스트 ────────────────────────────────────────────────────────────────

    def ingest_text(self, file_path: str) -> int:
        """텍스트/PDF 파일을 인제스트.

        Returns:
            저장된 청크 수
        """
        records = self.text_ingestor.ingest_file(file_path)
        self.db.upsert_batch(records)
        print(f"[Pipeline] 텍스트 {len(records)}개 청크 저장 완료")
        return len(records)

    def ingest_text_string(self, text: str, source_name: str = "inline") -> int:
        """문자열을 직접 인제스트."""
        records = self.text_ingestor.ingest_string(text, source_name)
        self.db.upsert_batch(records)
        return len(records)

    # ── 이미지 ────────────────────────────────────────────────────────────────

    def ingest_image(self, image_path: str) -> None:
        """이미지 파일을 인제스트."""
        record = self.image_ingestor.ingest_file(image_path)
        self.db.upsert(**record)
        print(f"[Pipeline] 이미지 저장 완료: {image_path}")

    def ingest_image_directory(self, dir_path: str) -> int:
        """디렉토리 내 모든 이미지를 인제스트."""
        records = self.image_ingestor.ingest_directory(dir_path)
        self.db.upsert_batch(records)
        print(f"[Pipeline] 이미지 {len(records)}개 저장 완료")
        return len(records)

    # ── 동영상 ────────────────────────────────────────────────────────────────

    # ── 디렉토리 동기화 ────────────────────────────────────────────────────────

    def sync_directory(
        self,
        dir_path: str,
        frame_interval: float = 5.0,
        whole_video: bool = False,
        recursive: bool = True,
    ) -> dict:
        """디렉토리를 스캔하여 미인제스트 파일만 자동으로 임베딩.

        DB에 이미 저장된 source_path와 비교하여 새 파일만 처리합니다.

        Args:
            dir_path: 스캔할 디렉토리 경로
            frame_interval: 동영상 프레임 추출 간격 (초, whole_video=False일 때 사용)
            whole_video: True면 동영상 전체를 단일 임베딩
            recursive: True면 하위 디렉토리 포함

        Returns:
            {'text': n, 'image': n, 'video': n, 'skipped': n} 결과 요약
        """
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"디렉토리를 찾을 수 없습니다: {dir_path}")

        text_exts = {".pdf", ".txt", ".docx", ".md"}
        image_exts = {".jpg", ".jpeg", ".png"}
        video_exts = {".mp4", ".mov", ".avi"}
        supported_exts = text_exts | image_exts | video_exts

        print(f"[Sync] DB에서 기존 인제스트 목록 조회 중...")
        ingested_paths = self.db.get_ingested_paths()
        print(f"[Sync] 기존 인제스트 파일 수: {len(ingested_paths)}")

        glob_fn = dir_path.rglob if recursive else dir_path.glob
        candidates = sorted(p for p in glob_fn("*") if p.is_file() and p.suffix.lower() in supported_exts)
        print(f"[Sync] 발견된 파일 수: {len(candidates)}")

        results = {"text": 0, "image": 0, "video": 0, "skipped": 0}

        for file_path in candidates:
            path_str = str(file_path)
            if path_str in ingested_paths:
                results["skipped"] += 1
                print(f"[Sync] 건너뜀 (이미 인제스트됨): {file_path.name}")
                continue

            ext = file_path.suffix.lower()
            try:
                if ext in text_exts:
                    results["text"] += self.ingest_text(path_str)
                elif ext in image_exts:
                    self.ingest_image(path_str)
                    results["image"] += 1
                elif ext in video_exts:
                    results["video"] += self.ingest_video(path_str, frame_interval, whole_video)
            except Exception as e:
                print(f"[Sync] 오류 ({file_path.name}): {e}")

        print(
            f"\n[Sync] 완료 --"
            f" 텍스트 청크: {results['text']},"
            f" 이미지: {results['image']},"
            f" 동영상 레코드: {results['video']},"
            f" 건너뜀: {results['skipped']}"
        )
        return results

    def ingest_video(
        self,
        video_path: str,
        frame_interval: float = 5.0,
        whole: bool = False,
    ) -> int:
        """동영상을 인제스트.

        Args:
            video_path: 동영상 파일 경로
            frame_interval: 프레임 추출 간격 (초, whole=False일 때 사용)
            whole: True면 동영상 전체를 단일 임베딩 (128초 이하)

        Returns:
            저장된 레코드 수
        """
        if whole:
            record = self.video_ingestor.ingest_whole(video_path)
            self.db.upsert(**record)
            print(f"[Pipeline] 동영상(전체) 저장 완료: {video_path}")
            return 1
        else:
            records = self.video_ingestor.ingest_by_frames(video_path, frame_interval)
            self.db.upsert_batch(records)
            print(f"[Pipeline] 동영상 {len(records)}개 프레임 저장 완료")
            return len(records)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="멀티모달 RAG 인제스천 파이프라인")
    parser.add_argument("--backend", choices=["supabase", "pinecone"], help="벡터 DB 백엔드 선택")
    parser.add_argument("--sync", metavar="DIR", help="디렉토리 스캔 후 미인제스트 파일 자동 임베딩 (중복 제외)")
    parser.add_argument("--no-recursive", action="store_true", help="--sync 시 하위 디렉토리 제외")
    parser.add_argument("--ingest-text", metavar="FILE", help="텍스트/PDF/DOCX 파일 인제스트")
    parser.add_argument("--ingest-image", metavar="FILE", help="이미지 파일 인제스트")
    parser.add_argument("--ingest-image-dir", metavar="DIR", help="이미지 디렉토리 인제스트")
    parser.add_argument("--ingest-video", metavar="FILE", help="동영상 파일 인제스트")
    parser.add_argument("--frame-interval", type=float, default=5.0, help="프레임 간격(초), 기본값: 5")
    parser.add_argument("--whole", action="store_true", help="동영상 전체를 단일 임베딩")
    parser.add_argument("--print-schema", action="store_true", help="Supabase SQL 스키마 출력")

    args = parser.parse_args()

    if args.print_schema:
        from vectordb.supabase_client import SCHEMA_SQL
        print(SCHEMA_SQL)
        return

    pipeline = RAGPipeline(backend=args.backend)

    if args.sync:
        pipeline.sync_directory(
            args.sync,
            frame_interval=args.frame_interval,
            whole_video=args.whole,
            recursive=not args.no_recursive,
        )

    if args.ingest_text:
        pipeline.ingest_text(args.ingest_text)

    if args.ingest_image:
        pipeline.ingest_image(args.ingest_image)

    if args.ingest_image_dir:
        pipeline.ingest_image_directory(args.ingest_image_dir)

    if args.ingest_video:
        pipeline.ingest_video(
            args.ingest_video,
            frame_interval=args.frame_interval,
            whole=args.whole,
        )


if __name__ == "__main__":
    main()
