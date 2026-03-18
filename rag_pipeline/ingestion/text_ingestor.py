"""
텍스트 인제스터
- 텍스트 파일 / PDF / 문자열을 청킹 후 임베딩
- 청크 크기: 1000자, 오버랩: 200자

PDF 텍스트 추출 전략 (3단계 폴백):
  1. pymupdf (fitz)  : CID/Identity-H 폰트, CJK 문자 등 복잡한 폰트 처리 탁월
  2. pypdf           : fitz 미설치 시 폴백
  3. Gemini Vision OCR: 텍스트 추출이 깨진 것으로 감지되면 페이지 이미지로 OCR

텍스트 품질 판정 기준 (is_garbled):
  - 추출된 텍스트의 페이지당 평균 < 30자 (이미지 전용 PDF 또는 인코딩 실패)
  - 또는 비-인쇄 가능 ASCII 제어문자 비율 > 15%
"""

from __future__ import annotations

import io
import unicodedata
from pathlib import Path
from typing import Union

from embeddings.gemini_embedder import GeminiEmbedder


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# 페이지당 평균 추출 글자 수가 이 값 미만이면 OCR 폴백
_MIN_CHARS_PER_PAGE = 30
# 제어문자(\x00-\x1F, \x7F 제외 탭·줄바꿈) 비율이 이 값 초과 시 깨진 텍스트로 판정
_MAX_CTRL_RATIO = 0.15


def _sanitize(text: str) -> str:
    """PostgreSQL에서 허용하지 않는 문자를 제거합니다."""
    return text.replace("\x00", "")


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """텍스트를 고정 크기 청크로 분할합니다."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c for c in chunks if c.strip()]


def _is_garbled(text: str, num_pages: int) -> bool:
    """추출된 텍스트가 깨진 것인지 판단합니다.

    감지 기준:
    1. 페이지당 평균 글자 수 < 30 (이미지 PDF 또는 완전 추출 실패)
    2. 제어문자(탭·줄바꿈 제외) 비율 > 15%  (EndGrain Spec 유형)
    3. 히브리어 + 아랍어 비율 > 10%
       - Identity-H 폰트로 인코딩된 CJK/한글이 히브리·아랍 코드 포인트로
         오독되는 패턴을 감지 (TREETURE JP 유형)
    4. 사용자 정의 영역(PUA, U+E000-U+F8FF) 비율 > 5%
    """
    if not text.strip():
        return True

    total = len(text)

    # 1. 페이지당 평균 글자 수 부족
    if total / max(num_pages, 1) < _MIN_CHARS_PER_PAGE:
        return True

    # 2. 제어문자 비율 과다
    ctrl_chars = sum(1 for c in text if ord(c) < 0x20 and c not in ('\t', '\n', '\r'))
    if ctrl_chars / total > _MAX_CTRL_RATIO:
        return True

    # 3. 히브리어 + 아랍어 비율 과다 (잘못 매핑된 CJK/한글 폰트 징후)
    wrong_script = sum(
        1 for c in text
        if (0x0590 <= ord(c) <= 0x05FF)   # Hebrew
        or (0x0600 <= ord(c) <= 0x06FF)   # Arabic
    )
    if wrong_script / total > 0.10:
        return True

    # 4. PUA 문자 비율 과다
    pua_chars = sum(1 for c in text if 0xE000 <= ord(c) <= 0xF8FF)
    if pua_chars / total > 0.05:
        return True

    return False


def _extract_pdf_with_fitz(path: Path) -> tuple[str, int]:
    """pymupdf(fitz)로 PDF 텍스트 추출. (텍스트, 페이지 수) 반환."""
    import fitz
    doc = fitz.open(str(path))
    pages_text = [doc[i].get_text() for i in range(len(doc))]
    return "\n".join(pages_text), len(doc)


def _extract_pdf_with_pypdf(path: Path) -> tuple[str, int]:
    """pypdf로 PDF 텍스트 추출. (텍스트, 페이지 수) 반환."""
    import pypdf
    reader = pypdf.PdfReader(str(path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text), len(reader.pages)


def _ocr_pdf_with_gemini(path: Path) -> str:
    """pymupdf로 각 페이지를 이미지로 렌더링 후 Gemini Vision으로 OCR.

    Identity-H 폰트 등 텍스트 추출이 불가능한 PDF 전용.
    """
    import fitz
    from google import genai
    from google.genai import types
    import config

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    doc = fitz.open(str(path))
    all_text: list[str] = []

    print(f"[TextIngestor] '{path.name}' 텍스트 추출 실패 -> Gemini Vision OCR 시작 ({len(doc)}페이지)")

    for page_num in range(len(doc)):
        page = doc[page_num]
        # 150 DPI 상당의 해상도로 렌더링 (matrix scale 약 2.08)
        mat = fitz.Matrix(150 / 72, 150 / 72)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")

        part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")
        response = client.models.generate_content(
            model=config.VISION_MODEL,
            contents=[
                "이 PDF 페이지에 있는 모든 텍스트를 정확하게 추출해주세요. "
                "레이아웃 순서대로 텍스트만 출력하고, 설명은 추가하지 마세요.",
                part,
            ],
        )
        page_text = response.text.strip() if response.text else ""
        if page_text:
            all_text.append(page_text)
        print(f"  OCR page {page_num + 1}/{len(doc)}: {len(page_text)}자 추출")

    return "\n\n".join(all_text)


def _read_pdf(path: Path) -> str:
    """PDF를 읽어 텍스트로 반환. 품질이 낮으면 Gemini Vision OCR 폴백."""
    # 1단계: pymupdf 시도
    try:
        text, num_pages = _extract_pdf_with_fitz(path)
        if not _is_garbled(text, num_pages):
            return text
        print(f"[TextIngestor] '{path.name}' pymupdf 추출 품질 불량 (깨진 텍스트 감지)")
    except ImportError:
        # 2단계: pypdf 폴백
        try:
            text, num_pages = _extract_pdf_with_pypdf(path)
            if not _is_garbled(text, num_pages):
                return text
            print(f"[TextIngestor] '{path.name}' pypdf 추출 품질 불량 (깨진 텍스트 감지)")
        except ImportError:
            raise ImportError("PDF 처리를 위해 pymupdf 또는 pypdf를 설치하세요.")

    # 3단계: Gemini Vision OCR 폴백
    try:
        return _ocr_pdf_with_gemini(path)
    except Exception as e:
        raise RuntimeError(
            f"'{path.name}' PDF 텍스트 추출 실패 (pymupdf/pypdf 품질 불량, OCR 오류: {e})"
        )


def _read_docx(path: Path) -> str:
    """python-docx로 .docx 파일에서 텍스트 추출.

    단락(paragraph) + 표(table) 셀 내용을 순서대로 추출합니다.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("docx 처리를 위해 python-docx를 설치하세요: pip install python-docx")

    doc = Document(str(path))
    lines: list[str] = []

    # 단락
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)

    # 표
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                lines.append(" | ".join(row_cells))

    return "\n".join(lines)


def _read_file(path: Path) -> str:
    """파일을 읽어 텍스트로 반환합니다."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    # .txt, .md, .csv 등 일반 텍스트
    return path.read_text(encoding="utf-8", errors="ignore")


class TextIngestor:
    """텍스트 파일을 청킹·임베딩하여 저장 가능한 레코드로 변환."""

    def __init__(self):
        self.embedder = GeminiEmbedder()

    def ingest_string(self, text: str, source_name: str = "inline") -> list[dict]:
        """문자열을 직접 인제스트.

        Returns:
            vectordb upsert_batch용 레코드 리스트
        """
        chunks = _chunk_text(text)
        records = []
        for i, chunk in enumerate(chunks):
            embedding = self.embedder.embed_text(chunk)
            records.append(
                {
                    "embedding": embedding,
                    "content_type": "text",
                    "source_path": source_name,
                    "content_text": chunk,
                    "metadata": {
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "char_count": len(chunk),
                    },
                }
            )
        print(f"[TextIngestor] '{source_name}' → {len(records)}개 청크 임베딩 완료")
        return records

    def ingest_file(self, file_path: Union[str, Path]) -> list[dict]:
        """파일을 읽어 인제스트.

        Args:
            file_path: .txt / .md / .pdf 파일 경로
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

        text = _sanitize(_read_file(path))
        return self.ingest_string(text, source_name=str(path))
