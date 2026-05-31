"""
ocr/document_parser.py
-----------------------
Document Intelligence Pipeline:
  PDF  ──► pdfplumber (text-based)
  PDF  ──► pytesseract (scanned/image-based)
  Image ──► OpenCV preprocessing ──► tesseract OCR
  DOCX ──► python-docx

Flow:
  1. File type detect karo
  2. Agar text-based PDF hai → pdfplumber se directly extract
  3. Agar scanned hai → OpenCV se preprocess → Tesseract se OCR
  4. Chunks mein toddo with metadata
  5. Return structured DocumentChunk list
"""

import io
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np
import pytesseract
import pdfplumber
from pdf2image import convert_from_path, convert_from_bytes
from PIL import Image
from docx import Document as DocxDocument

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    """Ek document ka ek text chunk — metadata ke saath."""
    chunk_id: str
    text: str
    source_file: str
    page_number: int
    chunk_index: int
    extraction_method: str          # "pdfplumber" | "tesseract" | "docx"
    confidence_score: float = 1.0   # OCR confidence (0–1)
    metadata: dict = field(default_factory=dict)


class OCRPreprocessor:
    """
    OpenCV-based image preprocessor.
    Scanned documents ki quality improve karta hai OCR se pehle.
    
    Steps:
      1. Grayscale conversion
      2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
      3. Gaussian blur for denoising
      4. Adaptive thresholding (binarization)
      5. Deskewing
    """

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Full preprocessing pipeline apply karta hai."""
        gray = self._to_grayscale(image)
        enhanced = self._apply_clahe(gray)
        denoised = self._denoise(enhanced)
        binary = self._binarize(denoised)
        deskewed = self._deskew(binary)
        return deskewed

    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def _apply_clahe(self, gray: np.ndarray) -> np.ndarray:
        """
        CLAHE — low contrast areas ko locally enhance karta hai.
        Medical images aur old scanned docs ke liye bahut useful.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (3, 3), 0)

    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Adaptive thresholding — uneven lighting wale documents ke liye
        simple global threshold se behtar kaam karta hai.
        """
        return cv2.adaptiveThreshold(
            image, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Skewed pages ko straighten karta hai.
        Slightly tilted scans mein OCR accuracy ~15% improve hoti hai.
        """
        coords = np.column_stack(np.where(image > 0))
        if len(coords) == 0:
            return image
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.5:      # negligible tilt → skip
            return image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)


class DocumentParser:
    """
    Main document parsing class.
    Har file type ke liye sahi extraction strategy choose karta hai.
    """

    CHUNK_SIZE = 500        # words per chunk
    CHUNK_OVERLAP = 50      # overlap between chunks for context continuity

    def __init__(self):
        self.preprocessor = OCRPreprocessor()
        logger.info("DocumentParser initialized")

    # ── Public API ──────────────────────────────────────────────────────

    def parse_file(self, file_path: str) -> List[DocumentChunk]:
        """Entry point — file path dो, chunks lo."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        logger.info("parsing_file", file=str(path), extension=ext)

        if ext == ".pdf":
            return self._parse_pdf(file_path)
        elif ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
            return self._parse_image(file_path)
        elif ext in (".docx", ".doc"):
            return self._parse_docx(file_path)
        elif ext == ".txt":
            return self._parse_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def parse_bytes(self, file_bytes: bytes, filename: str) -> List[DocumentChunk]:
        """In-memory bytes parse karta hai (API uploads ke liye)."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return self._parse_pdf_bytes(file_bytes, filename)
        raise ValueError(f"Bytes parsing supported for PDF only currently.")

    # ── PDF Parsing ─────────────────────────────────────────────────────

    def _parse_pdf(self, file_path: str) -> List[DocumentChunk]:
        """
        Strategy:
          1. pdfplumber se text extract karne ki koshish karo
          2. Agar page ka text < 50 chars → scanned assume karo → OCR use karo
        """
        chunks = []
        filename = Path(file_path).name

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""

                if len(text.strip()) < 50:
                    # Scanned page — OCR fallback
                    logger.info("ocr_fallback", page=page_num, file=filename)
                    images = convert_from_path(file_path,
                                               first_page=page_num,
                                               last_page=page_num,
                                               dpi=300)
                    if images:
                        text, conf = self._ocr_image(images[0])
                        method = "tesseract"
                    else:
                        continue
                else:
                    conf = 1.0
                    method = "pdfplumber"

                page_chunks = self._chunk_text(
                    text, filename, page_num, method, conf
                )
                chunks.extend(page_chunks)

        logger.info("pdf_parsed", file=filename, total_chunks=len(chunks))
        return chunks

    def _parse_pdf_bytes(self, data: bytes, filename: str) -> List[DocumentChunk]:
        chunks = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if len(text.strip()) < 50:
                    images = convert_from_bytes(data,
                                                first_page=page_num,
                                                last_page=page_num,
                                                dpi=300)
                    if images:
                        text, conf = self._ocr_image(images[0])
                        method = "tesseract"
                    else:
                        continue
                else:
                    conf = 1.0
                    method = "pdfplumber"
                chunks.extend(self._chunk_text(text, filename, page_num, method, conf))
        return chunks

    # ── Image Parsing ────────────────────────────────────────────────────

    def _parse_image(self, file_path: str) -> List[DocumentChunk]:
        image = Image.open(file_path)
        text, conf = self._ocr_image(image)
        return self._chunk_text(text, Path(file_path).name, 1, "tesseract", conf)

    def _ocr_image(self, image: Image.Image) -> tuple[str, float]:
        """
        PIL Image → OpenCV preprocess → Tesseract OCR.
        Returns (extracted_text, mean_confidence_score).
        """
        img_array = np.array(image)
        processed = self.preprocessor.preprocess(img_array)

        # Tesseract config: PSM 3 = auto page segmentation
        custom_config = r"--oem 3 --psm 3"

        # Confidence scores bhi extract karo
        data = pytesseract.image_to_data(
            processed,
            config=custom_config,
            output_type=pytesseract.Output.DICT
        )

        # Filter low-confidence words (< 0)
        confidences = [int(c) for c in data["conf"] if int(c) > 0]
        mean_conf = (sum(confidences) / len(confidences) / 100.0
                     if confidences else 0.0)

        text = pytesseract.image_to_string(processed, config=custom_config)
        return text.strip(), round(mean_conf, 3)

    # ── DOCX Parsing ─────────────────────────────────────────────────────

    def _parse_docx(self, file_path: str) -> List[DocumentChunk]:
        doc = DocxDocument(file_path)
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return self._chunk_text(full_text, Path(file_path).name, 1, "docx", 1.0)

    def _parse_txt(self, file_path: str) -> List[DocumentChunk]:
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
        return self._chunk_text(text, Path(file_path).name, 1, "txt", 1.0)

    # ── Chunking ─────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, source: str, page: int,
                    method: str, confidence: float) -> List[DocumentChunk]:
        """
        Text ko overlapping chunks mein todta hai.
        
        Kyun overlap? — Agar answer chunk boundary pe hai,
        overlap ensure karta hai ki context cut na ho.
        """
        text = self._clean_text(text)
        words = text.split()
        if not words:
            return []

        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(words):
            end = min(start + self.CHUNK_SIZE, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append(DocumentChunk(
                chunk_id=f"{source}_p{page}_c{chunk_idx}",
                text=chunk_text,
                source_file=source,
                page_number=page,
                chunk_index=chunk_idx,
                extraction_method=method,
                confidence_score=confidence,
                metadata={
                    "word_count": len(chunk_words),
                    "char_count": len(chunk_text),
                }
            ))

            chunk_idx += 1
            # Next chunk start with overlap
            start += self.CHUNK_SIZE - self.CHUNK_OVERLAP

        return chunks

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning — extra whitespace aur noise remove karo."""
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s.,;:!?\"'()\-]", " ", text)
        return text.strip()
