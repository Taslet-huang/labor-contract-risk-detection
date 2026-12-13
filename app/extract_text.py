"""文件转文本：PDF 优先取文本层，扫描件与照片走本地 OCR（rapidocr-onnxruntime）。

全部离线；OCR 模型只在第一次处理图片时加载。
"""

from __future__ import annotations

import re
import threading

MAX_BYTES = 15 * 1024 * 1024
OCR_MIN_CHARS = 60
OCR_MAX_PAGES = 20

_ocr = None
_ocr_lock = threading.Lock()


def _get_ocr():
    global _ocr
    with _ocr_lock:
        if _ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
        return _ocr


def _ocr_bytes(data: bytes) -> str:
    result = _get_ocr()(data)
    if result is None:
        return ""
    # rapidocr 1.x 返回 (list[[box, text, score]], elapse)；新版本返回带 txts 的对象
    txts = getattr(result, "txts", None)
    if txts:
        return "\n".join(str(t) for t in txts if t)
    if isinstance(result, tuple):
        result = result[0] or []
    lines = [item[1] for item in result if isinstance(item, (list, tuple)) and len(item) > 1 and item[1]]
    return "\n".join(lines)


def extract_pdf(data: bytes) -> tuple[str, str]:
    try:
        import pymupdf as fitz
    except ImportError:  # 旧版本 PyMuPDF 只有 fitz 这个名字
        import fitz

    with fitz.open(stream=data, filetype="pdf") as doc:
        text = "\n".join(page.get_text("text") for page in doc)
        if len(re.sub(r"\s", "", text)) >= OCR_MIN_CHARS:
            return text, "pdf-text"
        chunks: list[str] = []
        for i in range(min(doc.page_count, OCR_MAX_PAGES)):
            pix = doc[i].get_pixmap(matrix=fitz.Matrix(2, 2))
            chunks.append(_ocr_bytes(pix.tobytes("png")))
        return "\n".join(c for c in chunks if c), "pdf-ocr"


def extract_image(data: bytes) -> tuple[str, str]:
    return _ocr_bytes(data), "image-ocr"


def extract(data: bytes, filename: str, content_type: str) -> tuple[str, str]:
    """按文件名/类型分发；返回 (文本, 解析方式)。"""
    if len(data) > MAX_BYTES:
        raise ValueError("文件过大，上限 15MB")
    name = (filename or "").lower()
    ctype = content_type or ""
    if name.endswith(".pdf") or ctype == "application/pdf":
        return extract_pdf(data)
    if name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")) or ctype.startswith("image/"):
        return extract_image(data)
    raise ValueError("仅支持 PDF 或图片（JPG / PNG）")
