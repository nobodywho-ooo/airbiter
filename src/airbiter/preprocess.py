"""Turn a PDF rulebook into interleaved text + image content parts.

Text is extracted directly where the PDF has a text layer. Pages with little or
no extractable text are rasterised and run through OCR (Apple's Vision framework
via ``ocrmac`` on macOS; a ``pytesseract`` fallback is used if available). Figures
are extracted in page order, filtered, downscaled and written to disk so they can
be attached to the model alongside the text.
"""

from __future__ import annotations

import hashlib
import io
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image, ImageStat

from . import config
from .prompts import RULEBOOK_HEADER

log = logging.getLogger(__name__)

try:  # pymupdf renamed its import; support both names.
    import pymupdf  # type: ignore
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore

ProgressFn = Callable[[int, int, str], None]


@dataclass
class ExtractionResult:
    parts: list[dict] = field(default_factory=list)
    page_count: int = 0
    char_count: int = 0
    image_count: int = 0
    ocr_pages: int = 0
    plain_text: str = ""


def has_ocr() -> bool:
    try:
        import ocrmac  # noqa: F401
    except Exception:
        return False
    return True


def _block_text(block: dict) -> str:
    lines: list[str] = []
    for line in block.get("lines", []):
        text = "".join(span.get("text", "") for span in line.get("spans", []))
        text = text.strip()
        if text:
            lines.append(text)
    return " ".join(lines)


def _is_uniform(image: Image.Image) -> bool:
    """True for near-solid-colour images (backgrounds, swatches, rules).

    Measured at full resolution: downscaling first averages away texture and
    makes ordinary figures look flat.
    """
    gray = image.convert("L")
    return ImageStat.Stat(gray).stddev[0] < 4.0


def _downscale(image: Image.Image) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= config.MAX_IMAGE_DIM:
        return image
    scale = config.MAX_IMAGE_DIM / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.LANCZOS)


def _encode_image(image: Image.Image) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    if image.mode in ("RGBA", "LA", "P"):
        image.convert("RGBA").save(buffer, format="PNG", optimize=True)
        return buffer.getvalue(), "png"
    image.convert("RGB").save(buffer, format="JPEG", quality=88, optimize=True)
    return buffer.getvalue(), "jpg"


def _ocr_page(page: "pymupdf.Page") -> str | None:
    """OCR a single page. Returns text, or None if OCR is unavailable/failed."""
    engine = None
    try:
        from ocrmac import ocrmac

        engine = "ocrmac"
    except Exception:
        try:
            import pytesseract  # type: ignore

            engine = "pytesseract"
        except Exception:
            return None

    with tempfile.TemporaryDirectory() as tmp:
        png_path = Path(tmp) / "page.png"
        pix = page.get_pixmap(dpi=config.OCR_DPI)
        pix.save(str(png_path))
        try:
            if engine == "ocrmac":
                from ocrmac import ocrmac

                results = ocrmac.OCR(str(png_path)).recognize()
                results = sorted(
                    results, key=lambda r: (round(r[2][1], 3), round(r[2][0], 3))
                )
                lines = [r[0].strip() for r in results if r[0].strip()]
                return "\n".join(lines)
            else:
                import pytesseract  # type: ignore

                text = pytesseract.image_to_string(str(png_path))
                return text.strip() or None
        except Exception as exc:  # pragma: no cover - depends on host OCR
            log.warning("OCR failed for a page: %s", exc)
            return None


def extract_content(
    pdf_path: str | Path,
    out_dir: str | Path,
    name: str,
    progress: ProgressFn | None = None,
) -> ExtractionResult:
    """Extract ``pdf_path`` into interleaved content parts.

    Image files are written under ``out_dir``; the returned parts reference them
    by absolute path.
    """
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    if image_dir.exists():
        for old in image_dir.glob("*"):
            old.unlink()
    image_dir.mkdir(parents=True, exist_ok=True)

    document = pymupdf.open(pdf_path)
    if document.needs_pass:
        raise ValueError("This PDF is password protected and cannot be opened.")
    page_count = document.page_count

    result = ExtractionResult(page_count=page_count)
    result.parts.append(
        {
            "type": "text",
            "text": RULEBOOK_HEADER.format(
                name=name, pages=page_count, filename=pdf_path.name
            ),
        }
    )

    seen_hashes: set[str] = set()
    text_chunks: list[str] = []

    def emit_text(text: str) -> None:
        if not text:
            return
        result.parts.append({"type": "text", "text": text})
        text_chunks.append(text)
        result.char_count += len(text)

    def save_image(image: Image.Image, page_no: int, index: int) -> str | None:
        if result.image_count >= config.MAX_IMAGES_PER_GAME:
            return None
        if min(image.size) < config.MIN_IMAGE_DIM:
            return None
        if image.width * image.height < config.MIN_IMAGE_AREA:
            return None
        if _is_uniform(image):
            return None
        image = _downscale(image)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen_hashes:
            return None
        seen_hashes.add(digest)
        data, ext = _encode_image(image)
        path = image_dir / f"p{page_no:04d}_{index:02d}.{ext}"
        path.write_bytes(data)
        result.image_count += 1
        result.parts.append({"type": "image", "path": str(path)})
        return str(path)

    try:
        for page_index in range(page_count):
            page = document[page_index]
            page_no = page_index + 1
            if progress:
                progress(page_index, page_count, f"Processing page {page_no}")

            blocks = page.get_text("dict", sort=True).get("blocks", [])
            text_blocks = [b for b in blocks if b.get("type") == 0]
            page_text = "\n".join(_block_text(b) for b in text_blocks).strip()

            emit_text(f"\n\n===== Page {page_no} =====")

            if len(page_text) < config.OCR_MIN_CHARS:
                ocr_text = _ocr_page(page)
                if ocr_text:
                    result.ocr_pages += 1
                    emit_text(f"[Page {page_no}, scanned - OCR]\n{ocr_text}")
                    # Include a downscaled scan so diagrams remain visible.
                    try:
                        pix = page.get_pixmap(dpi=config.OCR_DPI)
                        scan = Image.open(io.BytesIO(pix.tobytes("png")))
                        save_image(scan, page_no, 0)
                    except Exception as exc:  # pragma: no cover
                        log.warning("Could not rasterise page %d: %s", page_no, exc)
                    continue
                # OCR unavailable: fall through and use whatever text exists.

            if page_text:
                emit_text(page_text)

            image_index = 0
            page_area = abs(page.rect.width * page.rect.height) or 1.0
            for block in blocks:
                if block.get("type") != 1:
                    continue
                x0, y0, x1, y1 = block.get("bbox", (0, 0, 0, 0))
                area = abs((x1 - x0) * (y1 - y0))
                if area / page_area > config.BACKGROUND_COVERAGE:
                    continue
                raw = block.get("image")
                if not raw:
                    continue
                try:
                    image = Image.open(io.BytesIO(raw))
                    image.load()
                except Exception:
                    continue
                saved = save_image(image, page_no, image_index)
                if saved:
                    image_index += 1
    finally:
        document.close()

    result.plain_text = "\n".join(text_chunks)
    if progress:
        progress(page_count, page_count, "Done")
    return result
