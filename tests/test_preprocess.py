import io

import numpy as np
import pymupdf
from PIL import Image

from airbiter.preprocess import extract_content


def _make_pdf(tmp_path):
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    noise.save(buffer, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 500, 300), "The magic cat is always blue. " * 20
    )
    page.insert_image(pymupdf.Rect(72, 320, 372, 620), stream=buffer.getvalue())
    path = tmp_path / "rules.pdf"
    doc.save(path)
    doc.close()
    return path


def test_extract_text_and_image(tmp_path):
    pdf = _make_pdf(tmp_path)
    out_dir = tmp_path / "out"
    result = extract_content(pdf, out_dir, "Fake Game")

    assert result.page_count == 1
    assert result.char_count > 200
    assert result.ocr_pages == 0
    assert result.image_count == 1
    assert "magic cat" in result.plain_text

    assert result.parts[0]["type"] == "text"
    image_parts = [p for p in result.parts if p["type"] == "image"]
    assert len(image_parts) == 1
    assert (out_dir / "images") in __import__("pathlib").Path(image_parts[0]["path"]).parents
    assert "images" in image_parts[0]["path"]


def test_background_image_is_skipped(tmp_path):
    # A full-page uniform image should be dropped as a background.
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Some text " * 40)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 300))
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(page.rect, pixmap=pix)
    path = tmp_path / "bg.pdf"
    doc.save(path)
    doc.close()

    result = extract_content(path, tmp_path / "out", "Bg")
    assert result.image_count == 0
