from __future__ import annotations

import io
from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw

from stem_pipeline.config import Settings
from stem_pipeline.storage.object_store import LocalObjectStore


@pytest.fixture()
def local_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        storage_backend="local",
        local_storage_dir=tmp_path / "object_store",
        layout_backend="pymupdf",
        ocr_backend="none",
        math_backend="native",
        table_backend="native",
    )


@pytest.fixture()
def local_store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(root_dir=tmp_path / "object_store", bucket="qbank")


def make_diagram_png_bytes(width: int = 180, height: int = 90) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(0, 0, 0), width=3)
    draw.line([(20, height // 2), (width - 20, height // 2)], fill=(20, 20, 20), width=2)
    draw.ellipse([width // 2 - 18, height // 2 - 18, width // 2 + 18, height // 2 + 18], outline=(0, 0, 180), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_born_digital_stem_pdf() -> bytes:
    """Create a 2-page born-digital STEM PDF with 2-column layout, math, image, and ruled table."""
    doc = fitz.open()
    diagram_bytes = make_diagram_png_bytes()

    # Page 1: 2-column exam layout (Q1, Q2 on left; Q3 on right)
    p1 = doc.new_page(width=612, height=792)
    # Left column (kept strictly within x=[45, 285] for clean 2-column gutter)
    p1.insert_text((45, 70), "1. A particle moves with velocity", fontsize=11)
    p1.insert_text((45, 86), "$v(t) = 3t^2$. Find displacement", fontsize=11)
    p1.insert_text((45, 102), "from $t = 0$ to $t = 2$.", fontsize=11)

    p1.insert_text((45, 145), "2. Inspect the resistance table.", fontsize=11)
    # Draw ruled 2x3 table at (45, 165, 265, 240)
    t_x0, t_y0, t_x1, t_y1 = 45, 165, 265, 240
    row_h = (t_y1 - t_y0) / 3
    col_w = (t_x1 - t_x0) / 2
    for r in range(4):
        y = t_y0 + r * row_h
        p1.draw_line((t_x0, y), (t_x1, y))
    for c in range(3):
        x = t_x0 + c * col_w
        p1.draw_line((x, t_y0), (x, t_y1))
    table_cells = [["Trial", "Value"], ["A", "4.0"], ["B", "8.0"]]
    for r_idx, row in enumerate(table_cells):
        for c_idx, val in enumerate(row):
            p1.insert_text((t_x0 + c_idx * col_w + 8, t_y0 + r_idx * row_h + 16), val, fontsize=10)
    p1.insert_text((45, 260), "Compute the mean resistance.", fontsize=11)

    # Right column
    p1.insert_text((330, 70), "3. Evaluate the Gaussian integral:", fontsize=11)
    p1.insert_text((350, 95), r"$$I = \int_0^\infty e^{-x^2} dx$$", fontsize=11)
    p1.insert_text((330, 120), "Express your answer in terms of $\\pi$.", fontsize=11)

    # Page 2: Q4 matching Section 3 example (text -> IMG -> text -> TBL -> text)
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((50, 80), "4. Consider the circuit shown below.", fontsize=11)
    p2.insert_image(fitz.Rect(50, 95, 230, 185), stream=diagram_bytes)
    p2.insert_text(
        (50, 205),
        r"Find the current $I_0$ when $R = 4\,\Omega$ and $\theta = \frac{\pi}{3}$.",
        fontsize=11,
    )
    # Ruled table under Q4
    q4_x0, q4_y0, q4_x1, q4_y1 = 50, 225, 290, 285
    rh = (q4_y1 - q4_y0) / 2
    cw = (q4_x1 - q4_x0) / 2
    for r in range(3):
        p2.draw_line((q4_x0, q4_y0 + r * rh), (q4_x1, q4_y0 + r * rh))
    for c in range(3):
        p2.draw_line((q4_x0 + c * cw, q4_y0), (q4_x0 + c * cw, q4_y1))
    p2.insert_text((q4_x0 + 8, q4_y0 + 18), "Node", fontsize=10)
    p2.insert_text((q4_x0 + cw + 8, q4_y0 + 18), "Voltage", fontsize=10)
    p2.insert_text((q4_x0 + 8, q4_y0 + rh + 18), "N1", fontsize=10)
    p2.insert_text((q4_x0 + cw + 8, q4_y0 + rh + 18), "12V", fontsize=10)

    p2.insert_text((50, 305), "Use the values above to compute total power dissipated.", fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def build_scanned_pdf() -> bytes:
    """Create a purely rasterized scanned PDF (no native text layer)."""
    src = fitz.open()
    p = src.new_page(width=612, height=792)
    p.insert_text((50, 90), "1. Calculate the force when mass is 5 kg and acceleration is 2 m/s^2.", fontsize=12)
    pix = p.get_pixmap(dpi=200, alpha=False)
    img_bytes = pix.tobytes("png")
    src.close()

    scanned = fitz.open()
    sp = scanned.new_page(width=612, height=792)
    sp.insert_image(sp.rect, stream=img_bytes)
    out = scanned.tobytes()
    scanned.close()
    return out


def build_skipped_sequence_pdf() -> bytes:
    """Create a PDF with a skipped question number (1 then 3)."""
    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. First question with valid math $x + y = 2$.", fontsize=11)
    p.insert_text((50, 140), "3. Skipped question two completely!", fontsize=11)
    out = doc.tobytes()
    doc.close()
    return out
