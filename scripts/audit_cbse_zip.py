"""Read-only diagnostic audit of CBSE PDF batches inside a .zip archive, folder, or single PDF.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\audit_cbse_zip.py "path\\to\\Mathematics_Standard.zip"
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import pymupdf as fitz

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LEGACY_HINDI_FONT_RE = re.compile(r"(kruti|devlys|chanakya|walkman|shusha|mangal|aparajita)", re.I)
MATH_FONT_RE = re.compile(r"(symbol|cmmi|cmsy|cmex|mte|mt\s*extra|cambria\s*math|wingdings)", re.I)
YEAR_RE = re.compile(r"\b(20(?:1\d|2\d|3[0-5]))\b")
CBSE_FILENAME_RE = re.compile(
    r"(?:^\d+(?:-\d+)?_)?(?P<prefix>430|30)(?:(?P<vi>\(B\))|[-_](?P<series>\d)[-_](?P<set>\d)P?)",
    re.I,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _parse_cbse_tag(filename: str) -> tuple[str, str, str]:
    m = CBSE_FILENAME_RE.search(filename)
    if not m:
        return "-", "-", "-"
    prefix = m.group("prefix")
    subj = "241" if prefix == "430" else "041"
    if m.group("vi"):
        return f"{prefix}(B)", subj, "VI"
    return f"{prefix}/{m.group('series')}/{m.group('set')}", subj, "MAIN"


def _iter_pdfs(source: Path) -> Iterator[tuple[str, bytes]]:
    if not source.exists():
        raise FileNotFoundError(f"Input path not found: {source}")
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.filename.lower().endswith(".pdf") and not info.is_dir():
                    yield Path(info.filename).name, zf.read(info.filename)
    elif source.is_file() and source.suffix.lower() == ".pdf":
        yield source.name, source.read_bytes()
    elif source.is_dir():
        for pdf in sorted(source.rglob("*.pdf")):
            yield pdf.name, pdf.read_bytes()
    else:
        raise ValueError(f"Unsupported input (expected .zip, .pdf, or directory): {source}")


def _page_image_coverage(page: fitz.Page) -> float:
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    img_area = 0.0
    for img in page.get_images(full=True):
        xref = img[0]
        for rect in page.get_image_rects(xref):
            clipped = rect & page.rect
            if not clipped.is_empty:
                img_area += float(clipped.width * clipped.height)
    return min(1.0, img_area / page_area)


def audit_pdf_bytes(name: str, data: bytes) -> dict[str, object]:
    with fitz.open(stream=data, filetype="pdf") as doc:
        total_pages = len(doc)
        scanned_pages = 0
        hindi_pages = 0
        english_pages = 0
        pua_chars = 0
        bad_fonts: set[str] = set()
        cover_years: list[str] = []

        for idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            stripped = text.strip()
            images = page.get_images(full=True)

            if idx == 0:
                cover_years = sorted(set(YEAR_RE.findall(stripped)))

            img_cov = _page_image_coverage(page) if images else 0.0
            is_scanned = (len(stripped) < 40 and bool(images)) or (img_cov >= 0.70 and len(stripped) < 120)
            if is_scanned:
                scanned_pages += 1

            dev_count = len(DEVANAGARI_RE.findall(stripped))
            pua_chars += sum(1 for ch in stripped if 0xE000 <= ord(ch) <= 0xF8FF or ch == "\ufffd")

            page_fonts = {f[3] for f in page.get_fonts(full=True) if len(f) > 3 and f[3]}
            has_legacy_hindi = any(LEGACY_HINDI_FONT_RE.search(f) for f in page_fonts)
            for f in page_fonts:
                if MATH_FONT_RE.search(f) or LEGACY_HINDI_FONT_RE.search(f):
                    bad_fonts.add(f)

            if not is_scanned and len(stripped) >= 40:
                if (dev_count / max(1, len(stripped)) > 0.12) or has_legacy_hindi:
                    hindi_pages += 1
                else:
                    english_pages += 1

    if scanned_pages == total_pages:
        pdf_type = "SCANNED"
    elif scanned_pages == 0:
        pdf_type = "BORN_DIGITAL"
    else:
        pdf_type = "MIXED"

    qp_code, subj, variant = _parse_cbse_tag(name)
    return {
        "file": name,
        "qp": qp_code,
        "subj": subj,
        "var": variant,
        "mb": round(len(data) / (1024 * 1024), 2),
        "pages": total_pages,
        "type": pdf_type,
        "scanned": scanned_pages,
        "eng_dig": english_pages,
        "hin_dig": hindi_pages,
        "pua": pua_chars,
        "years_p1": ",".join(cover_years[:2]) or "-",
        "suspect_fonts": ",".join(sorted(bad_fonts)[:4]) or "-",
    }


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to .zip archive, folder, or single .pdf")
    args = parser.parse_args()

    print(
        f"{'FILE':<40} {'QP':<8} {'SUBJ':<4} {'VAR':<4} {'MB':>4} {'PGS':>3} "
        f"{'TYPE':<12} {'SCN':>3} {'ENG':>3} {'HIN':>3} {'PUA':>4} {'YR':<5} FONTS"
    )
    print("-" * 130)
    type_counts: Counter[str] = Counter()
    subj_counts: Counter[str] = Counter()
    var_counts: Counter[str] = Counter()

    for name, pdf_bytes in _iter_pdfs(args.source):
        r = audit_pdf_bytes(name, pdf_bytes)
        type_counts[str(r["type"])] += 1
        subj_counts[str(r["subj"])] += 1
        var_counts[str(r["var"])] += 1
        print(
            f"{str(r['file'])[:39]:<40} {str(r['qp']):<8} {str(r['subj']):<4} {str(r['var']):<4} "
            f"{float(r['mb']):>4.2f} {int(r['pages']):>3} {str(r['type']):<12} "
            f"{int(r['scanned']):>3} {int(r['eng_dig']):>3} {int(r['hin_dig']):>3} "
            f"{int(r['pua']):>4} {str(r['years_p1'])[:5]:<5} {r['suspect_fonts']}"
        )

    print("\nType Summary:", dict(type_counts))
    print("Subject Summary:", dict(subj_counts), "| Variant Summary:", dict(var_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())