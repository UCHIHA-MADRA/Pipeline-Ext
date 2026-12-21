"""Read-only diagnostic audit of CBSE PDF batches inside a .zip archive.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\audit_cbse_zip.py "path\\to\\Mathematics_Standard.zip"
"""
from __future__ import annotations

import re
import sys
import zipfile
from collections import Counter

import pymupdf as fitz

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LEGACY_HINDI_FONT_RE = re.compile(r"(kruti|devlys|chanakya|walkman|shusha|mangal|aparajita)", re.I)
MATH_FONT_RE = re.compile(r"(symbol|cmmi|cmsy|cmex|mte|mt\s*extra|cambria\s*math|wingdings)", re.I)
YEAR_RE = re.compile(r"\b(201[89]|202[0-6])\b")


def audit_pdf_bytes(name: str, data: bytes) -> dict:
    doc = fitz.open(stream=data, filetype="pdf")
    total_pages = len(doc)
    scanned_pages = 0
    digital_pages = 0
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

        if len(stripped) < 40 and images:
            scanned_pages += 1
        else:
            digital_pages += 1

        dev_count = len(DEVANAGARI_RE.findall(stripped))
        pua_chars += sum(1 for ch in stripped if 0xE000 <= ord(ch) <= 0xF8FF or ch == "\ufffd")

        page_fonts = {f[3] for f in page.get_fonts(full=True) if len(f) > 3 and f[3]}
        has_legacy_hindi = any(LEGACY_HINDI_FONT_RE.search(f) for f in page_fonts)
        for f in page_fonts:
            if MATH_FONT_RE.search(f) or LEGACY_HINDI_FONT_RE.search(f):
                bad_fonts.add(f)

        if len(stripped) >= 40:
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

    return {
        "file": name.split("/")[-1],
        "mb": round(len(data) / (1024 * 1024), 2),
        "pages": total_pages,
        "type": pdf_type,
        "scanned": scanned_pages,
        "eng_dig": english_pages,
        "hin_dig": hindi_pages,
        "pua": pua_chars,
        "years_p1": ",".join(cover_years) or "-",
        "suspect_fonts": ",".join(sorted(bad_fonts)[:4]) or "-",
    }


def main(zip_path: str) -> None:
    print(f"{'FILE':<44} {'MB':>4} {'PGS':>3} {'TYPE':<12} {'SCN':>3} {'ENG':>3} {'HIN':>3} {'PUA':>4} {'YR':<5} FONTS")
    print("-" * 115)
    type_counts = Counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if not info.filename.lower().endswith(".pdf"):
                continue
            r = audit_pdf_bytes(info.filename, zf.read(info.filename))
            type_counts[r["type"]] += 1
            print(
                f"{r['file'][:43]:<44} {r['mb']:>4.2f} {r['pages']:>3} {r['type']:<12} "
                f"{r['scanned']:>3} {r['eng_dig']:>3} {r['hin_dig']:>3} {r['pua']:>4} "
                f"{r['years_p1']:<5} {r['suspect_fonts']}"
            )
    print("\nSummary:", dict(type_counts))


if __name__ == "__main__":
    main(sys.argv[1])
