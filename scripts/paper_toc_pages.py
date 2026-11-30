"""Find the page on which each heading of SAPR_Publication_Report.docx starts -> results/paper_toc_pages.json.

The report is converted to PDF with LibreOffice (headless) and the headings are located in page order, so the table of
contents built by write_paper_v3.py shows real page numbers (the cover is page 1). Needs python-docx and PyMuPDF
(`pip install python-docx pymupdf`) and LibreOffice. Workflow:
    python scripts/write_paper_v3.py && python scripts/paper_toc_pages.py && python scripts/write_paper_v3.py
Run it a second time afterwards: the file should not change (the contents page itself has a fixed length).
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import docx
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DOCX, OUT = ROOT / "SAPR_Publication_Report.docx", ROOT / "results" / "paper_toc_pages.json"


def soffice():
    exe = shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    if not Path(exe).exists():
        sys.exit("LibreOffice (soffice) not found")
    return exe


def norm(t):
    return " ".join(t.split())


def main():
    heads = [norm(p.text) for p in docx.Document(DOCX).paragraphs
             if p.style.name in ("Heading 1", "Heading 2") and p.text.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([soffice(), "--headless", "--convert-to", "pdf", "--outdir", tmp, str(DOCX)], check=True,
                       capture_output=True)
        pdf = pymupdf.open(Path(tmp) / (DOCX.stem + ".pdf"))
        blocks = [[norm(b[4]) for b in page.get_text("blocks")] for page in pdf]
    toc_page = next(i for i, bl in enumerate(blocks) if "TABLE OF CONTENTS" in bl)
    pages, start = {}, 0
    for h in heads:
        # search in document order, skipping the contents page (it lists every heading)
        for i in range(start, len(blocks)):
            # LibreOffice may put a subheading and the first words of its paragraph in one text block
            if i != toc_page and any(x == h or x.startswith(h + " ") for x in blocks[i]):
                pages[h], start = i + 1, i
                break
        else:
            sys.exit(f"heading not found in the PDF: {h!r}")
    OUT.write_text(json.dumps(pages, indent=1, ensure_ascii=False) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(pages)} headings, pages {min(pages.values())}–{max(pages.values())}")


if __name__ == "__main__":
    main()
