"""Render the self-contained article bundle to dist/naked-vn-web.pdf.

Optional web-styled snapshot of the article. The canonical PDF (deployed
behind `citation_pdf_url` and submitted to arXiv) is now the LaTeX build from
scripts/build_latex.py; this print rendering remains for quick sharing of the
web look. Google Scholar requires searchable text and a file under 5 MB —
both are asserted here.

Run with the browser-enabled environment:

    uv run --with playwright --with pypdf python scripts/build_pdf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_single

SITE = Path(__file__).resolve().parents[1]
OUT = SITE / "dist" / "naked-vn-web.pdf"
MAX_BYTES = 5 * 1024 * 1024
REQUIRED_PHRASES = [
    "Naked Von Neumann",
    "Lev Stambler",
    "2.15",  # GPU-time speedup headline survives text extraction
]


def render_pdf() -> None:
    from playwright.sync_api import sync_playwright

    source = SITE / "dist" / "naked-vn.html"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(source.as_uri())
        page.wait_for_selector("#curve-chart path", timeout=30_000)
        page.wait_for_selector(".katex", timeout=30_000)
        page.wait_for_timeout(500)
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        page.pdf(
            path=str(OUT),
            format="Letter",
            print_background=True,
            prefer_css_page_size=True,
            display_header_footer=False,
        )
        browser.close()


def check_pdf() -> None:
    from pypdf import PdfReader

    size = OUT.stat().st_size
    if size >= MAX_BYTES:
        raise SystemExit(f"{OUT.name} is {size} bytes — Google Scholar caps at 5 MB")
    reader = PdfReader(str(OUT))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    for phrase in REQUIRED_PHRASES:
        if phrase not in text:
            raise SystemExit(f"{OUT.name} has no searchable text for {phrase!r}")
    print(f"wrote {OUT.relative_to(SITE.parents[1])} ({len(reader.pages)} pages, {size / 1024:.0f} KB)")


def main() -> None:
    build_single.main()
    render_pdf()
    check_pdf()


if __name__ == "__main__":
    main()
