"""Build fully self-contained single-file versions of the article.

Outputs (both git-ignored, under dist/):
- dist/naked-vn.html  — standalone page; opens from disk with zero network.
- dist/artifact.html  — same content as a fragment (no doctype/html/head/body)
  for publishing as a Claude Artifact, whose wrapper supplies the skeleton.

Everything is inlined: styles, KaTeX (CSS + JS + woff2 fonts as data URIs),
chart code, the full results.json payload, and the TearBot mark.
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

from build_site import SITE, render_article


DIST = SITE / "dist"
ASSETS = SITE / "assets"


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def inline_styles_css() -> str:
    css = (ASSETS / "styles.css").read_text()
    return re.sub(
        r'url\("vendor/fonts/([^"]+\.woff2)"\)',
        lambda m: f'url("{data_uri(ASSETS / "vendor/fonts" / m.group(1), "font/woff2")}")',
        css,
    )


def inline_katex_css() -> str:
    css = (ASSETS / "vendor/katex/katex.min.css").read_text()
    css = re.sub(
        r"url\(fonts/([^)]+\.woff2)\)",
        lambda m: f"url({data_uri(ASSETS / 'vendor/katex/fonts' / m.group(1), 'font/woff2')})",
        css,
    )
    # drop woff/ttf fallback sources so no dead relative refs remain
    css = re.sub(r",url\(fonts/[^)]+\.(?:woff|ttf)\) format\([^)]+\)", "", css)
    return css


def script_safe(text: str) -> str:
    return text.replace("</", "<\\/")


def build() -> tuple[str, str]:
    page = render_article()
    tearbot = data_uri(ASSETS / "tearbot.svg", "image/svg+xml")

    styles = f"<style>\n{inline_styles_css()}\n</style>"
    katex_css = f"<style>{inline_katex_css()}</style>"
    katex_js = f"<script>{script_safe((ASSETS / 'vendor/katex/katex.min.js').read_text())}</script>"
    results = (SITE / "data/results.json").read_text().strip()
    payload = f"<script>window.__RESULTS__ = {script_safe(results)};</script>"
    app_js = f"<script>\n{script_safe((ASSETS / 'app.js').read_text())}\n</script>"

    page = page.replace(
        '<link rel="stylesheet" href="assets/vendor/katex/katex.min.css">', katex_css
    )
    page = page.replace('<link rel="stylesheet" href="assets/styles.css">', styles)
    page = page.replace(
        '<script src="assets/vendor/katex/katex.min.js"></script>', katex_js
    )
    page = page.replace(
        '<script src="assets/app.js"></script>', payload + "\n" + app_js
    )
    page = page.replace(
        '<link rel="icon" type="image/svg+xml" href="assets/tearbot.svg">',
        f'<link rel="icon" type="image/svg+xml" href="{tearbot}">',
    )
    page = page.replace('src="assets/tearbot.svg"', f'src="{tearbot}"')
    if 'href="assets/' in page or 'src="assets/' in page:
        raise ValueError("un-inlined asset reference remains")

    # artifact fragment: the Artifact wrapper supplies doctype/head/body
    def section(pattern: str, text: str) -> str:
        match = re.search(pattern, text, re.S)
        if not match:
            raise ValueError(f"pattern not found: {pattern}")
        return match.group(1)

    head = section(r"<head>(.*?)</head>", page)
    body = section(r"<body>(.*?)</body>", page)
    title = section(r"<title>(.*?)</title>", head)
    head_assets = "\n".join(
        m.group(0) for m in re.finditer(r"<style>.*?</style>|<script>.*?</script>", head, re.S)
    )
    fragment = f"<title>{title}</title>\n{head_assets}\n{body}"
    return page, fragment


def main() -> None:
    DIST.mkdir(exist_ok=True)
    standalone, fragment = build()
    (DIST / "naked-vn.html").write_text(standalone)
    (DIST / "artifact.html").write_text(fragment)
    for name in ("naked-vn.html", "artifact.html"):
        size = (DIST / name).stat().st_size
        print(f"dist/{name}  {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
