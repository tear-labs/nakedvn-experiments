"""Export each article figure as a standalone vector PDF via headless Chromium.

The figures are drawn at runtime (SVG charts and DOM bar rows) by assets/app.js;
this renders the self-contained bundle once, serializes each rendered <figure>,
and prints it to an exactly-sized PDF page. Chromium keeps text as text and
vectors as vectors, so the PDFs are crisp at any zoom and searchable.

Determinism: the browser context requests reduced motion, which stops the
Figure 2 spectrum animation at full spread before the first frame.

Run: uv run --with playwright --with pypdf --extra story python scripts/export_figures.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_single

SITE = Path(__file__).resolve().parents[1]
OUT_DIR = SITE / "latex" / "figures"
FIGURES = [f"fig-{index}" for index in range(1, 11)] + ["backbone-map"]

EXTRA_CSS = """
body { margin: 0; background: #fff; width: 760px; }
figure { margin: 0; padding: 8px; }
figcaption, .demo-copy, .fig-controls, button, input { display: none !important; }
.panel-title {
  font-family: "Space Mono", monospace; font-size: 13px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase; color: #6d6763;
  margin: 10px 0 6px;
}
@page { margin: 0; }
"""


def compose_fig6(figure_html: str, vit_bars_html: str) -> str:
    """Stack both encoder panels so all eight readouts are visible."""
    vit_bars_html = vit_bars_html.replace('id="result-bars"', "", 1)
    figure_html = figure_html.replace(
        '<div id="result-bars"',
        '<div class="panel-title">CIFAR-10 · ResNet-18</div><div id="result-bars"',
        1,
    )
    return figure_html.replace(
        "</figure>",
        f'<div class="panel-title">Imagenette · ViT-S</div>{vit_bars_html}</figure>',
        1,
    )


def export(page, styles: str, fragment_html: str, out_path: Path) -> None:
    document = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<style>{styles}</style><style>{EXTRA_CSS}</style></head>"
        f"<body>{fragment_html}</body></html>"
    )
    page.set_content(document, wait_until="load")
    # Pin the print page box to the figure width with generous vertical slack
    # (Chromium's fragmentation pushes a snug-fitting figure onto a blank-led
    # second page), then crop to the drawn content afterwards via ghostscript.
    page.emulate_media(media="print")
    size = page.eval_on_selector(
        "figure",
        "el => { const r = el.getBoundingClientRect();"
        " return { w: Math.ceil(r.width), h: Math.ceil(r.height) }; }",
    )
    page.add_style_tag(
        content=(
            f"@page {{ size: {size['w']}px {size['h'] + 300}px; margin: 0; }}\n"
            "figure { break-inside: auto !important; }"
        )
    )
    page.pdf(
        path=str(out_path),
        prefer_css_page_size=True,
        print_background=True,
        margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
    )
    _crop_to_content(out_path)


def _crop_to_content(out_path: Path, pad: float = 2.0) -> None:
    """Tight-crop the single content page using the ghostscript bbox device."""
    import subprocess

    from pypdf import PdfReader, PdfWriter

    proc = subprocess.run(
        ["gs", "-dBATCH", "-dNOPAUSE", "-sDEVICE=bbox", str(out_path)],
        capture_output=True, text=True, check=True,
    )
    boxes = [
        tuple(float(value) for value in match)
        for match in re.findall(
            r"%%HiResBoundingBox: ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", proc.stderr
        )
    ]
    content = [
        (index, box) for index, box in enumerate(boxes)
        if (box[2] - box[0]) * (box[3] - box[1]) > 100
    ]
    assert len(content) == 1, f"{out_path.name}: content on pages {[i for i, _ in content]}"
    index, (x0, y0, x1, y1) = content[0]
    reader = PdfReader(str(out_path))
    page_obj = reader.pages[index]
    page_obj.mediabox.lower_left = (x0 - pad, y0 - pad)
    page_obj.mediabox.upper_right = (x1 + pad, y1 + pad)
    writer = PdfWriter()
    writer.add_page(page_obj)
    with out_path.open("wb") as handle:
        writer.write(handle)


def check(out_path: Path) -> None:
    from pypdf import PdfReader

    reader = PdfReader(str(out_path))
    assert len(reader.pages) == 1, f"{out_path.name}: {len(reader.pages)} pages"
    assert out_path.stat().st_size > 2000, f"{out_path.name} suspiciously small"


def main() -> None:
    build_single.main()
    from playwright.sync_api import sync_playwright

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = SITE / "dist" / "naked-vn.html"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1280, "height": 900}, reduced_motion="reduce"
        )
        page = context.new_page()
        page.goto(source.as_uri())
        page.wait_for_selector("#curve-chart path")
        page.wait_for_selector(".katex")
        page.wait_for_selector("#naked-bars .bar")
        page.wait_for_selector("#in100-chart text")
        page.wait_for_timeout(400)

        styles = page.evaluate(
            "[...document.querySelectorAll('style')].map(s => s.textContent).join('\\n')"
        )
        snapshots = {
            name: page.eval_on_selector(f"#{name}", "el => el.outerHTML")
            for name in FIGURES
        }
        page.click('[data-model="ViT-S"]')
        page.wait_for_timeout(200)
        vit_bars = page.eval_on_selector("#result-bars", "el => el.outerHTML")
        snapshots["fig-6"] = compose_fig6(snapshots["fig-6"], vit_bars)

        render = context.new_page()
        for name in FIGURES:
            export(render, styles, snapshots[name], OUT_DIR / f"{name}.pdf")
            check(OUT_DIR / f"{name}.pdf")
        browser.close()

    total = sum((OUT_DIR / f"{name}.pdf").stat().st_size for name in FIGURES)
    print(f"exported {len(FIGURES)} figures to {OUT_DIR.relative_to(SITE.parents[1])} "
          f"({total / 1024:.0f} KB total)")


if __name__ == "__main__":
    main()
