from __future__ import annotations

import html as html_lib
import itertools
import re
from pathlib import Path

import markdown
from PIL import Image, ImageDraw, ImageFont


SITE = Path(__file__).resolve().parents[1]
SRC = SITE / "src"
FONTS = SITE / "assets" / "vendor" / "fonts"

INK, MUTED, LINE, PAPER = "#0A0008", "#6d6763", "#ddd7d0", "#F3F1EE"
TEAR, RED, GOLD = "#00D4E8", "#FF5A5A", "#FFD700"

MD_EXTENSIONS = ["tables"]


# ---- article rendering: src/article.md + fragments + template -> index.html


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not match:
        raise ValueError("article.md must start with a --- front matter block")
    meta = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match.group(2)


def load_fragments() -> dict[str, str]:
    parts = re.split(r"<!-- fragment: ([\w-]+) -->\n", (SRC / "fragments.html").read_text())
    return {parts[i]: parts[i + 1].rstrip("\n") for i in range(1, len(parts), 2)}


def extract_math(body: str) -> tuple[str, list[str], list[str]]:
    """Replace TeX with opaque tokens so Markdown never sees underscores/backslashes."""
    blocks: list[str] = []
    inlines: list[str] = []

    def block_token(match: re.Match) -> str:
        blocks.append(match.group(1).strip())
        return f"MATHBLOCK{len(blocks) - 1}MARKER"

    def inline_token(match: re.Match) -> str:
        inlines.append(match.group(1))
        return f"MATHINLINE{len(inlines) - 1}MARKER"

    body = re.sub(r"\$\$(.+?)\$\$", block_token, body, flags=re.S)
    body = re.sub(r"\$(.+?)\$", inline_token, body)
    return body, blocks, inlines


def restore_math(rendered: str, blocks: list[str], inlines: list[str]) -> str:
    for index, tex in enumerate(blocks):
        rendered = rendered.replace(
            f"<p>MATHBLOCK{index}MARKER</p>",
            f'<p class="equation" data-tex="{html_lib.escape(tex)}"></p>',
        )
    for index, tex in enumerate(inlines):
        rendered = rendered.replace(
            f"MATHINLINE{index}MARKER",
            f'<span class="imath" data-tex="{html_lib.escape(tex)}"></span>',
        )
    if re.search(r"MATH(?:BLOCK|INLINE)\d+MARKER", rendered):
        raise ValueError("unresolved math token in rendered article")
    return rendered


def reference_titles(body: str) -> dict[str, str]:
    """Short hover titles for [@N] cites, derived from the references list."""
    section = body.split("## References", 1)
    if len(section) != 2:
        raise ValueError("article.md needs a '## References' section")
    titles = {}
    for match in re.finditer(r"^(\d+)\.\s+(.+)$", section[1], re.M):
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", match.group(2))
        text = re.sub(r"&[#\w]+;", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        titles[match.group(1)] = text[:77] + "…" if len(text) > 78 else text
    return titles


def expand_cites(body: str, titles: dict[str, str]) -> str:
    def anchor(match: re.Match) -> str:
        number = match.group(1)
        if number not in titles:
            raise ValueError(f"citation [@{number}] has no reference entry")
        title = html_lib.escape(titles[number])
        return f'<a class="cite" href="#ref-{number}" title="{title}">[{number}]</a>'

    return re.sub(r"\[@(\d+)\]", anchor, body)


def render_sections(body: str) -> str:
    chunks = re.split(r"^## ", body, flags=re.M)
    pieces = [markdown.markdown(chunks[0], extensions=MD_EXTENSIONS)]
    for chunk in chunks[1:]:
        heading_line, _, rest = chunk.partition("\n")
        match = re.match(r"(.+?)\s*\{#([\w-]+)\}\s*$", heading_line)
        if not match:
            raise ValueError(f"section heading needs an {{#id}}: {heading_line!r}")
        heading, section_id = match.group(1), match.group(2)
        rendered = markdown.markdown(rest, extensions=MD_EXTENSIONS)
        if section_id == "references":
            counter = itertools.count(1)
            rendered = rendered.replace("<ol>", '<ol class="references">', 1)
            rendered = re.sub(r"<li>", lambda _: f'<li id="ref-{next(counter)}">', rendered)
        pieces.append(
            f'<section id="{section_id}">\n<h2>{heading}</h2>\n{rendered}\n</section>'
        )
    return "\n\n".join(pieces)


def substitute_fragments(rendered: str, fragments: dict[str, str]) -> str:
    def fragment(match: re.Match) -> str:
        name = match.group(1)
        if name not in fragments:
            raise ValueError(f"unknown fragment placeholder {{{{{name}}}}}")
        return fragments[name]

    rendered = re.sub(r"<p>\{\{([\w-]+)\}\}</p>", fragment, rendered)
    if "{{" in rendered:
        raise ValueError("unresolved placeholder in rendered article")
    return rendered


def citation_meta(meta: dict[str, str]) -> str:
    """Highwire tags for Google Scholar, plus the canonical URL.

    citation_arxiv_id is emitted only once the ID exists (front matter is
    blank until the arXiv announcement).
    """
    lines = [
        f'  <link rel="canonical" href="{meta["canonical_url"]}">',
        f'  <meta name="citation_title" content="{meta["citation_title"]}">',
        f'  <meta name="citation_author" content="{meta["citation_author"]}">',
        f'  <meta name="citation_publication_date" content="{meta["citation_publication_date"]}">',
        f'  <meta name="citation_pdf_url" content="{meta["citation_pdf_url"]}">',
        f'  <meta name="citation_technical_report_institution" content="{meta["affiliation_name"]}">',
    ]
    if meta.get("citation_arxiv_id"):
        lines.append(f'  <meta name="citation_arxiv_id" content="{meta["citation_arxiv_id"]}">')
    return "\n".join(lines)


def title_block(meta: dict[str, str]) -> str:
    return f"""<header class="title-block">
<h1>{meta["h1"]}</h1>
<p class="deck">{meta["deck"]}</p>
<div class="byline">
  <div><h3>Authors</h3><p>{meta["authors"]}</p></div>
  <div><h3>Affiliation</h3><p><a href="{meta["affiliation_url"]}">{meta["affiliation_name"]}</a></p></div>
  <div><h3>Published</h3><p>{meta["published"]}</p></div>
</div>
<div class="print-only">
  <p class="snapshot-note">This PDF is a snapshot — the primary, interactive version of this
  article lives at <a href="{meta["canonical_url"]}">{meta["canonical_url"]}</a>.</p>
  <h3>Abstract</h3>
  <p class="abstract">{meta["abstract"]}</p>
</div>
</header>"""


def render_article() -> str:
    meta, body = parse_front_matter((SRC / "article.md").read_text())
    fragments = load_fragments()
    titles = reference_titles(body)
    body, math_blocks, math_inlines = extract_math(body)
    body = expand_cites(body, titles)
    article = title_block(meta) + "\n\n" + render_sections(body)
    article = substitute_fragments(article, fragments)
    article = restore_math(article, math_blocks, math_inlines)
    template = (SRC / "template.html").read_text()
    page = template
    for key in ("title", "description", "og_title", "og_description"):
        page = page.replace(f"{{{{{key}}}}}", meta[key])
    page = page.replace("{{citation_meta}}", citation_meta(meta))
    return page.replace("{{article}}", article)


# ---- og card


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    vendored = FONTS / ("SpaceMono-Bold.ttf" if bold else "SpaceMono-Regular.ttf")
    if vendored.is_file():
        return ImageFont.truetype(str(vendored), size)
    fallback = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(fallback, size)


def build_og() -> None:
    image = Image.new("RGB", (1200, 630), PAPER)
    draw = ImageDraw.Draw(image)

    draw.text((72, 56), "TEAR LABS · RESEARCH NOTES", font=font(22, True), fill=RED)
    title = [
        "Naked Von Neumann:",
        "VN Entropy is Better",
        "and Faster for JEPA",
    ]
    for index, line in enumerate(title):
        draw.text((72, 126 + index * 66), line, font=font(50, True), fill=INK)
    draw.line((72, 352, 1128, 352), fill=INK, width=3)
    draw.text((72, 378), "Lev Stambler · July 2026", font=font(22), fill=MUTED)

    # miniature learning-curve motif in the pixel idiom: ink outline under brand strokes
    origin_x, origin_y, width, height = 72, 452, 620, 130
    draw.line((origin_x, origin_y + height, origin_x + width, origin_y + height), fill=INK, width=3)
    vn_points = [(0.0, 0.35), (0.08, 0.72), (0.2, 0.85), (0.45, 0.94), (1.0, 1.0)]
    sig_points = [(0.0, 0.1), (0.15, 0.3), (0.35, 0.5), (0.65, 0.68), (1.0, 0.78)]
    for points, color, stroke in ((sig_points, RED, 5), (vn_points, TEAR, 7)):
        coords = [
            (origin_x + x * width, origin_y + height - y * height)
            for x, y in points
        ]
        draw.line(coords, fill=INK, width=stroke + 6, joint="curve")
        draw.line(coords, fill=color, width=stroke, joint="curve")
    draw.text(
        (760, 452), "3–6×", font=font(72, True),
        fill=GOLD, stroke_width=4, stroke_fill=INK,
    )
    draw.text((760, 548), "fewer epochs to quality", font=font(22), fill=MUTED)

    image.save(SITE / "assets" / "og.png", optimize=True)


def main() -> None:
    (SITE / "index.html").write_text(render_article())
    build_og()
    print(f"built {SITE.relative_to(SITE.parents[1])}")


if __name__ == "__main__":
    main()
