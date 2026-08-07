"""Build the arXiv LaTeX preprint from the article markdown via mdtex.

Pipeline: export the rendered figures as vector PDFs, extract and patch the
figure captions from src/fragments.html, generate Table 1 and the provenance
appendix natively from data/results.json, convert src/article.md with mdtex,
compile with latexmk, and package dist/arxiv-src.tar.gz for submission. The
compiled PDF becomes dist/naked-vn.pdf — the canonical PDF for both arXiv and
the deployed `citation_pdf_url`.

Run:
    uv run --with playwright --with pypdf --extra story \
      python article/scripts/build_latex.py
(from a checkout, substitute `--with /path/to/mdtex`)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_figures

import mdtex

SITE = Path(__file__).resolve().parents[1]
LATEX = SITE / "latex"
DIST = SITE / "dist"
REPO_URL = "https://github.com/tear-labs/nakedvn-experiments"

# Interactive-only caption sentences, removed for print (asserted to exist so
# fragment edits fail loudly here rather than drifting silently).
CAPTION_PATCHES = {
    "fig-2": (
        " Moving the slider stops the animation.",
        " Shown at full spread.",
    ),
    "fig-8": (
        " The toggle switches panel&nbsp;b.",
        " Panel b shows the raw-covariance view.",
    ),
}


def load_captions() -> dict[str, str]:
    text = (SITE / "src" / "fragments.html").read_text()
    parts = re.split(r"<!-- fragment: ([\w-]+) -->\n", text)
    fragments = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
    captions: dict[str, str] = {}
    for name, html in fragments.items():
        match = re.search(r"<figcaption>(.*?)</figcaption>", html, re.S)
        if not match:
            continue
        caption = re.sub(r'<span class="fig-num">.*?</span>\s*', "", match.group(1))
        if name in CAPTION_PATCHES:
            drop, add = CAPTION_PATCHES[name]
            assert drop in caption, f"{name}: expected caption sentence missing: {drop!r}"
            caption = caption.replace(drop, "") + add
        captions[name] = mdtex.html_inline_to_tex(caption).strip()
    return captions


def modality_table(data: dict, caption_tex: str) -> str:
    def cell(value: float, best: bool) -> str:
        text = f"{value * 100:.1f}"
        return f"\\textbf{{{text}}}" if best else text

    rows = []
    for row in data["modalities"]:
        main, knn = row["main"], row["knn"]
        rows.append(
            " & ".join(
                [
                    mdtex.escape_tex(row["domain"]),
                    mdtex.escape_tex(row["readout"]),
                    cell(main["VN"], main["VN"] > main["SIGReg"]),
                    cell(main["SIGReg"], main["SIGReg"] > main["VN"]),
                    cell(knn["VN"], knn["VN"] > knn["SIGReg"]),
                    cell(knn["SIGReg"], knn["SIGReg"] > knn["VN"]),
                ]
            )
            + " \\\\"
        )
    body = "\n".join(rows)
    return (
        "\\begin{table}[t]\n\\centering\n"
        "\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\n"
        "Domain & Readout & VN & SIGReg & VN kNN & SIGReg kNN \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
        f"\\caption{{{caption_tex}}}\n\\label{{tab:modalities}}\n\\end{{table}}"
    )


def provenance_block(data: dict) -> str:
    rows = "\n".join(
        "\\texttt{" + mdtex.escape_tex(row["path"]) + "} & \\texttt{"
        + row["sha256"][:12] + "} \\\\"
        for row in data["provenance"]
    )
    return (
        "\\paragraph{Source data.}\n"
        "{\\scriptsize\n\\begin{tabular}{@{}ll@{}}\n"
        + rows
        + "\n\\end{tabular}}"
    )


def build_fragments(captions: dict[str, str], data: dict) -> dict[str, str]:
    fragments: dict[str, str] = {"toc": ""}
    for index in range(1, 11):
        name = f"fig-{index}"
        fragments[name] = mdtex.figure(
            f"figures/{name}.pdf", captions[name], f"fig:{index}"
        )
    fragments["backbone-map"] = (
        "\\begin{center}\n"
        "\\includegraphics[width=0.86\\linewidth]{figures/backbone-map.pdf}\\\\[5pt]\n"
        "\\begin{minipage}{0.86\\linewidth}\\small "
        + captions["backbone-map"]
        + "\\end{minipage}\n\\end{center}"
    )
    fragments["table-1"] = modality_table(data, captions["table-1"])
    fragments["provenance"] = provenance_block(data)
    return fragments


def latexmk(tex_path: Path) -> None:
    subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
         tex_path.name],
        cwd=tex_path.parent, check=True, capture_output=True,
    )


def check_log(log_path: Path) -> None:
    log = log_path.read_text(errors="replace")
    for needle in ("There were undefined references", "Missing character"):
        assert needle not in log, f"{log_path}: {needle}"
    assert not re.search(r"Citation .* undefined", log), f"{log_path}: undefined citation"


def check_pdf(pdf_path: Path) -> int:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    for phrase in ("Naked Von Neumann", "Lev Stambler", "2.15"):
        assert phrase in text, f"{pdf_path.name}: {phrase!r} not searchable"
    return len(reader.pages)


def main() -> None:
    export_figures.main()

    article = (SITE / "src" / "article.md").read_text()
    data = json.loads((SITE / "data" / "results.json").read_text())
    captions = load_captions()
    config = mdtex.Config(
        fragments=build_fragments(captions, data),
        thanks_tex=(
            "The primary, interactive version of this note lives at "
            "\\url{https://research.tearlabs.ai/naked-vn/}. "
            "Code and data: \\url{" + REPO_URL + "}."
        ),
    )
    result = mdtex.convert(article, config)
    (LATEX / "main.tex").write_text(result.tex)

    tex_footnotes = result.tex.count("\\footnote{")
    tex_bibitems = result.tex.count("\\bibitem{ref")
    assert tex_bibitems == 22, f"expected 22 bibitems, found {tex_bibitems}"
    assert tex_footnotes == 6, f"expected 6 footnotes, found {tex_footnotes}"

    latexmk(LATEX / "main.tex")
    check_log(LATEX / "main.log")
    pages = check_pdf(LATEX / "main.pdf")
    DIST.mkdir(exist_ok=True)
    shutil.copy(LATEX / "main.pdf", DIST / "naked-vn.pdf")

    tarball = DIST / "arxiv-src.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(LATEX / "main.tex", arcname="main.tex")
        for figure_pdf in sorted((LATEX / "figures").glob("*.pdf")):
            archive.add(figure_pdf, arcname=f"figures/{figure_pdf.name}")

    # Clean-room compile of exactly what arXiv will receive.
    with tempfile.TemporaryDirectory() as scratch:
        with tarfile.open(tarball) as archive:
            archive.extractall(scratch, filter="data")
        latexmk(Path(scratch) / "main.tex")
        check_log(Path(scratch) / "main.log")
        check_pdf(Path(scratch) / "main.pdf")

    size = (DIST / "naked-vn.pdf").stat().st_size
    print(
        f"wrote {DIST.relative_to(SITE.parents[1])}/naked-vn.pdf "
        f"({pages} pages, {size / 1024:.0f} KB) and arxiv-src.tar.gz "
        f"({tarball.stat().st_size / 1024:.0f} KB); clean-room compile OK"
    )


if __name__ == "__main__":
    main()
