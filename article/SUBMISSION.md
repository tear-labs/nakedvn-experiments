# arXiv submission checklist

The submission artifact is `article/dist/arxiv-src.tar.gz` — proper LaTeX
source (single-column preprint, `main.tex` + vector figure PDFs, inline
thebibliography — no .bib/.bbl needed) generated from the article markdown by
[mdtex](https://github.com/tear-labs/mdtex). Rebuild with:

```bash
uv run --with playwright --with pypdf --extra story \
  python article/scripts/build_latex.py
```

This also writes `article/dist/naked-vn.pdf` (the compiled preprint — the same
file deployed behind `citation_pdf_url`) and validates the tarball with a
clean-room latexmk compile. arXiv compiles the source itself; the preamble's
`\pdfoutput=1` selects pdflatex, and only stock TeX Live packages are used.
arXiv shows a processing preview before you announce — check it page by page.

## Metadata (keep byte-identical to the page's citation meta tags)

| field | value |
|---|---|
| Title | `Naked Von Neumann: VN Entropy is Better and Faster for JEPA` |
| Authors | Lev Stambler (Tear Labs) |
| Primary category | cs.LG |
| Cross-list | stat.ML |
| License | arXiv non-exclusive license (or CC BY 4.0 if you prefer reuse) |
| Comments | Interactive version: https://research.tearlabs.ai/__naked-vn/ ; code and data: https://github.com/tear-labs/nakedvn-experiments |

## Abstract

Use the `abstract:` field from `article/src/article.md` front matter (edit
freely at submission time; keep the page and arXiv abstracts in sync when
convenient).

## Steps

1. Log in at arxiv.org → Submit. First cs.LG submission may trigger the
   endorsement check; prior cs submissions usually auto-qualify. If prompted,
   the endorsement code page tells you what to send an endorser.
2. Upload `arxiv-src.tar.gz`, check the processing preview, fill the metadata
   table above, submit.
3. Announcement is typically the next business day (moderation can add time).

## After the arXiv ID is announced (e.g. 2608.NNNNN)

1. `article/src/article.md`: set `citation_arxiv_id: 2608.NNNNN` in the front
   matter, and replace the BibTeX `note = {arXiv ID pending}` line in the
   appendix with `eprint = {2608.NNNNN}, archivePrefix = {arXiv},
   primaryClass = {cs.LG}`.
2. `CITATION.cff`: add the identifier (see the note inside the file).
3. Rebuild: `build_site.py`, `test_site.py`, `build_latex.py`; redeploy the
   page and the PDF to tearlabs.ai; commit and push.
4. tearlabs.ai: make sure the article page and the PDF are reachable by plain
   HTML links from the homepage (Google Scholar's crawler requirement), at the
   URLs already baked into the meta tags: `https://research.tearlabs.ai/__naked-vn/` and
   `https://research.tearlabs.ai/__naked-vn/naked-vn.pdf`. If the deployed paths differ,
   update `canonical_url` / `citation_pdf_url` in the front matter first.
5. Scholar picks up the arXiv version within days–weeks and merges the
   tearlabs.ai copy via the matching citation metadata; it will attach to the
   author's Scholar profile automatically or via "add article".
