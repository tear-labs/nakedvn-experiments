# NakedVN article site

Distill-style research article: title block, byline, visual table of contents,
and ten numbered figures woven into flowing prose. Sections: introduction,
objective, faster, stronger, geometry, discussion, appendix.

The article is authored in three source files under `src/`; `build_site.py`
renders them into the served `index.html` and regenerates `assets/og.png`.
Never edit the root `index.html` directly — it is a build artifact and
`test_site.py` fails if it drifts from the sources.

| file | contents |
|---|---|
| `src/article.md` | **all copy** — front matter, prose, math, citations, references |
| `src/fragments.html` | figure shells, captions, TOC thumbnails, provenance box |
| `src/template.html` | page skeleton: head, topbar, pixel scenes, footer |

Equations render with a vendored copy of KaTeX 0.16.11
(`assets/vendor/katex/`), so the page stays fully self-contained with no CDN
requests.

## Editing the copy

Edit `src/article.md` — plain Markdown:

- **Sections**: `## Heading {#id}` starts a section; keep the existing ids
  (`introduction`, `objective`, `faster`, `stronger`, `geometry`,
  `discussion`, `appendix`, `references`) — the audit enforces the order.
- **Prose**: normal Markdown (`*em*`, `**bold**`, backticks, links, real
  `—`/`–`/`×` characters). `&nbsp;` entities pass through for non-breaking
  spaces.
- **Math**: inline `$\rho$`, display `$$...$$` on its own line — rendered by
  KaTeX at load time.
- **Citations**: `[@N]` anywhere in prose → a numbered hover-titled link to
  entry N of the `## References` list (a plain Markdown ordered list; ids and
  hover titles are generated). The build fails on a cite without an entry.
- **Figures**: `{{fig-1}}` … `{{fig-10}}`, `{{toc}}`,
  `{{provenance}}` on their own line place the interactive figures. Captions
  live with their shells in `src/fragments.html`.
- **Title / deck / byline / meta**: the front matter block at the top.
- **Numbers**: don't hand-edit measured values; they come from
  `data/results.json` via `build_data.py`, and headline values are
  cross-checked against the raw CSVs by the test suite.

After editing, rebuild and verify:

```bash
uv run --extra story python article/scripts/build_site.py
uv run --extra story python article/scripts/test_site.py
```

Then hard-refresh `http://localhost:8000/` (the dev server sends no cache
headers).

## Build

```bash
uv run python article/scripts/build_data.py
uv run --extra story python article/scripts/build_site.py
uv run --extra story python article/scripts/test_site.py
```

`build_data.py` reads the committed experiment CSVs under `experiments/` and records their SHA-256
digests in `data/results.json`. Among other series it emits:

- `curves.*[].eff_rank` / `.norm_eff_rank` — backbone effective-rank
  trajectories (Figure 8b),
- `spectra` — the seed-mean 512-eigenvalue projector spectra plus the audit
  summary from Exp29 (Figure 8a),
- `pareto` — frozen accuracy joined with cumulative GPU seconds from Exp1
  `timing.csv` (Figure 5),
- `speedups` — all 24 paired threshold crossings (Figure 4),
- `exp31` — ImageNet-100 final readouts, censor-aware time-to-quality rows,
  and the independently reported status of the two-GPU covariance-all-reduce
  demo (Figure 10).

The build fails if any headline claim drifts from the raw CSVs. PCA display
points are a deterministic 512-point subset of each measured arm/seed cloud.

For the citable preprint (arXiv submission / `citation_pdf_url`), the article
markdown is converted to proper LaTeX by [mdtex](https://github.com/tear-labs/mdtex)
and compiled: figures are exported from the live page as vector PDFs via
headless Chromium, the provenance appendix is generated natively from
`data/results.json`, and the tarball is validated with a clean-room
latexmk compile:

```bash
uv run --with playwright --with pypdf --extra story \
  python article/scripts/build_latex.py
# -> article/dist/naked-vn.pdf (compiled preprint, the canonical PDF)
# -> article/dist/arxiv-src.tar.gz (LaTeX source for arXiv)
```

`article/scripts/build_pdf.py` remains as an optional web-styled snapshot
(`dist/naked-vn-web.pdf`). The page's `<head>` carries Highwire `citation_*`
meta tags (populated from `src/article.md` front matter) so Scholar can index
the hosted page and merge it with the arXiv version; set `citation_arxiv_id`
in the front matter once the arXiv ID exists and rebuild.

## Serve

For writing, use the watch-mode dev server — it rebuilds `index.html` on any
edit under `src/` (and watches `assets/styles.css`, `assets/app.js`, and
`data/results.json`), and **hot-refreshes open browser tabs automatically**
about a second after you save. The reload script is injected at serve time
only; the committed `index.html` stays clean:

```bash
article/serve.sh          # port 8000
article/serve.sh 9000     # custom port
```

(equivalent to `uv run --extra story python article/scripts/serve.py`)

(It does not rebuild `data/results.json` or `assets/og.png`; run
`build_data.py` / `build_site.py` for those.)

Plain static serving works too:

```bash
cd article
python3 -m http.server 8000 --bind 0.0.0.0
```

Open `http://localhost:8000/`. The page fetches `data/results.json` at load
time, so it must be served over HTTP rather than opened as a file.

After running the LaTeX build, the watch-mode server also exposes the canonical
PDF at `http://localhost:8000/naked-vn.pdf` (backed by
`dist/naked-vn.pdf`).

## Share (tunnel)

```bash
article/share.sh   # needs serve.sh running; prints a
                                     # random https://*.trycloudflare.com URL
```

The URL is unlisted, changes on every run, and stops working when the
tunnel process (or the machine) stops.

## Share (private)

```bash
uv run --extra story python article/scripts/build_single.py
```

writes two fully self-contained bundles to the git-ignored `dist/` (all
assets, fonts, KaTeX, and the data payload inlined; zero network use):

- `dist/naked-vn.html` — standalone; opens from disk, safe to email/DM.
- `dist/artifact.html` — fragment variant for publishing as a Claude
  Artifact (private by default; share from the artifact page's menu).
