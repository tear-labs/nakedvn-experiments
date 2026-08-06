# TODO — NakedVN citation & release

The article lives at **`https://research.tearlabs.ai/__naked-vn/`** (unlinked, so
reachable only if you have the URL). That URL is baked into the page's citation
meta tags, the BibTeX block, `CITATION.cff`, and the PDF — keeping it is the
decision recorded in step 2, so it must stay live for good.

## 0. State of play (2026-08-06)

- [x] Public repo complete: 12 experiments (9 that carry article claims + Exp2/6/10
      as provenance parents), the article source and build pipeline under
      `article/`, and the cross-experiment aggregator (`experiments/collect_all.py`,
      `registry.yaml`, `summary.csv`/`summary.md`).
- [x] ImageNet-100 scale-up (Exp31) recorded, published, and folded into the
      article: Figure 10, the scale-confirmation paragraph, and the abstract.
- [x] LaTeX pipeline: the markdown converts to a single-column preprint via
      [mdtex](https://github.com/tear-labs/mdtex); `article/scripts/build_latex.py`
      exports the 10 figures as vector PDFs, compiles, and packages a
      clean-room-validated `article/dist/arxiv-src.tar.gz`.
- [x] Verified: 67 experiment tests + 16 mdtex tests pass, site audit passes,
      12-page preprint compiles from the tarball with zero LaTeX warnings, live
      page and PDF byte-identical to the build.

## 1. Deploy (hidden)

- [x] Article live at `https://research.tearlabs.ai/__naked-vn/` — a path-scoped
      Cloudflare Worker route (`article/deploy/deploy.sh`; auth:
      `CLOUDFLARE_API_KEY` from `~/.config/.env.global`, exported as
      `CLOUDFLARE_API_TOKEN`). The route covers only `/__naked-vn*`; the existing
      app on that subdomain is untouched.
- [x] PDF live at `https://research.tearlabs.ai/__naked-vn/naked-vn.pdf`
      (it is the compiled LaTeX preprint, not a web print).
- [x] All five Highwire `citation_*` tags serve on the live page.

## 2. Permanent URL — decided

- [x] **Keep `/__naked-vn/`.** Nothing to change before arXiv. If a prettier
      public path is ever wanted, add it as a redirect *to* this one rather than
      moving the canonical URL — citations must not point at a URL that 404s.

## 3. Strip AI attribution from public git history — IN PROGRESS

History is rewritten locally in both public repos (`Co-Authored-By: Claude…` and
`Claude-Session:…` removed from every message; trees verified byte-identical;
`pre-strip-backup` tags the old nakedvn HEAD locally). The force-pushes need a
human to run them:

```bash
cd /home/lev/code/Experiments/mdtex && git push --force-with-lease origin main
cd /home/lev/code/Experiments/nakedvn-experiments && git push --force-with-lease origin main
```

- [ ] Push both.
- [ ] **Then repin mdtex**: the rewrite changed its sha, so
      `pyproject.toml` must move from `mdtex@265dac91…` to `mdtex@e15a66b5…`;
      refresh `uv.lock`, re-run the article build, commit.
- [ ] Keep future public-repo commits free of AI trailers.

## 4. arXiv (checklist: `article/SUBMISSION.md`)

- [ ] Submit `article/dist/arxiv-src.tar.gz` — LaTeX source (`main.tex` + 10
      vector figure PDFs; arXiv compiles it), title exactly `Naked Von Neumann:
      VN Entropy is Better and Faster for JEPA`, cs.LG primary + stat.ML
      cross-list, abstract from the front matter. Check arXiv's processing
      preview before announcing.
- [ ] If prompted for cs.LG endorsement, follow the code page (prior cs
      submissions usually auto-qualify).

Optional copy-edit before submitting: the abstract says "the 14 jointly crossed
thresholds" while Figure 10 shows seven threshold rows. Both are right — 14 counts
seed×threshold pairs, 7 counts thresholds — but a reader may try to reconcile them.

## 5. After the arXiv ID is announced

- [ ] `article/src/article.md`: set `citation_arxiv_id: <ID>`; replace the BibTeX
      `note = {arXiv ID pending}` with
      `eprint = {<ID>}, archivePrefix = {arXiv}, primaryClass = {cs.LG}`.
- [ ] `CITATION.cff`: add the identifier (note inside the file); same BibTeX fix
      in the root `README.md`.
- [ ] Rebuild (`build_site.py`, `test_site.py`, `build_latex.py`), redeploy, and
      commit in both this repo and WhiteJepa `frontends/vn-objective-v3` (the
      canonical dev copy).

## 6. Discoverability — blocked on a decision

Nothing public links to `/__naked-vn/`, so Google Scholar's crawler cannot reach
it. arXiv alone will get the paper indexed and onto the author profile; the link
below only decides whether the tearlabs.ai copy is merged as a second version.

- [ ] Decide whether to link the note from a public page. The earlier attempt (a
      blog entry on tearlabs.ai) was reverted and that site is untouched — it
      still advertises an unreleased Qwen3.5 build, which is a separate problem
      to sort out before adding anything to it.
- [ ] Announce (the draft X thread at `WhiteJepa:frontends/vn-objective/release/X.md`
      is stale — rewrite).

## 7. Verify Scholar pickup (~1–3 weeks after the arXiv announcement)

- [ ] Paper appears on Google Scholar (search the exact title).
- [ ] Attached to the author profile (`user=ot6uV9cAAAAJ`) — add manually via
      "add article" if it has not auto-merged.
- [ ] If the tearlabs.ai copy is ever linked publicly, check it merges under the
      same entry ("All N versions"); if not, confirm the live meta tags match the
      arXiv title/author byte-for-byte.
