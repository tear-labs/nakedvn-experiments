# TODO — NakedVN citation & release

The article currently lives at the **hidden path** `https://research.tearlabs.ai/__naked-vn/`
(unlinked, crawlable only if pointed to). That URL is baked into the page's
citation meta tags, the BibTeX block, `CITATION.cff`, and the PDF's snapshot
note — see the URL decision step below before submitting to arXiv.

## 1. Deploy (hidden)

- [x] Deploy the built article to `https://research.tearlabs.ai/__naked-vn/`
      — live 2026-08-04 via a path-scoped Cloudflare Worker route
      (`article/deploy/deploy.sh`; auth: `CLOUDFLARE_API_KEY` in the private
      repo's `.env`, exported as `CLOUDFLARE_API_TOKEN`). The route covers only
      `/__naked-vn*`; the existing app on the subdomain is untouched.
- [x] Host the PDF at `https://research.tearlabs.ai/__naked-vn/naked-vn.pdf`
      (redeploy after rebuilds with `article/deploy/deploy.sh`).
- [x] Verify the live page — all five Highwire `citation_*` tags serve.

## 2. Decide the permanent URL — BEFORE arXiv submission

The arXiv PDF and Comments field will carry whatever URL is in the front
matter at build time. Pick one:

- [ ] **Option A:** keep `__naked-vn` forever (add a redirect from any prettier
      public path later). Nothing to change.
- [ ] **Option B:** the public path will be different (e.g. `/naked-vn/`).
      Then before submitting: update `canonical_url` / `citation_pdf_url` in
      `article/src/article.md` front matter + the BibTeX `url` + `CITATION.cff`,
      rebuild site and PDF, redeploy. Citations should never point at a URL
      that later 404s.

## 3. arXiv (checklist: `article/SUBMISSION.md`)

- [ ] Submit `article/dist/arxiv-src.tar.gz` — LaTeX source (`main.tex` +
      10 vector figure PDFs; arXiv compiles it), title exactly `Naked Von
      Neumann: VN Entropy is Better and Faster for JEPA`, cs.LG primary +
      stat.ML cross-list, abstract from the front matter. Check arXiv's
      processing preview before announcing.
- [ ] If prompted for cs.LG endorsement, follow the code page (prior cs
      submissions usually auto-qualify).

## 4. After the arXiv ID is announced

- [ ] `article/src/article.md`: set `citation_arxiv_id: <ID>`; replace the
      BibTeX `note = {arXiv ID pending}` with
      `eprint = {<ID>}, archivePrefix = {arXiv}, primaryClass = {cs.LG}`.
- [ ] `CITATION.cff`: add the arXiv identifier (note inside the file), and the
      same BibTeX fix in the root `README.md`.
- [ ] Rebuild (`build_site.py`, `test_site.py`, `build_latex.py`), redeploy page
      + PDF, commit, push (both this repo and WhiteJepa
      `frontends/vn-objective-v3`, which is the canonical dev copy).

## 5. Going public

- [ ] Link the article page (and PDF) from the tearlabs.ai homepage with plain
      HTML links — Google Scholar's crawler requires reachability within a few
      link hops; unlinked pages never get crawled.
- [ ] If Option B above: put the redirect in place.
- [ ] Announce (a draft X thread exists at
      `WhiteJepa:frontends/vn-objective/release/X.md`, stale — rewrite).

## 6. Verify Scholar pickup (~1–3 weeks after arXiv announce)

- [ ] The paper appears on Google Scholar (search the exact title).
- [ ] It's attached to the author profile (`user=ot6uV9cAAAAJ`) — add manually
      via "add article" if it hasn't auto-merged.
- [ ] The tearlabs.ai version merges under the same entry (the "All N
      versions" link); if not, re-check the live meta tags match the arXiv
      title/author byte-for-byte.
