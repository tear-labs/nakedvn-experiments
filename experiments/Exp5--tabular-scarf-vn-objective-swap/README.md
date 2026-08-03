# Exp5 — CoverType/SCARF VN Objective Swap

Single-seed internal screen using the mature CoverType setup with four SCARF
views. Every arm shares the 512-dimensional MLP backbone, discarded
`2048→512` projector, splits, view stream, optimizer, and frozen readouts.

```bash
bash run_smoke.sh
bash run_microbench.sh
bash run_screen.sh           # six detached cells, hard reservation cap $10
bash fetch_results.sh
```

Primary metric is the 100% frozen ridge probe. The collector also reports
1%/10% probes, cosine kNN-20, collapse diagnostics, timing, and cost. If the
microbenchmark is GPU-starved, do not launch the grid; use the documented CPU
fallback instead.

