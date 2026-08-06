# Exp6 — Speech Commands VN Objective Swap

Single-seed internal audio screen on Speech Commands v0.02. A raw-waveform
M5-style encoder and discarded MLP projector are shared across VN, SIGReg, and
alignment-only. Labels are unused during SSL and only enter frozen evaluation.

```bash
bash run_smoke.sh
bash run_microbench.sh
bash run_screen.sh           # six detached cells, hard reservation cap $30
bash fetch_results.sh
```

The downloader verifies SHA-256
`af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`
and honors the official train/validation/test lists. Primary metric is frozen
35-way top-1; kNN-20, rank/std, timing, and cost are secondary.

