from __future__ import annotations

import json
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit

from build_data import build
from build_site import render_article
from PIL import Image
from serve import SERVE_ALIASES

SITE = Path(__file__).resolve().parents[1]

SECTIONS = [
    "introduction", "objective", "faster", "stronger",
    "geometry", "discussion", "appendix", "references",
]


class Audit(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sections: list[str] = []
        self.ids: set[str] = set()
        self.paragraphs = 0
        self.list_items = 0
        self.figcaptions = 0
        self.anchors: list[str] = []
        self.local_paths: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        identifier = values.get("id", "")
        href = values.get("href", "")
        src = values.get("src", "")
        if identifier:
            self.ids.add(identifier)
        if tag == "section":
            self.sections.append(identifier)
        if tag == "p":
            self.paragraphs += 1
        if tag == "li":
            self.list_items += 1
        if tag == "figcaption":
            self.figcaptions += 1
        if tag == "a" and href.startswith("#"):
            self.anchors.append(href[1:])
        for candidate in (href, src):
            parsed = urlsplit(candidate)
            if (
                candidate
                and not parsed.scheme
                and not parsed.netloc
                and parsed.path
                and not parsed.path.startswith("#")
            ):
                self.local_paths.add(parsed.path)


def close(actual: float, expected: float, tolerance: float = 0.006) -> None:
    assert abs(actual - expected) < tolerance, (actual, expected)


def check_data() -> None:
    data = build()
    committed = json.loads((SITE / "data" / "results.json").read_text())
    assert committed == data

    assert [round(value) for value in data["headline"]["epoch_speed"]] == [3, 6]
    assert [round(value, 2) for value in data["headline"]["gpu_speed"]] == [2.15, 4.62]
    close(data["headline"]["imagenette_gain_points"], 13.10)
    assert data["headline"]["wins"] == 8
    assert all(
        pair["VN"] > pair["SIGReg"]
        for model in data["image_results"].values()
        for pair in model.values()
    )

    for arm in ("SIGReg", "VN"):
        for point in data["curves"][arm]:
            assert point["eff_rank"] > 0 and point["norm_eff_rank"] > 0
        spectrum = data["spectra"]["eigenvalues"][arm]
        assert len(spectrum) == 512
        assert min(spectrum) > 0
        for seed in ("0", "1", "2"):
            assert len(data["geometry"]["points"][arm][seed]) == 512
        pareto = data["pareto"][arm]
        assert len(pareto) == 11
        assert all(
            late["gpu_seconds"] > early["gpu_seconds"]
            for early, late in pairwise(pareto)
        )
    close(data["spectra"]["audit"]["VN"]["eff_rank"], 326.36, 0.1)
    close(data["spectra"]["audit"]["SIGReg"]["eff_rank"], 38.90, 0.1)

    assert len(data["speedups"]) == 24
    epochs = [row["epochs"] for row in data["speedups"]]
    gpu = [row["gpu"] for row in data["speedups"]]
    assert [round(min(epochs)), round(max(epochs))] == [3, 6]
    assert [round(min(gpu), 2), round(max(gpu), 2)] == [2.15, 4.62]

    for label, value in data["projector"]["MLP"].items():
        assert value > data["projector"]["Naked"][label]
    close(data["projector"]["MLP"]["C10 p100"], 0.9017)
    close(data["projector"]["Naked"]["C100 probe"], 0.4263)
    if "exp31" in data:
        exp31 = data["exp31"]
        assert exp31["seeds"] == 3 and exp31["epochs"] == 80
        assert len(exp31["tta"]) == 8
        assert all(
            arm["n"] == 3 and arm["lower_bound_gpu_hours"] > 0
            for point in exp31["tta"]
            for arm in point["arms"].values()
        )
        close(exp31["final"]["VN"]["ridge"], 0.6534666419029236)
        close(exp31["final"]["SIGReg"]["ridge"], 0.5150666435559591)
        close(exp31["final"]["VN"]["knn20"], 0.6572)
        close(exp31["final"]["SIGReg"]["knn20"], 0.5333333333333333)
        assert exp31["joint_crossings"] == 14
        close(exp31["gpu_speedup_range"][0], 1.8738560675903644)
        close(exp31["gpu_speedup_range"][1], 3.8248787180605053)
        assert exp31["ddp"]["status"] in {"accepted", "failed"}
        if exp31["ddp"]["status"] == "accepted":
            assert exp31["ddp"]["world_size"] == 2
            assert exp31["ddp"]["fp32_rel_diff"] < 1e-5
            assert exp31["ddp"]["fp64_rel_diff"] < 1e-9
        else:
            assert exp31["ddp"]["stage"] == "equivalence"
            assert "watchdog" in exp31["ddp"]["reason"].lower()
        assert len(data["provenance"]) == 13
    else:
        assert len(data["provenance"]) == 10


def check_html() -> None:
    committed = (SITE / "index.html").read_text()
    assert render_article() == committed, (
        "committed index.html is stale — run build_site.py after editing src/"
    )
    for unrelated_comparison in ("BYOL", "SwAV", "mid-table"):
        assert unrelated_comparison not in committed, unrelated_comparison
    evidence_root = (
        "https://github.com/tear-labs/nakedvn-experiments/tree/main/"
        "experiments/"
    )
    for experiment in (
        "Exp1--cifar-vn-objective-swap",
        "Exp3--projector-removal-ablation",
        "Exp19--imagenette-vit-gpu-pipeline",
        "Exp29--sigreg-distribution-audit",
        "Exp30--measured-2d-geometry",
        "Exp31--imagenet100-vit-time-to-quality",
    ):
        assert committed.count(f'href="{evidence_root}{experiment}"') == 1
    assert "@techreport{Stambler_Naked_Von_Neumann_2026," in committed
    assert "@misc{stambler2026nakedvn," not in committed
    assert 'data-editor-note=' not in committed, "draft editor note remains"
    assert "EDITOR NOTE — REMOVE BEFORE PUBLICATION." not in committed
    assert 'class="compare"' not in committed, "objective comparison table remains"
    audit = Audit()
    audit.feed(committed)
    assert audit.sections == SECTIONS, audit.sections
    assert audit.paragraphs >= 18, audit.paragraphs
    assert audit.list_items >= 30, audit.list_items
    assert audit.figcaptions >= 10, audit.figcaptions
    required = {
        "main", *SECTIONS,
        "spectrum", "curve-chart", "speedup-chart", "pareto-chart",
        "result-bars", "pca-sigreg", "pca-vn",
        "eigenspectrum-chart", "rank-chart", "provenance",
        "naked-bars", "in100-chart",
        *(f"fig-{index}" for index in range(1, 11)),
        *(f"ref-{index}" for index in range(1, 19)),
    }
    assert required <= audit.ids, required - audit.ids
    cited = {target for target in audit.anchors if target.startswith("ref-")}
    assert cited == {f"ref-{index}" for index in range(1, 19)}, cited
    for target in audit.anchors:
        assert target in audit.ids, target
    for path in audit.local_paths:
        target = SERVE_ALIASES.get("/" + path, SITE / path)
        assert target.is_file(), path
    with Image.open(SITE / "assets" / "og.png") as image:
        assert image.size == (1200, 630)
    assert SERVE_ALIASES == {
        "/naked-vn.pdf": SITE / "dist" / "naked-vn.pdf",
    }


def main() -> None:
    check_data()
    check_html()
    print("v3 site audit passed")


if __name__ == "__main__":
    main()
