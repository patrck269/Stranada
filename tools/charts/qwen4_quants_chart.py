"""Every Qwen4-35B-A3B build on one RTX 3090 (CommieRem): Miata decode and prompt tok/s from a bench_model.py results file.

    python tools/charts/qwen4_quants_chart.py --results <commierem-YYYY-MM-DD.jsonl> [--out docs/media/stranada-qwen4-builds-rtx3090.png]

Reads the SUMMARY rows labelled commierem-miata-std-Strata-Qwen4-35B-<BUILD> (the last row of a label wins), sorts the GGUF builds by
their size on disk (shard 1 + the PLE shard the build reads, from terminal/strata_control/qwen4_family.py), then the measured .strata
builds (the .strata file + PLE-Q4, run on strata-q4-lite) and the two reference rows (llama.cpp b12992 UD-IQ4_XS, and UD-IQ4_XS with
the refusal projection on), each group in its own colour.  A build with no row is drawn as an empty hatched bar with the reason from
UNSUPPORTED.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
from strata_control import qwen4_family  # noqa: E402

PREFIX = "commierem-miata-std-Strata-Qwen4-35B-"
REFERENCES = {   # label -> (bar name, GB on disk)
    "commierem-miata-std-LlamaCpp-Qwen4-35B-IQ4XS-Stock": ("llama.cpp b12992 UD-IQ4_XS", None),
    "commierem-miata-proj-Strata-Qwen4-35B-IQ4XS": ("UD-IQ4_XS, refusal projection on", None),
}
#: builds that are not run, and why (shown as empty bars)
UNSUPPORTED = {"BF16": ("unsupported: the CPU expert layer has no BF16 dot product", 112.8)}


def gb_on_disk(build: str) -> float:
    f = qwen4_family.gguf_files(build)
    return (f["shard1"][1] + f["shard2"][1]) / 1e9


def load(path: Path) -> dict:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if '"summary"' in line:
            s = json.loads(line)["summary"]
            rows[s["label"]] = s
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "stranada-qwen4-builds-rtx3090.png"))
    a = ap.parse_args()
    rows = load(Path(a.results))
    bars = []   # (name, gb, decode, prompt, kind)
    for b in qwen4_family.GGUF_BUILDS:
        s = rows.get(PREFIX + b)
        bars.append((b, gb_on_disk(b), s and s["decode_median"], s and s["prompt_median"], "build" if s else "missing"))
    for b, (why, gb) in UNSUPPORTED.items():
        bars.append((b, gb, None, None, why))
    bars.sort(key=lambda r: r[1])
    for b in qwen4_family.BUILDS:   # Compact / Balanced / Ultra (.strata, strata-q4-lite 0.1.74, PLE-Q4), when measured
        s = rows.get(PREFIX + b)
        if s:   # no prompt bar: strata-q4-lite's prompt timer gives 5-185 tok/s for the same 40-token prompt (TTFT 0.12-0.16 s)
            gb = (qwen4_family.size_of(qwen4_family.build_file(b)) + qwen4_family.size_of(qwen4_family.ple_file("Q4"))) / 1e9
            bars.append((b + " (.strata)", gb, s["decode_median"], None, "strata"))
    for label, (name, gb) in REFERENCES.items():
        s = rows.get(label)
        if s:
            bars.append((name, gb or gb_on_disk("UD-IQ4_XS"), s["decode_median"], s["prompt_median"], "reference"))

    names = ["%s  %.1f GB" % (n, gb) for n, gb, *_ in bars]
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.34 * len(bars) + 1.8), sharey=True)
    colours = {"build": "#3b6ea5", "strata": "#4a9a5b", "reference": "#d08c2a"}
    for ax, col, title in ((axes[0], 2, "decode tok/s (Miata, median of 2)"), (axes[1], 3, "prompt tok/s")):
        top = max((r[col] or 0) for r in bars) or 1
        for i, r in enumerate(bars):
            v, kind = r[col], r[4]
            if v is None:
                ax.barh(i, top, color="none", edgecolor="#999999", hatch="//", linewidth=0.6)
                why = {"missing": "not measured", "strata": "not shown: strata-q4-lite's prompt timer is not reliable"}.get(kind, kind)
                ax.text(top * 0.02, i, why, va="center", fontsize=7, color="#555555")
            else:
                ax.barh(i, v, color=colours[kind])
                ax.text(v, i, " %.0f" % v, va="center", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(bars)), names, fontsize=8)
    axes[0].invert_yaxis()   # once: the axes share y, so the smallest build is on top for both
    fig.suptitle("Every Qwen4-35B-A3B build on one RTX 3090 (24 GB) + 125.6 GiB RAM: Stranada q4_lite engine (.strata: strata-q4-lite 0.1.74), MTP depth 2", fontsize=11)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
