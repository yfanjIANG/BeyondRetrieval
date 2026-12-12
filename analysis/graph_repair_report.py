"""Statistics and figures for the repaired-graph study (reads graph_repair.py outputs by path).

Adds what the summary does not hold: Holm-adjusted p-values for the five variants
against grep, task-level reach (16 multi-file tasks), the main variant at every K,
and two figures (reach vs cost; what the original edges encode).

Usage (from the repository root):
    uv run --with matplotlib python -I analysis/graph_repair_report.py results/graph_repair
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, MUTED, INK, INK2, GRID, SURFACE = ("#2a78d6", "#eb6834", "#1baf7a", "#898781", "#0b0b0b",
                                                      "#52514e", "#e1e0d9", "#fcfcfb")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 9.5})


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down adjustment."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[key]))
        out[key] = round(running, 4)
    return out


def main(argv: List[str]) -> int:
    base = Path(argv[1])
    summary = json.loads((base / "summary.json").read_text())
    rows = json.loads((base / "rows.json").read_text())
    variants = [k[: -len("|k3")] for k in summary["paired_58"] if k.endswith("|k3")]
    stats: Dict[str, object] = {}
    for block in ("paired_58", "paired_without_dunder"):
        b = summary[block]
        raw = {v: b[f"{v}|k3"]["vs_grep_only_graph_only_grep_p"][2] or 1.0 for v in variants}
        stats[block] = {"holm_vs_grep_k3": holm(raw), "raw_vs_grep_k3": raw}
    paired = [r for r in rows if r["in_original"]]
    tasks = sorted({r["task"] for r in paired})
    stats["task_level_k3"] = {"tasks": len(tasks), **{
        name: sum(any(r[name] for r in paired if r["task"] == t) for t in tasks)
        for name in ["original", "grep"] + [f"{v}|k3" for v in variants]}}
    main_v = "R5 + dunder seeds query their class"
    stats["main_variant_by_k"] = {k: {key: summary["paired_58"][f"{main_v}|k{k}"][key] for key in
                                      ("reach", "mean_other_files_returned", "expected_reach_by_chance",
                                       "vs_grep_only_graph_only_grep_p")} for k in summary["k_values"]}
    (base / "report_stats.json").write_text(json.dumps(stats, indent=1) + "\n")

    fig_dir = base / "figures"
    fig_dir.mkdir(exist_ok=True)
    b = summary["paired_58"]
    points = [("original graph", b["original"], BLUE), ("grep", b["grep"], MUTED)] + [
        (v.split(" ", 1)[0], b[f"{v}|k3"], AQUA) for v in variants]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for label, v, color in points:
        p, lo, hi = v["reach_ci"]
        x = v["mean_other_files_returned"]
        ax.plot([x, x], [lo, hi], color=color, linewidth=1)
        ax.plot(x, p, "o", color=color, markersize=6, markeredgecolor=SURFACE)
        ax.plot(x, v["expected_reach_by_chance"] / b["n"], "x", color=color, markersize=5)
        ax.annotate(label, (x, p), textcoords="offset points", xytext=(6, -3), fontsize=7.5, color=INK)
    ax.set_xlabel("mean other source files returned per query")
    ax.set_ylabel("seeds reaching another patch file")
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Reach vs cost, 58 patch symbols (o observed, x chance)")
    fig.savefig(fig_dir / "figure-01-reach-vs-cost.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    labels = ["calls forward", "calls reversed", "inherits", "reference", "imports", "no typed relation"]
    colors = [BLUE, "#86b6ef", ORANGE, AQUA, "#6250d6", MUTED]
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    for yi, (repo, counts) in enumerate(summary["original_edges_in_typed_terms"].items()):
        total, left = sum(counts.values()), 0.0
        for label, color in zip(labels, colors):
            share = counts.get(label, 0) / total
            ax.barh(yi, share, left=left, color=color, edgecolor=SURFACE, linewidth=2,
                    label=label if yi == 0 else None)
            if share > 0.06:
                ax.text(left + share / 2, yi, f"{share:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if color not in ("#86b6ef",) else INK)
            left += share
    ax.set_yticks(range(len(summary["original_edges_in_typed_terms"])),
                  [r.split("/")[-1] for r in summary["original_edges_in_typed_terms"]])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    ax.set_title("What the original 'calls' edges encode (typed graph, same commits)")
    fig.savefig(fig_dir / "figure-02-original-edge-composition.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
