"""Generate the paper's figures from the run data in runs/ and the outputs in results/.

Usage (from the repository root):
    uv run --with pubfig --with matplotlib --with SciencePlots==2.2.2 python -I analysis/make_figures.py . paper/figures

Each figure is written as PNG (Kaggle) and PDF (the LaTeX version).
Figures: 1 overview (separate evidence panels, without causal arrows), 2 code-graph audit,
3 line agreement and scope-hint uptake, 4 evaluation reliability. Inputs are read by path,
never imported: runs/graph_tools/summary.json and results/{graph_repair/,
graph_hops, graph_task_tests, issue_names_file, localization_agreement, hunk_agreement,
core_numbers, hint_uptake, leaderboard_noise}.json.

Figures use publication export sizing; verify final label sizes after two-column scaling.
Style: SciencePlots axes with pubfig publication export (sans-serif fonts), inward ticks,
boxed axes and thin lines, drawn at two-column width.
Colors from the SciencePlots cycle: 31B = blue, E4B = orange; provided graph = green,
rebuilt graph = purple, grep = dark grey (filled marker = one hop, open = two hops);
resolved = orange, failed = light grey. Counts sit in a right-aligned column.
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: E402,F401  registers the "science" styles
from pubfig import save_figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, AMBER, TEAL, DTEAL, SLATE = "#0C5DA5", "#E69F00", "#009E73", "#8064A2", "#474747"
RESOLVED, FAILED = AMBER, "#DCDCDC"
INK, INK2, MUTED, GRID, AXIS, SURFACE, FAINT = "#111111", "#474747", "#9E9E9E", "#E6E6E6", "#474747", "#FFFFFF", "#F3F3F3"
WIDTH = 7.0  # inches, two-column width
Z_SUM = 1.6448536 + 0.8416212
REPAIRED = "R5 + dunder seeds query their class|k3"  # main variant of results/graph_repair

plt.style.use(["science", "no-latex"])
plt.rcParams.update({
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42,
})


def save(fig, out: Path, name: str) -> None:
    """Write the figure as PNG (Kaggle) and vector PDF (LaTeX), then close it."""
    width, height = fig.get_size_inches()
    for suffix in ("png", "pdf"):
        save_figure(fig, out / f"{name}.{suffix}", width=float(width * 25.4),
                    height_mm=float(height * 25.4), raster_dpi=400)
    plt.close(fig)


def wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson score interval."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path: Path) -> Dict:
    return json.loads(path.read_text())


def chance(n_files: int, n_targets: int, n_returned: int) -> float:
    """Same formula as graph_repair.chance (repeated: `python -I` puts no script dir on sys.path)."""
    if n_returned <= 0 or n_targets <= 0:
        return 0.0
    if n_returned > n_files - n_targets:
        return 1.0
    return 1.0 - math.comb(n_files - n_targets, n_returned) / math.comb(n_files, n_returned)


def fig1_overview(root: Path, out: Path) -> None:
    """Independent evidence panels; different task sets are never connected as a funnel."""
    gt = load(root / "results/graph_task_tests.json")
    audit = load(root / "runs/graph_tools/summary.json")
    coverage = audit["coverage"]["fastapi/fastapi"]
    async_present, async_total = (sum(coverage[k][v] for k in ("async function", "async method"))
                                  for v in ("present", "total"))
    hunk = load(root / "results/hunk_agreement.json")
    loc = load(root / "results/localization_agreement.json")["runs"]
    missed = hunk["breakdown"]["exact_lines"]["partial_coverage_k0"]
    missed_other = hunk["breakdown"]["other_file_or_no_edit"]
    near = hunk["breakdown"]["same_file_elsewhere"]
    line_miss_failures = sum(v["runs"] - v["resolved"] for v in (missed, near))
    line_miss_failures += missed_other["runs"] - missed_other["no_source_edit"]["runs"]
    full = hunk["breakdown"]["exact_lines"]["full_coverage_k0"]
    flips = load(root / "results/core_numbers.json")["D18_vs_D20"]["flips"]
    file_agree = sum(loc[run]["agree"] for run in ("D18", "D20"))
    file_runs = sum(loc[run]["runs"] for run in ("D18", "D20"))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.05))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, 3.05)
    ax.axis("off")
    panels = [
        ("Representation fidelity | RQ1", "T14: 20 commits, FastAPI + rich",
         f"Async definitions present: {async_present}/{async_total} in FastAPI\n"
         "Symmetric, type-erased relations; ambiguous lookup", TEAL),
        ("Incremental retrieval | RQ1", "T14: 58 seeds, 16 multi-file tasks",
         f"Standalone reach: graph {gt['reach']['original']}, grep {gt['reach']['grep']}, "
         f"rebuilt {gt['reach'][REPAIRED]}\n"
         "Original + grep: 38 seeds / 11 tasks\nAdding rebuilt graph: +3 seeds / +1 task", DTEAL),
        ("Patch granularity | RQ2", "OOD-45: 37 tasks solved by 31B",
         f"Any-file agreement: {file_agree}/{file_runs} E4B runs\n"
         f"First run: {line_miss_failures}/20 failures miss passing-patch lines\n"
         f"Alternative correct fixes: {17 - full['resolved']} pass without full line overlap", AMBER),
        ("Evaluation reliability | RQ3–RQ4", "OOD-45: 44-task evaluations",
         "Agent-side pytest fails: 24/27 bare calls (pre-fix)\n"
         "Reviewer calls a tool: 21/44 runs (post-fix)\n"
         f"Unchanged E4B outcomes flip: {flips}/44 (pre-fix)", BLUE),
    ]
    w, h = (WIDTH - 0.28) / 2, 1.27
    for i, (title, population, body, color) in enumerate(panels):
        x, y = 0.02 + (i % 2) * (w + 0.24), 1.64 if i < 2 else 0.16
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=FAINT, edgecolor=GRID, linewidth=0.5))
        ax.plot([x + 0.03, x + w - 0.03], [y + h, y + h], color=color, linewidth=2)
        ax.text(x + 0.12, y + h - 0.13, title, va="top", fontsize=9.2, fontweight="bold")
        ax.text(x + 0.12, y + h - 0.38, population, va="top", fontsize=8.2, color=INK2)
        ax.text(x + 0.12, y + h - 0.65, body, va="top", fontsize=8.2, linespacing=1.45, color=INK2)
    save(fig, out, "fig1_overview")


def mini_graph(ax, cx: float, title: str, typed: bool) -> None:
    """A five-node sketch: the provided graph (symmetric `calls`, no async node) vs the typed parse."""
    nodes = {"module": (cx, 2.6), "A": (cx - 0.7, 1.75), "A.__init__": (cx - 0.7, 0.6),
             "f()": (cx + 0.7, 1.75), "async g()": (cx + 0.7, 0.6)}
    edges = [("module", "A", "contains", (-0.1, 0.08), "right"), ("A", "A.__init__", "contains", (-0.08, 0.0), "right"),
             ("A.__init__", "f()", "calls", (0.0, -0.22), "left"), ("f()", "async g()", "calls", (0.06, 0.05), "left"),
             ("A", "f()", "refers", (-0.2, 0.12), "left")]  # label anchor offset from the edge midpoint
    for a, b, kind, (dx, dy), ha in edges:
        if not typed and "async" in b:
            continue
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        color = {"contains": MUTED, "calls": TEAL, "refers": DTEAL}[kind] if typed else TEAL
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if typed else "<|-|>", mutation_scale=6,
                                     color=color, linewidth=0.8, shrinkA=6, shrinkB=6))
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, kind if typed else "calls", fontsize=7, color=INK2,
                ha=ha, va="center")
    for name, (x, y) in nodes.items():
        missing = not typed and "async" in name
        ax.scatter([x], [y], s=34, facecolor=SURFACE if missing else FAINT, edgecolor=MUTED if missing else INK2,
                   linewidth=0.7, linestyle="--" if missing else "-", zorder=3)
        label = name + ("\n(absent)" if missing else "")
        if name == "module":
            ax.text(x, y + 0.16, label, fontsize=7, ha="center", va="bottom", color=INK)
        elif name in ("A", "f()"):
            side = -1 if name == "A" else 1
            ax.text(x + side * 0.14, y, label, fontsize=7, ha="right" if side < 0 else "left", va="center", color=INK)
        else:
            ax.text(x, y - 0.16, label, fontsize=7, ha="center", va="top", color=INK2 if missing else INK)
    ax.text(cx, 3.2, title, fontsize=7.5, fontweight="bold", ha="center", color=INK)


def fig2_graph(root: Path, out: Path) -> None:
    """Code-graph audit: (a) structure sketch, (b) presence and lookup, (c) reach vs cost with chance."""
    s = load(root / "runs/graph_tools/summary.json")
    rep = load(root / "results/graph_repair/summary.json")
    hops = load(root / "results/graph_hops.json")["summary"]
    rows = [r for r in load(root / "results/graph_repair/rows.json") if r["in_original"]]
    fa, res = s["coverage"]["fastapi/fastapi"], s["resolution"]
    sym = [sum(v[k] for v in rep["original_edge_symmetry"].values()) for k in ("with_reverse", "edges")]
    fig = plt.figure(figsize=(WIDTH, 3.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.15, 1.0], wspace=0.42, hspace=0.55)
    sub = gs[0, 0].subgridspec(1, 2, wspace=0.0)
    ax1, ax1b = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    for ax, title, typed in ((ax1, "Provided graph", False), (ax1b, "Typed parse (ours)", True)):
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-0.45, 3.55)
        ax.axis("off")
        mini_graph(ax, 0.0, title, typed=typed)
    ax1.text(-1.2, -0.38, f"non-containment edges: symmetric 'calls'\n({sym[0]:,} of {sym[1]:,} stored both ways)",
             fontsize=7, color=INK2, va="top")
    ax1.set_title("(a) What the provided graph keeps", pad=2)
    ax2 = fig.add_subplot(gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 0.25], wspace=0.0)[0])  # room for counts
    sync = [sum(fa[k][f] for k in ("class", "function", "method")) for f in ("present", "total")]
    asyn = [fa["async function"][f] + fa["async method"][f] for f in ("present", "total")]
    bars = [("sync defs present", *sync), ("async defs present", *asyn),
            ("full-path lookup", res["in_graph:full"]["own_node"], res["in_graph:full"]["n"]),
            ("Class.method lookup", res["in_graph:class_method"]["own_node"], res["in_graph:class_method"]["n"]),
            ("bare dunder lookup", res["in_graph_dunder:bare"]["own_node"], res["in_graph_dunder:bare"]["n"])]
    ys = list(range(len(bars)))[::-1]
    for yi, (_label, k, n) in zip(ys, bars):
        lo, hi = wilson(k, n)
        ax2.barh(yi, k / n, height=0.42, color=TEAL)
        ax2.plot([lo, hi], [yi, yi], color=INK2, linewidth=0.6)
        ax2.annotate(f"{k:,}/{n:,}", (1.0, yi), xycoords=("axes fraction", "data"), textcoords="offset points",
                     xytext=(44, 0), va="center", ha="right", fontsize=7, color=INK2)
    ax2.set_yticks(ys, [b[0] for b in bars])
    ax2.set_xlim(0, 1.04)
    ax2.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    ax2.tick_params(axis="y", which="both", length=0)
    ax2.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax2.set_title("(b) Present and correctly resolved")
    ax3 = fig.add_subplot(gs[:, 1])
    ks = list(range(1, 41))
    ax3.plot(ks, [sum(chance(r["n_source_files"], len(r["others"]), k) for r in rows) for k in ks],
             color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    ax3.text(17, 12, "random files,\nsame count", fontsize=7, color=INK2, ha="center")
    grep = {"reach": hops["grep"]["reach"], "mean_other_files": rep["paired_58"]["grep"]["mean_other_files_returned"]}
    pts = [("graph {k}", hops["provided_1hop"], TEAL, True, (6, -6), "left"),
           ("graph,\n2 hops {k}", hops["provided_2hop"], TEAL, False, (6, -4), "left"),
           ("grep {k}", grep, SLATE, True, (-5, 9), "right"),
           ("rebuilt {k}", hops["repaired_1hop"], DTEAL, True, (-46, 5), "left"),
           ("rebuilt, 2 hops {k}", hops["repaired_2hop"], DTEAL, False, (-70, 5), "left"),
           ("same package {k}", hops["same_package"], MUTED, False, None, "right")]  # placed top right with a leader
    for label, v, color, filled, offset, ha in pts:
        x, k = v["mean_other_files"], v["reach"]
        lo, hi = wilson(k, 58)
        ax3.plot([x, x], [lo * 58, hi * 58], color=color, linewidth=0.7)
        ax3.scatter([x], [k], s=22, facecolor=color if filled else SURFACE, edgecolor=color, linewidth=1.0, zorder=3)
        if offset is None:  # no free space beside the point: label in the empty top-right corner, with a leader
            ax3.annotate(label.format(k=k), (x, k), xytext=(43, 56), textcoords="data", fontsize=7, color=INK,
                         ha=ha, va="center", arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6,
                                                         "shrinkA": 2, "shrinkB": 4})
            continue
        ax3.annotate(label.format(k=k), (x, k), textcoords="offset points", xytext=offset, fontsize=7, color=INK,
                     ha=ha, va="center", linespacing=1.15)
    ax3.set_xscale("log")
    ax3.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    ax3.minorticks_off()
    ax3.set_xlim(0.9, 45)
    ax3.set_ylim(0, 58)
    ax3.set_xlabel("other files returned per query (mean)")
    ax3.set_ylabel("seeds reaching another patch file (of 58)")
    ax3.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax3.set_title("(c) Reach versus cost")
    save(fig, out, "fig2_graph_study")


def fig3_decoupling(root: Path, out: Path) -> None:
    """Final-patch agreement (37 selected tasks) and scope hints (32-task paired comparison)."""
    hunk = load(root / "results/hunk_agreement.json")
    b = hunk["breakdown"]
    exact, off = b["exact_lines"], b["other_file_or_no_edit"]
    no_edit = off["no_source_edit"]["runs"]
    rows = [("All 31B-changed lines", exact["full_coverage_k0"]),
            ("Some 31B-changed lines", exact["partial_coverage_k0"]),
            ("Same file, 11–485 lines away", b["same_file_elsewhere"]),
            ("Overwrites the module", b["module_overwrite"]),
            ("Edits another file", {"runs": off["runs"] - no_edit, "resolved": off["resolved"]}),
            ("No source edit", {"runs": no_edit, "resolved": 0})]
    if sum(r[1]["runs"] for r in rows) != hunk["tasks_solved_by_31B"]:
        raise ValueError("Fig. 3a rows do not partition the runs")
    hint = load(root / "results/hint_uptake.json")["summary"]
    fig = plt.figure(figsize=(WIDTH, 2.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.8)
    ax1 = fig.add_subplot(gs[0])
    ys = list(range(len(rows)))[::-1]
    for yi, (_label, r) in zip(ys, rows):
        ok, bad = r["resolved"], r["runs"] - r["resolved"]
        ax1.barh(yi, ok, height=0.5, color=RESOLVED, label="resolved" if yi == ys[0] else None)
        ax1.barh(yi, bad, left=ok, height=0.5, color=FAILED, label="failed" if yi == ys[0] else None)
        ax1.annotate(f"{ok} / {r['runs']}", (1.0, yi), xycoords=("axes fraction", "data"), textcoords="offset points",
                     xytext=(50, 0), va="center", ha="right", fontsize=7.5, color=INK2)
    ax1.annotate("resolved / runs", (1.0, len(rows) - 0.62), xycoords=("axes fraction", "data"),
                 textcoords="offset points", xytext=(50, 0), va="bottom", ha="right", fontsize=7.5, color=MUTED)
    ax1.set_ylim(-0.6, len(rows) - 0.25)
    ax1.set_yticks(ys, [r[0] for r in rows])
    ax1.tick_params(axis="y", which="both", length=0)
    ax1.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax1.set_xlim(0, 17.6)
    ax1.set_xticks([0, 5, 10, 15])
    ax1.set_xlabel("first E4B run, 37 tasks solved by 31B")
    ax1.legend(loc="lower right", fontsize=7.5, handlelength=1.2)
    ax1.set_title("(a) Final-patch line agreement")
    ax1.tick_params(labelsize=7.5)
    ax2 = fig.add_subplot(gs[1])
    for yi, (label, key) in enumerate((("Edits a hinted scope", "scope_uptake"), ("Resolves task", "resolved"))):
        values = [hint[arm][key]["runs"] if key == "scope_uptake" else hint[arm][key]
                  for arm in ("a18", "a27")]
        for j, (value, color, name) in enumerate(zip(values, (SLATE, DTEAL), ("baseline", "scope hint"))):
            y = 1 - yi + (0.13 if j == 0 else -0.13)
            ax2.barh(y, value, height=0.2, color=color, label=name if yi == 0 else None)
            ax2.text(value + 0.7, y, f"{value}/32", fontsize=8, va="center")
    ax2.set_yticks([1, 0], ["Edits a\nhinted scope", "Resolves\ntask"])
    ax2.tick_params(axis="y", which="both", length=0)
    ax2.tick_params(labelsize=7.5)
    ax2.set_xlim(0, 33)
    ax2.set_xticks([0, 8, 16, 24, 32])
    ax2.set_ylim(-0.55, 1.65)
    ax2.set_xlabel("separate paired comparison, 32 tasks")
    ax2.set_title("(b) Hint rarely changes targeting")
    ax2.legend(loc="upper right", fontsize=7.3)
    save(fig, out, "fig3_decoupling")


def fig4_reliability(root: Path, out: Path) -> None:
    """Two runs of one configuration as a 2x2 table (a); MDE versus runs per arm (b)."""
    c = load(root / "results/core_numbers.json")["D18_vs_D20"]
    sd_dev = math.sqrt(c["flips"])  # unrounded, so MDE(1) = 8.2, not 8.3 from sd 3.32
    sd_lb = load(root / "results/leaderboard_noise.json")["main_two_31B_bundles"]["two_score_difference_sd"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw={"wspace": 0.5, "width_ratios": [0.72, 1.28]})
    cells = [[c["both"], c["D18_only"]], [c["D20_only"], c["neither"]]]
    for i in range(2):
        for j in range(2):
            flip = i != j
            ax1.add_patch(plt.Rectangle((j + 0.03, 1 - i + 0.03), 0.94, 0.94, facecolor="#FDE7C7" if flip else FAINT,
                                        edgecolor="none"))
            ax1.text(j + 0.5, 1.5 - i, str(cells[i][j]), ha="center", va="center", fontsize=13,
                     fontweight="bold", color="#92400E" if flip else INK)
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 2)
    ax1.set_aspect("equal")
    ax1.set_xticks([0.5, 1.5], ["passed", "failed"])
    ax1.set_yticks([1.5, 0.5], ["passed", "failed"])
    ax1.set_xlabel("second run")
    ax1.set_ylabel("first run")
    ax1.tick_params(which="both", length=0)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.text(1.0, -0.62, f"{c['flips']} of 44 tasks flip ($F_\\Delta$ = {c['flips']})", ha="center", fontsize=7,
             color=INK2)
    ax1.set_title("(a) Unchanged E4B, pre-fix pair")
    rs = list(range(1, 21))
    for sd, color, label in ((sd_dev, AMBER, f"E4B dev, pre-fix pair, $\\sigma_\\Delta$ = {sd_dev:.2f}"),
                             (sd_lb, BLUE, f"31B leaderboard [24], $\\sigma_\\Delta$ = {sd_lb:.2f}")):
        ax2.plot(rs, [Z_SUM * sd / math.sqrt(r) for r in rs], color=color, linewidth=1.3, label=label)
    for r in (1, 8):
        v = Z_SUM * sd_dev / math.sqrt(r)
        ax2.plot([r, r], [0, v], color=AMBER, linewidth=0.6, linestyle=(0, (3, 2)))
        ax2.plot([0, r], [v, v], color=AMBER, linewidth=0.6, linestyle=(0, (3, 2)))
        ax2.plot(r, v, "o", color=AMBER, markersize=3.6, markeredgecolor=SURFACE, markeredgewidth=0.6)
        ax2.annotate(f"r = {r}: {v:.1f} tasks", (r, v), textcoords="offset points", xytext=(8, 5) if r == 1 else (-4, -4),
                     ha="left" if r == 1 else "right", va="bottom" if r == 1 else "top", fontsize=7, color=INK)
    ax2.set_xlabel("runs per arm, r")
    ax2.set_ylabel("minimum detectable effect (tasks)")
    ax2.set_xlim(0, 20.5)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_ylim(0, 10)
    ax2.legend(loc="upper right")
    ax2.set_title("(b) Detectable effect (one-sided α = 0.05, power 0.8)")
    save(fig, out, "fig4_reliability")


def main(argv: List[str]) -> int:
    root, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig1_overview(root, out)
    fig2_graph(root, out)
    fig3_decoupling(root, out)
    fig4_reliability(root, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
