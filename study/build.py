"""Rebuild the two figures and the report from checked-in measurements.

Run with Python 3.11+ and matplotlib 3.8+ from any directory.
"""
import csv
from pathlib import Path
from statistics import mean, median
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "results"
INK, GRAY, RULE = "#192F46", "#425A70", "#CED9DE"
TEAL, RUST, PALE = "#006F69", "#B24623", "#EDF4F5"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "axes.edgecolor": RULE,
                     "xtick.color": GRAY, "ytick.color": GRAY})


def read(path):
    with (DATA / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def label(f, x, y, s, size=12, color=INK, bold=False, align="left", **kw):
    return f.text(x, y, s, fontsize=size, color=color, ha=align, va="top",
                  weight="bold" if bold else "normal", **kw)


def chart(title, note):
    f = plt.figure(figsize=(10, 4.2))
    label(f, .03, .96, title, 17, INK, True)
    label(f, .03, .86, note, 11.5, GRAY)
    return f


def axis(f, box):
    ax = f.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.grid(axis="x", color=RULE, lw=.65)
    ax.set_axisbelow(True)
    return ax


def report(name, pages):
    with PdfPages(OUT / (name + ".pdf"), metadata={
        "Title": pages[0][0], "Author": "Yifan Jiang",
        "CreationDate": None, "ModDate": None}) as pdf:
        for number, (title, dek, plot, sections, sources) in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.5, 11))
            label(fig, .069, .951, name.upper() + "    /    RESEARCH NOTE", 9, TEAL, True)
            label(fig, .93, .951, "YIFAN JIANG     /     %02d" % number, 9, GRAY, True, "right")
            label(fig, .067, .91, title, 20, INK, True)
            label(fig, .069, .859, textwrap.fill(dek, 89), 11.6, GRAY, linespacing=1.36)
            panel = fig.add_axes([.048, .513, .904, .294])
            panel.imshow(plt.imread(OUT / (plot + ".png")))
            panel.axis("off")
            y = .488
            for heading, body in sections:
                label(fig, .069, y, heading, 12, TEAL, True)
                lines = textwrap.wrap(body, 96, break_on_hyphens=False)
                label(fig, .069, y-.026, "\n".join(lines), 10.5, linespacing=1.37)
                y -= .046 + .018 * len(lines)
            assert y > .055, (name, y)
            label(fig, .069, .057, "DATA    /    " + sources, 8.3, GRAY)
            label(fig, .069, .036, "github.com/yfanjIANG/" + name, 8.3, TEAL,
                  url="https://github.com/yfanjIANG/" + name)
            pdf.savefig(fig)
            plt.close(fig)


def repairs():
    rows = read("repair.csv")
    arms = []
    for cap in ["8192", "16384"]:
        for policy in ["baseline", "harness_v2_repair"]:
            cases = [r for r in rows if r["arm"] == policy and r["limit"] == cap]
            results = {r["instance_id"]: r["outcome"] for r in cases}
            assert len(cases) == len(results) == 32
            tokens = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in cases)
            arms.append((results, tokens))
    before, after = [a[0] for a in arms[2:]]
    assert before.keys() == after.keys()
    assert all(after[k] == "pass" for k in before if before[k] == "pass")
    assert sum(after[k] == "pass" for k in before if before[k] in ("parse_fail", "apply_fail")) == 2
    f = chart("Where the 32 edits ended up", "Gemma 4 31B   /   Each row uses the same issues and source windows.")
    ax = axis(f, [.196, .194, .616, .52])
    ax.grid(False)
    for y, (cases, tokens) in zip([3.35, 2.35, 1, 0], arms):
        counts = [sum(v == k for v in cases.values()) for k in ("pass", "pytest_fail")]
        counts.append(32 - sum(counts))
        left = 0
        for n, color in zip(counts, [TEAL, INK, RUST]):
            if n:
                ax.barh(y, n, height=.70, left=left, color=color, edgecolor="white")
                ax.text(left+n/2, y, str(n), color="white", weight="bold",
                        ha="center", va="center", size=12)
            left += n
        ax.text(33, y, f"{tokens:,}", va="center", color=GRAY, size=12)
    ax.set(xlim=(0,32), ylim=(-.55,3.9), xticks=[])
    ax.set_yticks([3.35,2.35,1,0], ["8K   Single", "8K   Repair v2.0", "16K   Single", "16K   Repair v2.1"])
    label(f,.197,.762,"PASSED",10,TEAL,True)
    label(f,.343,.762,"FAILED TESTS",10,INK,True)
    label(f,.54,.762,"PARSE / APPLY ERROR",10,RUST,True)
    label(f,.83,.762,"TOTAL TOKENS",10,GRAY,True)
    label(f,.03,.11,"8K and 16K cap each response. Totals include the prompt and every retry.",11,GRAY)
    f.savefig(OUT / "repair.png", dpi=180)
    plt.close(f)


def training():
    import json
    records = json.loads((OUT.parent / "posttraining/results/comparisons.json").read_text())
    rows = {r["a"]: r for r in records["comparisons"] if r["b"] == "base"}
    f = chart("Did training change patch quality?", "Gemma 4 E4B   /   Change in mean pass rate vs. the base model in the same session")
    ax = axis(f, [.234,.218,.533,.51])
    ax.axvline(0,color=INK,lw=1.1)
    for y, k in enumerate(["grpo", "grpo_step10", "rft", "sft31b"]):
        r = rows[k]
        lo, hi = [100*v for v in r["ci95"]]
        v = 100*r["mean_diff"]
        color = RUST if hi < 0 else INK
        ax.plot([lo,hi],[y,y],lw=2,color=color)
        ax.scatter(v,y,s=80,color=color,zorder=3)
        ax.text(9.2,y,f"{v:+.1f}   [{lo:+.1f}, {hi:+.1f}]",va="center",size=11,color=color)
    ax.set_yticks(range(4),["GRPO  ·  step 20","GRPO  ·  step 10","RFT","SFT  ·  31B traces"])
    ax.set(ylim=(-.5,3.5),xlim=(-17,8),xticks=range(-16,9,4))
    label(f,.03,.087,"Percentage points   /   95% paired bootstrap intervals over 43 tasks, eight samples per task and arm",10.3,GRAY)
    f.savefig(OUT / "transfer.png", dpi=180)
    plt.close(f)


if __name__ == "__main__":
    repairs()
    training()
    report("BeyondRetrieval", [
        ("Which patches can a second attempt fix?",
         "On eight tasks that defeated a single attempt at 16K, repair recovered three. Two edits initially failed before tests could run. The third already applied cleanly.",
         "repair", [
             ("Holding file selection fixed",
              "The prompt included the issue and source windows from files touched by the reference fix. The agent could inspect existing tests. Only the grader saw the hidden tests. Of 47 candidate tasks, 32 passed the environment checks with a successful reference patch and a failing empty patch. This selection limits what we can infer about harder repositories."),
             ("Two ways to recover",
              "On httpx_3672, the first edit could not match its target. The next one applied but failed a local check. A third edit passed grading. On rich_4075, the first edit applied immediately, and the local failure gave the model enough information to correct it on its next try. On rich_3944 and rich_4076, getting the patch to apply still left failing tests."),
             ("What the extra tokens bought",
              "At 16K the loop used 41 attempts instead of 32, spending 36.8% more tokens. Three tasks improved and none regressed (exact paired p = 0.25). The 8K comparison recovered six tasks (p = 0.03125) but used a different repair policy. A cost-matched experiment would compare independent retries with feedback-guided retries at the same total token budget.")
         ], "results/repair.csv    ·    docs/repair.md    ·    scripts/verify_results.py"),
        ("Does patch writing transfer across repositories?",
         "On new repositories, E4B lost 8.7 points after fine-tuning on 31B trajectories. The other two methods showed no clear improvement.",
         "transfer", [
             ("A separate single-turn experiment",
              "The original localization study found that E4B edited a file touched by a successful 31B patch in 66 of 74 runs. Yet 12 of 20 first-run failures missed the lines changed by 31B. This follow-up asks what happens when E4B gets the files up front and has one chance to write an edit. Its evaluation set differs from the repair experiment on page 1."),
             ("What changed in training",
              "Supervised fine-tuning used the larger model’s multi-turn trajectories. Rejection sampling used 66 passing E4B patches from 42 tasks. GRPO used execution rewards on a 31-task pool. The evaluation covered 43 tasks from 15 unseen repositories. Base pass rates differed between sessions (50.3% and 48.3%), so each comparison uses its own control."),
             ("How much can the experiment resolve?",
              "After 20 GRPO updates, both arms averaged 48.3%. The interval still admits gains or losses of about six points. A useful next test would hold the training issues and update budget fixed and compare supervision on full trajectories with supervision on just the final edit. That would help separate format mismatch from the choice of teacher.")
         ], "posttraining/results/comparisons.json    ·    posttraining/README.md    ·    paper/paper.md")
    ])
