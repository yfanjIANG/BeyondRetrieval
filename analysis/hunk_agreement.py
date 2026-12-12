"""Within-file localization: do E4B's edits land where 31B's passing edits land?

Both models patch the same base commit, so base-file line numbers are directly
comparable. For every source file in a patch we collect its change loci on the
base file: each deleted line, and the base-line position of each insertion.
On tasks 31B solves, an E4B run agrees at tolerance k when some E4B locus lies
within k lines of a 31B locus in the same file; its coverage at k is the share of
31B's loci that have an E4B locus within k lines. A coarser level compares git's
hunk headings (the nearest preceding top-level `def`/`class` line, so methods
map to their class). Source files follow `localization_agreement.py`.

Usage (from the repository root):
    python3 -I analysis/hunk_agreement.py <31B report dir> <E4B report dir> \
        <31B log extract> <E4B log extract> results/hunk_agreement.json \
        [<E4B failure summary JSON>]
The optional last argument (runs/d18/failure_analysis/summary.json) names the
whole-module overwrites, which overlap every line trivially; the breakdown
counts them separately.
e.g. <31B report dir> = runs/d13/bundle/d13_a08_report,
     <E4B report dir> = runs/d18/bundle/d18_a18_report.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@ ?(.*)$")
TOLERANCES = (0, 3, 10)
# Same source-file rule as localization_agreement.py (repeated: `python3 -I` puts no script dir on sys.path).
NON_SOURCE = re.compile(
    r"(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
)

Loci = Dict[str, Set[int]]
Headings = Dict[str, Set[str]]


def is_source(path: str) -> bool:
    """A `.py` path inside a package directory that is not a test, doc or script file."""
    return path.endswith(".py") and "/" in path.strip("/") and not NON_SOURCE.search(path)


def parse(path: Path) -> Dict[str, Tuple[bool, Set[str]]]:
    """Map task -> (passed, source files in the final patch) from a log extract."""
    out: Dict[str, Tuple[bool, Set[str]]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or " | " not in line:
            continue
        head, files_part, _code = line.split(" | ")
        task, status = head.split()[:2]
        files = json.loads(files_part.replace("'", '"'))
        out[task] = (status == "passed", {f for f in files if is_source(f)})
    return out


def patch_loci(text: str) -> Tuple[Loci, Headings]:
    """Map each source file to its base-line change loci and its hunk headings."""
    loci: Loci = {}
    headings: Headings = {}
    current = None
    old_line = 0
    for line in text.splitlines():
        if line.startswith("diff --git "):
            path = line.split(" b/", 1)[1] if " b/" in line else None
            current = path if path and is_source(path) else None
            continue
        if current is None:
            continue
        match = HUNK.match(line)
        if match:
            old_line = int(match.group(1))
            headings.setdefault(current, set()).add(match.group(3).strip())
            loci.setdefault(current, set())
            continue
        if line.startswith(("---", "+++", "index ", "new file", "deleted file", "similarity", "rename")):
            continue
        if line.startswith("-"):
            loci[current].add(old_line)
            old_line += 1
        elif line.startswith("+"):
            loci[current].add(old_line)
        elif line.startswith(" "):
            old_line += 1
    return loci, headings


def agrees(a: Loci, b: Loci, k: int) -> bool:
    """True when some locus of `a` is within k lines of a locus of `b` in a shared file."""
    return any(abs(x - y) <= k for f in a.keys() & b.keys() for x in a[f] for y in b[f])


def main(argv: List[str]) -> int:
    """Tabulate file, heading and line-level agreement against E4B resolution."""
    ref_dir, run_dir = Path(argv[1]), Path(argv[2])
    ref_log, run_log = parse(Path(argv[3])), parse(Path(argv[4]))
    rows = []
    for task in sorted(t for t, (ok, _) in ref_log.items() if ok):
        ref_loci, ref_heads = patch_loci((ref_dir / f"{task}.patch").read_text())
        run_loci, run_heads = patch_loci((run_dir / f"{task}.patch").read_text())
        shared = ref_loci.keys() & run_loci.keys()
        distances = [abs(x - y) for f in shared for x in run_loci[f] for y in ref_loci[f]]
        # Coverage: share of 31B's change loci (all files) within k lines of some E4B locus in the same file.
        ref_all = [(f, y) for f in ref_loci for y in ref_loci[f]]
        coverage = {k: (sum(any(abs(x - y) <= k for x in run_loci.get(f, ())) for f, y in ref_all) / len(ref_all)
                        if ref_all else None) for k in TOLERANCES}
        rows.append({
            "task": task,
            "e4b_passed": run_log[task][0],
            "min_line_distance": min(distances) if distances else None,
            **{f"coverage_k{k}": (round(v, 3) if v is not None else None) for k, v in coverage.items()},
            "source_edit": any(run_loci.values()),
            "file": bool(shared),
            "heading": any(ref_heads[f] & run_heads[f] for f in shared),
            **{f"line_k{k}": agrees(run_loci, ref_loci, k) for k in TOLERANCES},
        })
    levels = ["file", "heading"] + [f"line_k{k}" for k in TOLERANCES]
    table = {}
    for level in levels:
        yes = [r for r in rows if r[level]]
        no = [r for r in rows if not r[level]]
        table[level] = {"agree": len(yes), "agree_pass": sum(r["e4b_passed"] for r in yes),
                        "disagree": len(no), "disagree_pass": sum(r["e4b_passed"] for r in no)}
    overwrites = set()
    if len(argv) > 6:
        overwrites = set(json.loads(Path(argv[6]).read_text())["failure_classes"]["module overwritten"])
    groups = {
        "exact_lines": [r for r in rows if r["line_k0"] and r["task"] not in overwrites],
        "same_file_elsewhere": [r for r in rows if r["file"] and not r["line_k0"]],
        "module_overwrite": [r for r in rows if r["task"] in overwrites],
        "other_file_or_no_edit": [r for r in rows if not r["file"]],
    }
    breakdown = {k: {"runs": len(v), "resolved": sum(r["e4b_passed"] for r in v),
                     "tasks": [r["task"] for r in v]} for k, v in groups.items()}
    elsewhere = [r["min_line_distance"] for r in groups["same_file_elsewhere"]]
    no_edit = [r for r in groups["other_file_or_no_edit"] if not r["source_edit"]]
    breakdown["other_file_or_no_edit"]["no_source_edit"] = {"runs": len(no_edit), "tasks": [r["task"] for r in no_edit]}
    breakdown["same_file_elsewhere"]["line_distance_range"] = [min(elsewhere), max(elsewhere)] if elsewhere else None
    exact = groups["exact_lines"]
    for k in TOLERANCES:
        full = [r for r in exact if r[f"coverage_k{k}"] == 1.0]
        breakdown["exact_lines"][f"full_coverage_k{k}"] = {"runs": len(full), "resolved": sum(r["e4b_passed"] for r in full)}
        part = [r for r in exact if r[f"coverage_k{k}"] < 1.0]
        breakdown["exact_lines"][f"partial_coverage_k{k}"] = {"runs": len(part), "resolved": sum(r["e4b_passed"] for r in part),
                                                             "coverage_range": [min((r[f"coverage_k{k}"] for r in part), default=None),
                                                                                max((r[f"coverage_k{k}"] for r in part), default=None)]}
    if sum(b["runs"] for b in breakdown.values()) != len(rows):
        raise ValueError("breakdown groups do not partition the runs")
    report = {"tasks_solved_by_31B": len(rows), "levels": table, "breakdown": breakdown, "rows": rows}
    Path(argv[5]).write_text(json.dumps(report, indent=2) + "\n")
    for level, v in table.items():
        print(f"{level:9} agree {v['agree']:2} (pass {v['agree_pass']:2})  disagree {v['disagree']:2} (pass {v['disagree_pass']:2})")
    for k, v in report["breakdown"].items():
        print(f"{k:22} runs {v['runs']:2}  resolved {v['resolved']:2}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
