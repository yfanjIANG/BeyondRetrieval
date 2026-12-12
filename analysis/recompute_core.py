"""Recompute the paper's core dev-run numbers from the raw Kaggle log extracts.

This is an independent re-derivation for the integrity gate: it parses the
per-task rows of the log extracts directly (not the main session's analysis
JSONs), computes pass counts, pairings and noise estimates, and then compares
each value with the main session's summaries.

Usage (from the repository root):
    python3 -I analysis/recompute_core.py \
        runs/d13/version19_log_extract.txt runs/d18/version23_log_extract.txt \
        runs/d20/version25_log_extract.txt runs/d14/version21_log_extract.txt \
        runs/d18/failure_analysis/summary.json runs/d20/analysis/d20_summary.json \
        results/core_numbers.json
"""

import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Run:
    """One task row of a log extract."""

    task: str
    status: str
    calls: int
    wall_seconds: float
    first_edit_call: Optional[int]
    files: Tuple[str, ...]


def parse_extract(path: Path) -> Dict[str, Run]:
    """Parse rows 'task status calls wall first_edit parser helpers | files | code'."""
    runs: Dict[str, Run] = {}
    for line in path.read_text().splitlines():
        # Summary lines (DEV_SUMMARY, TIMING, ...) have no " | " separators.
        if line.startswith("#") or " | " not in line:
            continue
        head, files_part, _code = line.split(" | ")
        task, status, calls, wall, first_edit = head.split()[:5]
        files = tuple(json.loads(files_part.replace("'", '"')))
        runs[task] = Run(
            task=task,
            status=status,
            calls=int(calls),
            wall_seconds=float(wall),
            first_edit_call=None if first_edit == "None" else int(first_edit),
            files=files,
        )
    return runs


Z_SUM = 1.6448536 + 0.8416212


def wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(centre - half, 3), round(centre + half, 3)


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohen_kappa(a: List[bool], b: List[bool]) -> float:
    """Cohen's kappa for two binary ratings of the same items."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected)


def passed(run: Run) -> bool:
    """A run counts as solved only with status 'passed'; everything else fails."""
    return run.status == "passed"


def main(argv: List[str]) -> int:
    """Recompute, compare with the main-session JSONs, and write the results."""
    d13, d18, d20, d14 = (parse_extract(Path(p)) for p in argv[1:5])
    d18_json = json.loads(Path(argv[5]).read_text())
    d20_json = json.loads(Path(argv[6]).read_text())
    out_path = Path(argv[7])

    tasks = sorted(d13)
    assert sorted(d18) == tasks == sorted(d20), "OOD-45 task lists differ"
    p13 = [passed(d13[t]) for t in tasks]
    p18 = [passed(d18[t]) for t in tasks]
    p20 = [passed(d20[t]) for t in tasks]

    both = sum(x and y for x, y in zip(p18, p20))
    only18 = sum(x and not y for x, y in zip(p18, p20))
    only20 = sum(y and not x for x, y in zip(p18, p20))
    flips = only18 + only20
    e4b_vs_31b = {
        "both": sum(x and y for x, y in zip(p18, p13)),
        "e4b_only": sum(x and not y for x, y in zip(p18, p13)),
        "31b_only": sum(y and not x for x, y in zip(p18, p13)),
    }
    three_way: Dict[str, Dict[int, int]] = {"31B pass": {0: 0, 1: 0, 2: 0}, "31B fail": {0: 0, 1: 0, 2: 0}}
    for t, a, b, c in zip(tasks, p18, p20, p13):
        three_way["31B pass" if c else "31B fail"][int(a) + int(b)] += 1
    flips_on_31b_solved = sum((a != b) and c for a, b, c in zip(p18, p20, p13))

    result = {
        "D13_31B_pass": [sum(p13), len(tasks), *wilson(sum(p13), len(tasks))],
        "D18_E4B_pass": [sum(p18), len(tasks), *wilson(sum(p18), len(tasks))],
        "D20_E4B_pass": [sum(p20), len(tasks), *wilson(sum(p20), len(tasks))],
        "D14_31B_T14_pass": [sum(passed(r) for r in d14.values()), len(d14), *wilson(sum(passed(r) for r in d14.values()), len(d14))],
        "D18_vs_D20": {
            "both": both, "D18_only": only18, "D20_only": only20,
            "neither": len(tasks) - both - flips,
            "flips": flips, "flip_rate_ci": wilson(flips, len(tasks)),
            "mcnemar_p": round(exact_mcnemar(only18, only20), 3),
            "kappa": round(cohen_kappa(p18, p20), 3),
            "single_run_sd": round(math.sqrt(flips / 2), 2),
            "two_run_difference_sd": round(math.sqrt(flips), 2),
            # MDE(1) at one-sided alpha 0.05, power 0.8, with F_Delta at the flip count and at the flip-rate interval ends
            "mde_1": [round(Z_SUM * math.sqrt(f), 2) for f in (len(tasks) * wilson(flips, len(tasks))[0], flips,
                                                              len(tasks) * wilson(flips, len(tasks))[1])],
        },
        "D18_vs_D13": {**e4b_vs_31b, "mcnemar_p": exact_mcnemar(e4b_vs_31b["e4b_only"], e4b_vs_31b["31b_only"])},
        "three_way_E4B_passes_by_31B": three_way,
        "flips_on_31B_solved": [flips_on_31b_solved, flips],
        "ratio_E4B_over_31B_OOD45": {"D18": round(sum(p18) / sum(p13), 3), "D20": round(sum(p20) / sum(p13), 3),
                                     "mean": round((sum(p18) + sum(p20)) / 2 / sum(p13), 3)},
        "median_calls": {"D13": statistics.median(r.calls for r in d13.values()),
                         "D18": statistics.median(r.calls for r in d18.values()),
                         "D20": statistics.median(r.calls for r in d20.values()),
                         "D14": statistics.median(r.calls for r in d14.values())},
        "mean_wall_seconds": {k: round(statistics.mean(r.wall_seconds for r in v.values()), 1)
                              for k, v in {"D13": d13, "D18": d18, "D20": d20, "D14": d14}.items()},
        "D14_runs_using_all_28_calls": sum(r.calls >= 28 for r in d14.values()),
    }

    checks = [
        ("D18 pass", result["D18_E4B_pass"][0], d18_json["paired"]["both"] + len(d18_json["paired"]["e4b_only"])),
        ("D20 pass", result["D20_E4B_pass"][0], d20_json["passes"]["D20"][0]),
        ("D18 vs D13 31B-only", e4b_vs_31b["31b_only"], d18_json["paired"]["only_31b"]),
        ("D18 vs D13 both", e4b_vs_31b["both"], d18_json["paired"]["both"]),
        ("D18 vs D20 both", both, len(d20_json["concordance"]["both"])),
        ("D18 vs D20 D18-only", only18, len(d20_json["concordance"]["D18_only"])),
        ("D18 vs D20 D20-only", only20, len(d20_json["concordance"]["D20_only"])),
        ("McNemar D18/D20", result["D18_vs_D20"]["mcnemar_p"], d20_json["concordance"]["mcnemar_exact_p"]),
        ("kappa D18/D20", result["D18_vs_D20"]["kappa"], d20_json["concordance"]["cohen_kappa"]),
        ("two-run SD", result["D18_vs_D20"]["two_run_difference_sd"], d20_json["noise"]["two_run_difference_sd_tasks"]),
        ("3-way 31B pass", [three_way["31B pass"][i] for i in (0, 1, 2)], [d20_json["vs_31B"]["31B pass"][str(i)] for i in (0, 1, 2)]),
        ("3-way 31B fail", [three_way["31B fail"][i] for i in (0, 1, 2)], [d20_json["vs_31B"]["31B fail"][str(i)] for i in (0, 1, 2)]),
        ("median calls D18/D13", [result["median_calls"]["D18"], result["median_calls"]["D13"]], d18_json["calls_median_e4b_31b"]),
    ]
    result["checks"] = [{"name": n, "recomputed": a, "main_session": b, "match": a == b} for n, a, b in checks]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    for c in result["checks"]:
        print(f"{'MATCH   ' if c['match'] else 'MISMATCH'} {c['name']}: {c['recomputed']} vs {c['main_session']}")
    return 0 if all(c["match"] for c in result["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
