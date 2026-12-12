"""Checks raised by the 2026-10-26 external review, computed from existing run records (no new runs).

1. Corrected-runtime replication: the unchanged E4B baseline (A18) ran under the launcher fix in
   D19 (44 tasks) and again as D23's baseline arm (first 32 tasks, session limit). Flips on the
   32 shared tasks, against the pre-fix D18/D20 flip rate (11/44).
2. Composition of the D18/D20 flips by the non-passing status (test_failed, collection_error,
   not_verified), since only "passed" counts as solved.
3. E4B x 31B cross-tabulation on all 44 tasks for each pre-fix E4B run (D18, D20 vs D13).
4. File overlap and resolution split by whether the issue text names a file of 31B's passing
   patch (results/issue_names_file.json), over the 74 E4B runs on the 37 tasks 31B solves.
5. With D24 (optional 8th argument): pairwise flips among the three A18 runs under the launcher fix
   (D19, D23, D24) on their 32 shared tasks.
6. With the D19 bundle (optional 9th argument): per-arm wall time against the time caps (A23 5 minutes,
   A18 and A20 8), runs the harness stopped on its session timeout, and the baseline's outcome there.

Usage (from the repository root):
    python3 -I analysis/review_checks.py runs/d13/version19_log_extract.txt \\
        runs/d18/version23_log_extract.txt runs/d20/version25_log_extract.txt \\
        runs/d19/version28_log_extract.txt runs/d23/version34_log_extract.txt \\
        results/issue_names_file.json results/review_checks.json \\
        runs/d24/version35_log_extract.txt runs/d19/bundle
"""

import collections
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

STATUS = re.compile(r"^(A\d+): ([PFNCX]+)$")
NON_SOURCE = re.compile(
    r"(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
)
Z_SUM = 1.6448536 + 0.8416212


def is_source(path: str) -> bool:
    """Same rule as localization_agreement.py and the D18 failure analysis."""
    return path.endswith(".py") and "/" in path.strip("/") and not NON_SOURCE.search(path)


def rows(path: Path) -> Dict[str, Tuple[str, Set[str]]]:
    """Map task -> (status, source files in the final patch) from a per-task log extract."""
    out: Dict[str, Tuple[str, Set[str]]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or " | " not in line:
            continue
        head, files_part, _code = line.split(" | ")
        task, status = head.split()[:2]
        out[task] = (status, {f for f in json.loads(files_part.replace("'", '"')) if is_source(f)})
    return out


def arms(path: Path) -> Dict[str, str]:
    """Per-arm status strings ('A18: PFN...') from a paired-run log extract."""
    return {m.group(1): m.group(2) for m in map(STATUS.match, path.read_text().splitlines()) if m}


def wilson(k: int, n: int, z: float = 1.959964) -> List[float]:
    """Wilson score interval for a binomial proportion."""
    p, denom = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / denom, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 3), round(centre + half, 3)]


def time_caps(bundle: Path) -> Dict[str, object]:
    """Per-arm wall time and session-timeout stops in a D19 bundle (`d19_<arm>_report/<task>.json`)."""
    reports = {arm: {r["task_id"]: r for r in (json.loads(f.read_text()) for f in (bundle / f"d19_{arm}_report").glob("*.json"))
                     if "duration_seconds" in r} for arm in ("a18", "a20", "a23")}
    out: Dict[str, object] = {}
    for arm, rs in reports.items():
        stopped = sorted(t for t, r in rs.items() if "session timeout" in (r.get("error_message") or ""))
        out[arm.upper()] = {"runs": len(rs), "max_seconds": round(max(r["duration_seconds"] for r in rs.values()), 1),
                            "runs_over_300_s": sum(r["duration_seconds"] > 300 for r in rs.values()),
                            "stopped_by_session_timeout": stopped,
                            "A18_resolved_on_those": [reports["a18"][t]["resolved"] for t in stopped]}
    return out


def main(argv: List[str]) -> int:
    """Write the four checks as JSON and print them."""
    d13, d18, d20 = (rows(Path(p)) for p in argv[1:4])
    d19, d23 = arms(Path(argv[4]))["A18"], arms(Path(argv[5]))["A18"]
    named = {r["task"]: r["path_or_name"] > 0 for r in json.loads(Path(argv[6]).read_text())["ood45_rows"]}
    n = len(d23)
    pairs = list(zip(d19[:n], d23))
    flips = sum((a == "P") != (b == "P") for a, b in pairs)
    report: Dict[str, object] = {"corrected_runtime_A18": {
        "shared_tasks": n, "D19_pass": d19[:n].count("P"), "D23_pass": d23.count("P"),
        "both": sum(a == b == "P" for a, b in pairs), "D19_only": sum(a == "P" != b for a, b in pairs),
        "D23_only": sum(b == "P" != a for a, b in pairs), "flips": flips, "flip_rate": round(flips / n, 3),
        "flip_rate_ci": wilson(flips, n), "pre_fix_flip_rate_D18_D20": round(11 / 44, 3),
        "mde_1_at_44_tasks": round(Z_SUM * math.sqrt(44 * flips / n), 2),
        "flips_with_not_verified": sum((a == "P") != (b == "P") and "N" in (a, b) for a, b in pairs)}}
    tasks = sorted(d13)
    composition = collections.Counter(
        d18[t][0] if d18[t][0] != "passed" else d20[t][0] for t in tasks if (d18[t][0] == "passed") != (d20[t][0] == "passed"))
    report["D18_D20_flips_by_nonpass_status"] = dict(composition)
    report["E4B_x_31B"] = {name: {"both": sum(d13[t][0] == run[t][0] == "passed" for t in tasks),
                                  "31B_only": sum(d13[t][0] == "passed" != run[t][0] for t in tasks),
                                  "E4B_only": sum(run[t][0] == "passed" != d13[t][0] for t in tasks),
                                  "neither": sum(d13[t][0] != "passed" and run[t][0] != "passed" for t in tasks)}
                           for name, run in (("D18", d18), ("D20", d20))}
    split = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}  # tasks, runs, runs touching 31B's file, resolved
    for t in (t for t in tasks if d13[t][0] == "passed"):
        split[named[t]][0] += 1
        for run in (d18, d20):
            split[named[t]][1] += 1
            split[named[t]][2] += bool(run[t][1] & d13[t][1])
            split[named[t]][3] += run[t][0] == "passed"
    report["file_overlap_by_issue_naming"] = {
        ("issue_names_a_31B_file" if k else "issue_names_none"): dict(zip(("tasks", "runs", "touch_31B_file", "resolved"), v))
        for k, v in split.items()}
    if len(argv) > 8:
        runs_a18 = {"D19": d19[:n], "D23": d23, "D24": arms(Path(argv[8]))["A18"]}
        names = sorted(runs_a18)
        pair_flips = {f"{a}_{b}": sum((x == "P") != (y == "P") for x, y in zip(runs_a18[a], runs_a18[b]))
                      for i, a in enumerate(names) for b in names[i + 1:]}
        report["corrected_runtime_A18_three_runs"] = {
            "pass": {k: v.count("P") for k, v in runs_a18.items()}, "pairwise_flips": pair_flips,
            "mean_flip_rate": round(sum(pair_flips.values()) / len(pair_flips) / n, 3)}
    if len(argv) > 9:
        report["D19_time_caps"] = time_caps(Path(argv[9]))
    Path(argv[7]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
