"""Trivial localization baseline: how often does the issue text itself name a file to change?

OOD-45: for each task 31B solves (D13), the problem statement the agent received (first
user step of the D18 trace) is searched for the path or the file name of a source file in
31B's passing patch, the yardstick used by localization_agreement.py. T14: the public
problem statement is searched for the source files of the reference patch, and we report
how many tasks name every reference source file. Source files follow
localization_agreement.py.

Usage (from the repository root):
    python3 -I analysis/issue_names_file.py runs/d13/version19_log_extract.txt \
        runs/d18/bundle/d18_a18_results/traces data/public/tasks.jsonl \
        runs/d14/analysis/d14_summary.json results/issue_names_file.json
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

NON_SOURCE = re.compile(
    r"(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
)


def is_source(path: str) -> bool:
    """Same rule as localization_agreement.py (repeated: `python3 -I` puts no script dir on sys.path)."""
    return path.endswith(".py") and "/" in path.strip("/") and not NON_SOURCE.search(path)


def named(files: Set[str], text: str) -> Dict[str, int]:
    """Count files whose path, or whose file name, appears in the text."""
    return {"path": sum(f in text for f in files), "path_or_name": sum(f in text or Path(f).name in text for f in files)}


def main(argv: List[str]) -> int:
    """Tabulate how often the issue text names the files to change, on OOD-45 and on T14."""
    ref: Dict[str, Set[str]] = {}
    for line in Path(argv[1]).read_text().splitlines():
        if line.startswith("#") or " | " not in line:
            continue
        head, files, _code = line.split(" | ")
        task, status = head.split()[:2]
        if status == "passed":
            ref[task] = {f for f in json.loads(files.replace("'", '"')) if is_source(f)}
    ood = []
    for task, files in sorted(ref.items()):
        trace = json.loads((Path(argv[2]) / f"trace_{task}.json").read_text())
        message = next(s["message"] for s in trace["steps"] if s.get("source") == "user")
        hits = named(files, message.split("Problem Statement:", 1)[-1])
        ood.append({"task": task, "files": len(files), **hits})
    t14_ids = set(json.loads(Path(argv[4]).read_text())["per_task"])
    t14 = []
    for line in Path(argv[3]).read_text().splitlines():
        row = json.loads(line)
        if row["instance_id"] not in t14_ids:
            continue
        files = {f for f in re.findall(r"^\+\+\+ b/(\S+)", row["patch"], re.M) if is_source(f)}
        t14.append({"task": row["instance_id"], "files": len(files), **named(files, row["problem_statement"])})
    if len(t14) != len(t14_ids):
        raise ValueError(f"found {len(t14)} of {len(t14_ids)} T14 tasks")
    report = {
        "ood45_tasks_solved_by_31B": len(ood),
        "ood45_names_a_31B_file_by_path": sum(r["path"] > 0 for r in ood),
        "ood45_names_a_31B_file_by_path_or_name": sum(r["path_or_name"] > 0 for r in ood),
        "t14_tasks": len(t14),
        "t14_multi_file": sum(r["files"] >= 2 for r in t14),
        "t14_names_a_reference_file_by_path_or_name": sum(r["path_or_name"] > 0 for r in t14),
        "t14_multi_file_names_every_reference_file": sum(r["files"] >= 2 and r["path_or_name"] == r["files"] for r in t14),
        "ood45_rows": ood,
        "t14_rows": t14,
    }
    Path(argv[5]).write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        if not k.endswith("_rows"):
            print(f"{k:48} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
