"""File-level localization agreement of E4B with 31B on OOD-45, and resolution given agreement.

Yardstick: the source files in 31B's passing patch (D13), because the OOD-45
reference patches are not stored locally. A run "agrees" when its final patch
touches at least one of those files. Source files follow the rule of
`runs/d18/failure_analysis/extract.py` (`is_source`): a `.py` path inside a
package directory, not under tests/docs/examples/scripts/benchmarks, and not a
test or conftest file.

Usage (from the repository root):
    python3 -I analysis/localization_agreement.py \
        runs/d13/version19_log_extract.txt runs/d18/version23_log_extract.txt \
        runs/d20/version25_log_extract.txt results/localization_agreement.json
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

NON_SOURCE = re.compile(
    r"(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
)


def is_source(path: str) -> bool:
    """Same rule as the D18 failure analysis."""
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


def main(argv: List[str]) -> int:
    """Count agreement and conditional resolution for each E4B run."""
    d13, d18, d20 = (parse(Path(p)) for p in argv[1:4])
    solved_by_31b = sorted(t for t, (ok, _) in d13.items() if ok)
    report: Dict[str, object] = {"tasks_solved_by_31B": len(solved_by_31b), "runs": {}}
    pooled = {"runs": 0, "agree": 0, "agree_pass": 0, "disagree": 0, "disagree_pass": 0, "empty": 0}
    for name, run in (("D18", d18), ("D20", d20)):
        counts = {"runs": 0, "agree": 0, "agree_pass": 0, "disagree": 0, "disagree_pass": 0, "empty": 0}
        for t in solved_by_31b:
            passed, files = run[t]
            target = d13[t][1]
            counts["runs"] += 1
            if not files:
                counts["empty"] += 1
            if files & target:
                counts["agree"] += 1
                counts["agree_pass"] += passed
            else:
                counts["disagree"] += 1
                counts["disagree_pass"] += passed
        report["runs"][name] = counts
        for k in pooled:
            pooled[k] += counts[k]
    report["pooled"] = pooled
    report["agreement_rate"] = round(pooled["agree"] / pooled["runs"], 3)
    report["pass_rate_given_agreement"] = round(pooled["agree_pass"] / pooled["agree"], 3)
    report["pass_rate_given_disagreement"] = (
        round(pooled["disagree_pass"] / pooled["disagree"], 3) if pooled["disagree"] else None
    )
    report["tasks_31B_patch_without_source_file"] = [t for t in solved_by_31b if not d13[t][1]]
    Path(argv[4]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
