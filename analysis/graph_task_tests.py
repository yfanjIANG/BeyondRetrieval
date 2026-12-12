"""Task-clustered comparisons for the code-graph study, and unions with `grep`.

Symbols within a task are dependent, so symbol-level McNemar tests overstate the
evidence. Here each of the 16 tasks scores the number of its seeds a method reaches;
a two-sided exact sign test compares two methods over tasks that differ. Unions count
seeds reached by either method. Seeds are the rows of results/graph_repair
that exist in the provided graph (`in_original`).

Usage (from the repository root):
    python3 -I analysis/graph_task_tests.py results/graph_repair/rows.json \
        results/graph_task_tests.json
"""

import json
import sys
from math import comb
from pathlib import Path
from typing import Dict, List

REPAIRED = "R5 + dunder seeds query their class|k3"  # main variant, as in make_figures.py


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test on the tasks that differ."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(rows: List[dict], a: str, b: str) -> Dict[str, object]:
    """Per-task seed counts of method a vs b: wins, losses, ties and the sign-test p."""
    per_task: Dict[str, List[int]] = {}
    for r in rows:
        per_task.setdefault(r["task"], [0, 0])
        per_task[r["task"]][0] += bool(r[a])
        per_task[r["task"]][1] += bool(r[b])
    wins = sum(x > y for x, y in per_task.values())
    losses = sum(x < y for x, y in per_task.values())
    return {"a": a, "b": b, "tasks": len(per_task), "a_more": wins, "b_more": losses,
            "ties": len(per_task) - wins - losses, "sign_test_p": round(sign_test(wins, losses), 4)}


def summarize(records: List[dict]) -> dict:
    """Compare methods on seeds present in the original graph."""
    rows = [r for r in records if r["in_original"]]
    tasks = sorted({r["task"] for r in rows})
    return {
        "seeds": len(rows),
        "tasks": len(tasks),
        "reach": {m: sum(bool(r[m]) for r in rows) for m in ("original", "grep", REPAIRED)},
        "union_original_grep": sum(bool(r["original"] or r["grep"]) for r in rows),
        "union_repaired_grep": sum(bool(r[REPAIRED] or r["grep"]) for r in rows),
        "tasks_reached": {m: sum(any(r[m] for r in rows if r["task"] == t) for t in tasks)
                          for m in ("original", "grep", REPAIRED)},
        "original_vs_grep": compare(rows, "original", "grep"),
        "repaired_vs_grep": compare(rows, REPAIRED, "grep"),
    }


def main(argv: List[str]) -> int:
    report = summarize(json.loads(Path(argv[1]).read_text()))
    Path(argv[2]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
