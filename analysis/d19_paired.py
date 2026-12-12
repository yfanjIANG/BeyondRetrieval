"""Paired comparisons on OOD-45 (D19, and D24 with the same code): pass counts, wins and losses against A18, and the
paired difference with a 95% interval, read from the per-task status strings of the log extract.

The difference in solved tasks between arm X and A18 is wins - losses over the n shared
tasks (44 in D19, 32 in D24); its Wald interval uses the paired variance n * Var(d_i) with d_i in {-1, 0, 1}, i.e.
SE = sqrt(wins + losses - (wins - losses)^2 / n). The sign test is exact and two-sided.

Usage (from the repository root):
    python3 -I analysis/d19_paired.py runs/d19/version28_log_extract.txt results/d19_paired.json
    python3 -I analysis/d19_paired.py runs/d24/version35_log_extract.txt results/d24_paired.json
"""

import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List

STATUS = re.compile(r"^(A\d+): ([PFNCX]+)$")


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on discordant tasks."""
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0


def main(argv: List[str]) -> int:
    """Write per-arm pass counts and paired comparisons against A18."""
    arms: Dict[str, str] = {}
    for line in Path(argv[1]).read_text().splitlines():
        match = STATUS.match(line)
        if match:
            arms[match.group(1)] = match.group(2)
    n = len(arms["A18"])
    if any(len(v) != n for v in arms.values()):
        raise ValueError("arms cover different task lists")
    report: Dict[str, object] = {"tasks": n, "pass": {a: v.count("P") for a, v in arms.items()},
                                 "passed_by_all": sum(all(v[i] == "P" for v in arms.values()) for i in range(n)),
                                 "passed_by_any": sum(any(v[i] == "P" for v in arms.values()) for i in range(n))}
    for arm in (a for a in arms if a != "A18"):
        wins = sum(x == "P" and y != "P" for x, y in zip(arms[arm], arms["A18"]))
        losses = sum(y == "P" and x != "P" for x, y in zip(arms[arm], arms["A18"]))
        diff = wins - losses
        se = math.sqrt(wins + losses - diff * diff / n)
        report[f"{arm}_vs_A18"] = {"wins": wins, "losses": losses, "discordant": wins + losses,
                                   "difference": diff, "ci95": [round(diff - 1.959964 * se, 1), round(diff + 1.959964 * se, 1)],
                                   "sign_test_p": round(sign_test(wins, losses), 3)}
    Path(argv[2]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
