"""Leaderboard noise from repeated public submissions of identical files.

Reads the FORUM_LB rows of results/scores.csv (transcribed from the
'Identical files' table of Gluzdov's evidence notebook, scriptVersionId
360509626, reference [24]) and reports, per scope: pooled within-bundle SD of
the solved count, the two-score difference SD (SD * sqrt 2), MDE at 1, 5 and 8
scores per arm (one-sided alpha 0.05, power 0.8), and the expected best of seven
draws under a normal approximation (mean + 1.352 SD).

Scopes: main = the two 31B budget-family bundles; without the author-reported
score (possible selection); all three bundles (adds the coder-analyzer
reference, whose model is not stated). Our own scope uses the LB rows of A08 (31B)
and A18 (E4B), each resubmitted with identical files; a config contributes to the
pooled SD once it has two scores. Rows with an empty `solved` (pending or a scorer
exception such as L07) are skipped, never read as zero.

Usage (from the repository root):
    python3 -I analysis/leaderboard_noise.py results/scores.csv \
        results/leaderboard_noise.json
"""

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List

Z_SUM = 1.6448536 + 0.8416212
E_MAX_OF_7 = 1.352  # expected maximum of 7 standard normal draws


def pooled_sd(groups: Dict[str, List[int]]) -> float:
    ss = sum(sum((x - statistics.mean(v)) ** 2 for x in v) for v in groups.values() if len(v) > 1)
    df = sum(len(v) - 1 for v in groups.values() if len(v) > 1)
    if df == 0:
        raise ValueError("no group has two scores")
    return math.sqrt(ss / df)


def scope(rows: List[dict], keep) -> Dict[str, object]:
    groups: Dict[str, List[int]] = {}
    for r in rows:
        if keep(r):
            groups.setdefault(r["config"], []).append(int(r["solved"]))
    values = [x for v in groups.values() for x in v]
    sd = pooled_sd(groups)
    sd_diff = sd * math.sqrt(2)
    return {"bundles": {k: v for k, v in groups.items()}, "submissions": len(values),
            "range": [min(values), max(values)], "mean": round(statistics.mean(values), 2),
            "pooled_within_bundle_sd": round(sd, 2), "two_score_difference_sd": round(sd_diff, 2),
            "mde": {r: round(Z_SUM * sd_diff / math.sqrt(r), 2) for r in (1, 5, 8)},
            "expected_best_of_7": round(statistics.mean(values) + E_MAX_OF_7 * sd, 1)}


def main(argv: List[str]) -> int:
    all_rows = [r for r in csv.DictReader(Path(argv[1]).open()) if r["solved"].strip()]
    rows = [r for r in all_rows if r["type"] == "FORUM_LB"]
    ours = [r for r in all_rows if r["type"] == "LB" and r["config"] in ("A08", "A18")]
    budget_family = lambda r: r["model"] == "31B"  # noqa: E731
    report = {
        "source": "[24] Gluzdov, 'Gemma 4: Public Agent Ideas and Evidence', scriptVersionId 360509626, table 'Identical files'",
        "main_two_31B_bundles": scope(rows, budget_family),
        "without_author_reported": scope(rows, lambda r: budget_family(r) and "author-reported" not in r["source"]),
        "all_three_bundles": scope(rows, lambda r: True),
    }
    # A08 (31B) and A18 (E4B) differ in mean, so only per-config summaries and the pooled within-config SD are reported.
    per_config = {}
    for c in ("A08", "A18"):
        scores = [int(r["solved"]) for r in ours if r["config"] == c]
        per_config[c] = {"rows": [r["id"] for r in ours if r["config"] == c], "scores": scores,
                         "mean": round(statistics.mean(scores), 2) if scores else None,
                         "sd": round(statistics.stdev(scores), 2) if len(scores) > 1 else None}
    groups = {c: v["scores"] for c, v in per_config.items()}
    sd = pooled_sd(groups)
    report["ours_identical_resubmissions"] = {
        "per_config": per_config, "pooled_within_config_sd": round(sd, 2),
        "pooled_df": sum(max(0, len(v) - 1) for v in groups.values()),
        "mde": {r: round(Z_SUM * sd * math.sqrt(2) / math.sqrt(r), 2) for r in (1, 5, 8)},
    }
    Path(argv[2]).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
