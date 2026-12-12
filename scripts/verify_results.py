"""Check published aggregate results against the per-task records, offline."""

import csv
import json
from collections import Counter
from pathlib import Path

from analysis.graph_task_tests import REPAIRED, summarize
from scripts.analyze_ab import exact_mcnemar_pvalue

ROOT = Path(__file__).resolve().parents[1]
RUNS = {8192: "ab_gemma4_31b_aistudio", 16384: "ab_gemma4_31b_aistudio_16k"}
ARMS = ("baseline", "harness_v2_repair")
OUTCOMES = ("pass", "parse_fail", "apply_fail", "pytest_fail", "infra_error")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def group_rows(rows, splits):
    """Require exactly one observation per task and configuration."""
    groups = {(limit, arm): {} for limit in RUNS for arm in ARMS}
    for row in rows:
        key = (int(row["limit"]), row["arm"])
        task = row["instance_id"]
        if key not in groups or task not in splits or row["split_tag"] != splits[task]:
            raise ValueError(f"Unknown configuration, task or split: {key} {task}")
        if task in groups[key] or row["outcome"] not in OUTCOMES:
            raise ValueError(f"Duplicate task or invalid outcome: {key} {task}")
        groups[key][task] = row
    for key, group in groups.items():
        if group.keys() != splits.keys():
            raise ValueError(f"Missing observations for {key}: {splits.keys() - group.keys()}")
    return groups


def check_repair():
    subset = read_json("configs/ab_subset.json")
    splits = {r["instance_id"]: r["split_tag"] for r in subset["tasks"]}
    if Counter(splits.values()) != subset["split_counts"]:
        raise ValueError("Task splits do not match the calibration manifest")
    with (ROOT / "results/repair.csv").open(newline="", encoding="utf-8") as stream:
        groups = group_rows(csv.DictReader(stream), splits)

    passed = {}
    for limit, folder in RUNS.items():
        report = read_json(f"runs/{folder}/ab_analysis_report.json")
        costs = {r["arm"]: r for r in report["table4_compute"]["arms"]}
        for arm in ARMS:
            rows = groups[limit, arm]
            counts = Counter(r["outcome"] for r in rows.values())
            funnel = read_json(f"runs/{folder}/{arm}_funnel.json")
            wins = {t for t, r in rows.items() if r["outcome"] == "pass"}
            passed[limit, arm] = wins
            held = sum(splits[t] == "heldout" for t in wins)
            if any(counts[k] != funnel[k] for k in OUTCOMES):
                raise ValueError(f"Outcome mismatch: {limit} {arm}")
            if held != report["table2_breakdown"]["by_split"]["heldout"][arm]["pass"]:
                raise ValueError(f"Held-out count mismatch: {limit} {arm}")
            for field in ("prompt_tokens", "completion_tokens"):
                if sum(int(r[field]) for r in rows.values()) != costs[arm]["total_" + field]:
                    raise ValueError(f"{field} mismatch: {limit} {arm}")
            tokens = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in rows.values())
            if tokens != costs[arm]["total_tokens"] or len(wins) != costs[arm]["passes"]:
                raise ValueError(f"Cost ledger mismatch: {limit} {arm}")
            print(f"{limit:5} {arm:18} {len(wins)}/{len(rows)} passed, {held} held out, {tokens:,} tokens")

    for start, end in ((8192, 8192), (16384, 16384), (8192, 16384)):
        before, after = passed[start, ARMS[0]], passed[end, ARMS[1]]
        fixed, lost = len(after - before), len(before - after)
        p = exact_mcnemar_pvalue(fixed, lost)
        print(f"Baseline {start} to repair {end}: +{fixed} -{lost}, paired p={p:g}")


def main():
    graph = summarize(read_json("results/graph_repair/rows.json"))
    if graph != read_json("results/graph_task_tests.json"):
        raise ValueError("Graph statistics differ from the saved report")
    reach = graph["reach"]
    print(f"Seeds reached out of {graph['seeds']}: original {reach['original']}, "
          f"grep {reach['grep']}, rebuilt {reach[REPAIRED]}")
    check_repair()


if __name__ == "__main__":
    main()
