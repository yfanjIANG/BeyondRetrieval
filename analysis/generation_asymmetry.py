"""How much does each model generate per task? 31B (D13) vs E4B (D18) on the same 44 OOD-45 tasks.

Reads the trace files of two dev-run bundles (by path) and reports, per run: model
steps, completion tokens (thinking + visible + tool-call arguments, as the server
counts them), and completion tokens per step; then medians per model, split by
whether the run resolved its task (status from the log extracts).

Usage (from the repository root):
    python3 -I analysis/generation_asymmetry.py \
        runs/d13/bundle/d13_a08_results/traces runs/d18/bundle/d18_a18_results/traces \
        runs/d13/version19_log_extract.txt runs/d18/version23_log_extract.txt \
        results/generation_asymmetry.json
"""

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List


def statuses(log: Path) -> Dict[str, bool]:
    """Map task -> resolved, from a log extract."""
    out: Dict[str, bool] = {}
    for line in log.read_text().splitlines():
        if line.startswith("#") or " | " not in line:
            continue
        task, status = line.split(" | ")[0].split()[:2]
        out[task] = status == "passed"
    return out


def per_run(trace_dir: Path) -> Dict[str, Dict[str, float]]:
    """Model steps and completion tokens for every trace in a directory."""
    runs: Dict[str, Dict[str, float]] = {}
    for path in sorted(trace_dir.glob("trace_*.json")):
        trace = json.loads(path.read_text())
        steps = [s for s in trace["steps"] if s.get("source") == "agent" and s.get("metrics")]
        tokens = [s["metrics"].get("completion_tokens", 0) for s in steps]
        task = path.stem[len("trace_"):]
        runs[task] = {"steps": len(steps), "completion_tokens": sum(tokens),
                      "max_step_tokens": max(tokens) if tokens else 0,
                      "trace_total": trace.get("final_metrics", {}).get("total_completion_tokens")}
    return runs


def summary(runs: Dict[str, Dict[str, float]], solved: Dict[str, bool]) -> Dict[str, object]:
    """Medians over all runs and by outcome."""
    def med(key: str, subset: List[str]) -> float:
        return statistics.median(runs[t][key] for t in subset) if subset else float("nan")
    tasks = sorted(runs)
    groups = {"all": tasks, "resolved": [t for t in tasks if solved.get(t)],
              "failed": [t for t in tasks if not solved.get(t)]}
    return {g: {"runs": len(ts), "median_steps": med("steps", ts),
                "median_completion_tokens": med("completion_tokens", ts),
                "median_tokens_per_step": statistics.median(
                    runs[t]["completion_tokens"] / runs[t]["steps"] for t in ts if runs[t]["steps"]) if ts else None,
                "median_max_step_tokens": med("max_step_tokens", ts)}
            for g, ts in groups.items()}


def main(argv: List[str]) -> int:
    big, small = per_run(Path(argv[1])), per_run(Path(argv[2]))
    report = {"31B_D13": summary(big, statuses(Path(argv[3]))),
              "E4B_D18": summary(small, statuses(Path(argv[4]))),
              "trace_totals_match": all(r["trace_total"] in (None, r["completion_tokens"])
                                        for r in list(big.values()) + list(small.values()))}
    Path(argv[5]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
