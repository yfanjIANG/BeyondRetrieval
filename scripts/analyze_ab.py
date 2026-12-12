"""Phase 3 offline A/B quantitative analyzer and Post-Training Gate verdict CLI.

Scans `<run-dir>` for `<arm>_trajectories.jsonl` and `<arm>_telemetry.jsonl` (supporting 2-arm
or full 3-arm runs) and emits both structured JSON and `docs/repair.md`-ready Markdown covering:
  1. 4-stage error funnel & `error_subtype` attribution;
  2. Split (`train_discriminative` vs `heldout`) & repository breakdown;
  3. Paired task migration matrix vs `baseline` with exact two-sided binomial McNemar p-values;
  4. Test-time compute cost ledger & Best-of-N Verifier vs Oracle (`oracle_pass_at_n`) precision;
  5. Automated 3-gate post-training readiness verdict (`ALL_GATES_PASSED` vs
     `HOLD_POSTTRAINING_SHIP_HARNESS_MVP`).
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from scripts.eval_schema import validate_trajectory_record
except ImportError:  # pragma: no cover
    from eval_schema import validate_trajectory_record  # type: ignore[no-redef]

CANONICAL_ARMS: tuple[str, ...] = (
    "baseline",
    "harness_v2_repair",
    "harness_v2_bon",
)

GATE1_MAX_PARSE_APPLY_FAIL_RATE = 0.05
GATE3_MIN_PASS_AT_K = 0.15
GATE3_IDEAL_PASS_AT_K = 0.20

VERDICT_PASS = "ALL_GATES_PASSED"
VERDICT_HOLD = "HOLD_POSTTRAINING_SHIP_HARNESS_MVP"


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value using stdlib `math.comb` (`H0: p = 0.5`)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def load_subset_metadata(subset_path: Path | None) -> dict[str, Any]:
    """Extract ordered IDs, `split_map`, and `repo_map` from `configs/ab_subset.json`."""
    meta: dict[str, Any] = {
        "ordered_ids": [],
        "split_map": {},
        "repo_map": {},
    }
    if subset_path is None or not subset_path.is_file():
        return meta

    raw = json.loads(subset_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        meta["ordered_ids"] = [str(x) for x in raw]
        return meta
    if not isinstance(raw, dict):
        return meta

    if isinstance(raw.get("instance_ids"), list):
        meta["ordered_ids"] = [str(x) for x in raw["instance_ids"]]

    for iid in raw.get("train_discriminative_ids") or []:
        meta["split_map"][str(iid)] = "train_discriminative"
    for iid in raw.get("heldout_ids") or []:
        meta["split_map"][str(iid)] = "heldout"

    for item in raw.get("tasks") or []:
        if not isinstance(item, dict) or not item.get("instance_id"):
            continue
        iid = str(item["instance_id"])
        if item.get("split_tag"):
            meta["split_map"][iid] = str(item["split_tag"])
        if item.get("repo"):
            meta["repo_map"][iid] = str(item["repo"])
        if iid not in meta["ordered_ids"]:
            meta["ordered_ids"].append(iid)

    return meta


def discover_run_arms(run_dir: Path) -> list[str]:
    """Discover present `<arm>_trajectories.jsonl` files in canonical order."""
    found: list[str] = []
    for p in sorted(run_dir.glob("*_trajectories.jsonl")):
        if not p.is_file():
            continue
        arm = p.name[: -len("_trajectories.jsonl")]
        if arm:
            found.append(arm)

    ordered: list[str] = [a for a in CANONICAL_ARMS if a in found]
    for a in found:
        if a not in ordered:
            ordered.append(a)
    return ordered


def _load_arm_files(
    run_dir: Path,
    arm: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Load deduplicated trajectories, telemetry map, and any schema validation errors."""
    traj_path = run_dir / f"{arm}_trajectories.jsonl"
    telem_path = run_dir / f"{arm}_telemetry.jsonl"

    trajectories: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    schema_errors: list[str] = []

    with traj_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                schema_errors.append(f"{traj_path.name}:{lineno}: invalid JSON ({exc})")
                continue

            try:
                validate_trajectory_record(rec)
            except Exception as exc:
                schema_errors.append(f"{traj_path.name}:{lineno}: {exc}")

            iid = str(rec.get("instance_id") or f"__line_{lineno}")
            if iid in seen_ids:
                continue
            seen_ids.add(iid)
            trajectories.append(rec)

    telemetry_by_id: dict[str, dict[str, Any]] = {}
    if telem_path.is_file():
        with telem_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                iid = str(row.get("instance_id") or "")
                if iid and iid not in telemetry_by_id:
                    telemetry_by_id[iid] = row

    return trajectories, telemetry_by_id, schema_errors


def _compute_arm_funnel_row(arm: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    stages = collections.Counter(str(r.get("error_stage") or "infra_error") for r in rows)
    subtypes = collections.Counter(str(r.get("error_subtype") or "unknown") for r in rows)

    parse_fail = stages.get("parse_fail", 0)
    apply_fail = stages.get("apply_fail", 0)
    pytest_fail = stages.get("pytest_fail", 0)
    passed = stages.get("none", 0)
    infra_error = stages.get("infra_error", 0)
    valid_total = max(0, total - infra_error)

    parse_apply_fail = parse_fail + apply_fail
    parse_apply_fail_rate = (
        round(parse_apply_fail / valid_total, 4) if valid_total > 0 else 1.0
    )
    pass_rate = round(passed / valid_total, 4) if valid_total > 0 else 0.0

    return {
        "arm": arm,
        "total": total,
        "valid_total": valid_total,
        "parse_fail": parse_fail,
        "apply_fail": apply_fail,
        "pytest_fail": pytest_fail,
        "pass": passed,
        "infra_error": infra_error,
        "parse_apply_fail_count": parse_apply_fail,
        "parse_apply_fail_rate": parse_apply_fail_rate,
        "pass_rate": pass_rate,
        "subtypes": dict(sorted(subtypes.items())),
    }


def _infer_repo_from_instance_id(iid: str) -> str:
    prefix = iid.split("_", 1)[0].lower()
    known = {
        "fastapi": "fastapi/fastapi",
        "rich": "Textualize/rich",
        "requests": "psf/requests",
        "httpx": "encode/httpx",
    }
    return known.get(prefix, prefix or "unknown")


def _compute_slice_breakdown(
    arms: Sequence[str],
    trajs_by_arm: dict[str, list[dict[str, Any]]],
    telem_by_arm: dict[str, dict[str, dict[str, Any]]],
    subset_meta: dict[str, Any],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    """Compute pass rates grouped by `split_tag` and by `repo` across all present arms."""
    split_map: dict[str, str] = dict(subset_meta["split_map"])
    repo_map: dict[str, str] = dict(subset_meta["repo_map"])

    all_splits: set[str] = set()
    all_repos: set[str] = set()

    enriched: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for arm in arms:
        arm_items: list[tuple[str, str, dict[str, Any]]] = []
        tmap = telem_by_arm.get(arm, {})
        for rec in trajs_by_arm[arm]:
            iid = str(rec.get("instance_id") or "")
            telem_split = str(tmap.get(iid, {}).get("split_tag") or "")
            sp = split_map.get(iid) or telem_split or "unassigned"
            rp = repo_map.get(iid) or str(rec.get("repo") or "") or _infer_repo_from_instance_id(iid)
            all_splits.add(sp)
            all_repos.add(rp)
            arm_items.append((sp, rp, rec))
        enriched[arm] = arm_items

    split_order = [s for s in ("train_discriminative", "heldout") if s in all_splits]
    for s in sorted(all_splits):
        if s not in split_order:
            split_order.append(s)

    by_split: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in split_order:
        by_split[sp] = {}
        for arm in arms:
            bucket = [rec for s, _, rec in enriched[arm] if s == sp]
            valid = [r for r in bucket if r.get("error_stage") != "infra_error"]
            passed = sum(1 for r in valid if r.get("pass_fail") == "pass")
            v_tot = len(valid)
            by_split[sp][arm] = {
                "total": len(bucket),
                "valid_total": v_tot,
                "pass": passed,
                "pass_rate": round(passed / v_tot, 4) if v_tot > 0 else 0.0,
            }

    by_repo: dict[str, dict[str, dict[str, Any]]] = {}
    for rp in sorted(all_repos):
        by_repo[rp] = {}
        for arm in arms:
            bucket = [rec for _, r_name, rec in enriched[arm] if r_name == rp]
            valid = [r for r in bucket if r.get("error_stage") != "infra_error"]
            passed = sum(1 for r in valid if r.get("pass_fail") == "pass")
            v_tot = len(valid)
            by_repo[rp][arm] = {
                "total": len(bucket),
                "valid_total": v_tot,
                "pass": passed,
                "pass_rate": round(passed / v_tot, 4) if v_tot > 0 else 0.0,
            }

    return by_split, by_repo


def _compute_paired_comparisons(
    arms: Sequence[str],
    trajs_by_arm: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Pair each non-baseline arm against `baseline` on shared valid `instance_id`s."""
    if "baseline" not in trajs_by_arm:
        return []

    base_map = {
        str(r["instance_id"]): r
        for r in trajs_by_arm["baseline"]
        if r.get("instance_id") and r.get("error_stage") != "infra_error"
    }

    comparisons: list[dict[str, Any]] = []
    for arm in arms:
        if arm == "baseline":
            continue
        treat_map = {
            str(r["instance_id"]): r
            for r in trajs_by_arm[arm]
            if r.get("instance_id") and r.get("error_stage") != "infra_error"
        }
        shared_ids = sorted(set(base_map) & set(treat_map))
        both_pass_ids: list[str] = []
        fixed_ids: list[str] = []
        regressed_ids: list[str] = []
        both_fail_ids: list[str] = []

        for iid in shared_ids:
            b_ok = base_map[iid].get("pass_fail") == "pass"
            t_ok = treat_map[iid].get("pass_fail") == "pass"
            if b_ok and t_ok:
                both_pass_ids.append(iid)
            elif (not b_ok) and t_ok:
                fixed_ids.append(iid)
            elif b_ok and (not t_ok):
                regressed_ids.append(iid)
            else:
                both_fail_ids.append(iid)

        b_cnt = len(fixed_ids)
        c_cnt = len(regressed_ids)
        pval = exact_mcnemar_pvalue(b_cnt, c_cnt)
        comparisons.append({
            "anchor_arm": "baseline",
            "treatment_arm": arm,
            "paired_total": len(shared_ids),
            "both_pass": len(both_pass_ids),
            "fixed": b_cnt,
            "regressed": c_cnt,
            "both_fail": len(both_fail_ids),
            "net_gain": b_cnt - c_cnt,
            "mcnemar_p_value": round(pval, 6),
            "fixed_ids": fixed_ids,
            "regressed_ids": regressed_ids,
            "both_pass_ids": both_pass_ids,
        })
    return comparisons


def _compute_cost_ledger(
    arms: Sequence[str],
    funnel_by_arm: dict[str, dict[str, Any]],
    trajs_by_arm: dict[str, list[dict[str, Any]]],
    telem_by_arm: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Compute token/wall-time/attempt costs, marginal tokens per net pass, and BoN Verifier precision."""
    base_tokens: int | None = None
    base_passes: int | None = None

    raw_stats: dict[str, dict[str, Any]] = {}
    for arm in arms:
        rows = trajs_by_arm[arm]
        tmap = telem_by_arm.get(arm, {})
        n = len(rows)

        prompt_toks = sum(int(tmap.get(str(r.get("instance_id")), {}).get("prompt_tokens", 0)) for r in rows)
        comp_toks = sum(int(tmap.get(str(r.get("instance_id")), {}).get("completion_tokens", 0)) for r in rows)
        tot_toks = prompt_toks + comp_toks

        model_lat = sum(
            float(tmap.get(str(r.get("instance_id")), {}).get("latency_seconds", 0.0))
            for r in rows
        )
        grade_wall = sum(float(r.get("wall_seconds", 0.0)) for r in rows)
        tot_wall = round(model_lat + grade_wall, 4)

        tot_attempts = sum(int(r.get("attempt_count", 1)) for r in rows)
        passes = int(funnel_by_arm[arm]["pass"])

        raw_stats[arm] = {
            "arm": arm,
            "tasks": n,
            "passes": passes,
            "total_prompt_tokens": prompt_toks,
            "avg_prompt_tokens": round(prompt_toks / n, 1) if n else 0.0,
            "total_completion_tokens": comp_toks,
            "avg_completion_tokens": round(comp_toks / n, 1) if n else 0.0,
            "total_tokens": tot_toks,
            "avg_tokens": round(tot_toks / n, 1) if n else 0.0,
            "model_latency_seconds": round(model_lat, 3),
            "grading_wall_seconds": round(grade_wall, 3),
            "total_wall_seconds": round(tot_wall, 3),
            "avg_wall_seconds": round(tot_wall / n, 3) if n else 0.0,
            "avg_attempts": round(tot_attempts / n, 3) if n else 0.0,
        }
        if arm == "baseline":
            base_tokens = tot_toks
            base_passes = passes

    ledger: list[dict[str, Any]] = []
    for arm in arms:
        entry = dict(raw_stats[arm])
        if arm == "baseline" or base_tokens is None or base_passes is None:
            entry["net_pass_gain_vs_baseline"] = 0 if arm == "baseline" else None
            entry["extra_tokens_vs_baseline"] = 0 if arm == "baseline" else None
            entry["marginal_tokens_per_net_pass"] = None
        else:
            net_gain = entry["passes"] - base_passes
            extra_toks = entry["total_tokens"] - base_tokens
            entry["net_pass_gain_vs_baseline"] = net_gain
            entry["extra_tokens_vs_baseline"] = extra_toks
            entry["marginal_tokens_per_net_pass"] = (
                round(extra_toks / net_gain, 1) if net_gain > 0 else None
            )
        ledger.append(entry)

    bon_summary: dict[str, Any] | None = None
    if "harness_v2_bon" in trajs_by_arm:
        bon_funnel = funnel_by_arm["harness_v2_bon"]
        valid_total = int(bon_funnel["valid_total"])
        verifier_passes = int(bon_funnel["pass"])
        tmap = telem_by_arm.get("harness_v2_bon", {})

        oracle_flags = [
            tmap.get(str(r.get("instance_id")), {}).get("oracle_pass_at_n")
            for r in trajs_by_arm["harness_v2_bon"]
            if r.get("error_stage") != "infra_error"
        ]
        has_oracle = any(flag is not None for flag in oracle_flags)
        oracle_passes = (
            sum(1 for idx, r in enumerate(
                rec for rec in trajs_by_arm["harness_v2_bon"] if rec.get("error_stage") != "infra_error"
            ) if (
                tmap.get(str(r.get("instance_id")), {}).get("oracle_pass_at_n") is True
                or (
                    tmap.get(str(r.get("instance_id")), {}).get("oracle_pass_at_n") is None
                    and r.get("pass_fail") == "pass"
                )
            ))
            if has_oracle
            else verifier_passes
        )

        verifier_rate = round(verifier_passes / valid_total, 4) if valid_total > 0 else 0.0
        oracle_rate = round(oracle_passes / valid_total, 4) if valid_total > 0 else 0.0
        verifier_precision = (
            round(verifier_passes / oracle_passes, 4) if oracle_passes > 0 else None
        )
        bon_summary = {
            "valid_total": valid_total,
            "oracle_evaluated": has_oracle,
            "verifier_pass_count": verifier_passes,
            "verifier_pass_rate": verifier_rate,
            "oracle_pass_count": oracle_passes,
            "oracle_pass_at_n": oracle_rate,
            "verifier_precision_given_oracle": verifier_precision,
        }

    return ledger, bon_summary


def _evaluate_posttraining_gates(
    arms: Sequence[str],
    funnel_by_arm: dict[str, dict[str, Any]],
    trajs_by_arm: dict[str, list[dict[str, Any]]],
    schema_errors_by_arm: dict[str, list[str]],
    bon_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate the 3 hard Post-Training Gates and determine the automated shipment verdict."""
    # Gate #1: Best Harness Arm (`harness_v2_*`, fallback to present arms) parse+apply fail rate < 5%
    harness_candidates = [a for a in arms if a != "baseline"] or list(arms)
    best_harness_arm = min(
        harness_candidates,
        key=lambda a: (
            funnel_by_arm[a]["parse_apply_fail_rate"],
            -funnel_by_arm[a]["pass_rate"],
        ),
    )
    best_pa_fail_rate = float(funnel_by_arm[best_harness_arm]["parse_apply_fail_rate"])
    best_valid_total = int(funnel_by_arm[best_harness_arm]["valid_total"])
    gate1_passed = bool(
        best_valid_total > 0 and best_pa_fail_rate < GATE1_MAX_PARSE_APPLY_FAIL_RATE
    )

    # Gate #2: 100% trajectories pass `validate_trajectory_record` AND 0 applied patches miss pytest rc/output
    total_records = sum(len(trajs_by_arm[a]) for a in arms)
    all_schema_errors = [err for a in arms for err in schema_errors_by_arm.get(a, [])]
    missing_pytest_ids: list[str] = []
    applied_count = 0

    for arm in arms:
        for rec in trajs_by_arm[arm]:
            if rec.get("git_apply_status") == "applied":
                applied_count += 1
                rc = rec.get("pytest_returncode")
                out_text = rec.get("pytest_stdout_stderr")
                rc_missing = rc is None or isinstance(rc, bool) or not isinstance(rc, int)
                out_missing = not isinstance(out_text, str) or not out_text.strip()
                if rc_missing or out_missing:
                    missing_pytest_ids.append(f"{arm}:{rec.get('instance_id')}")

    gate2_passed = bool(
        total_records > 0 and not all_schema_errors and not missing_pytest_ids
    )

    # Gate #3: Fixed base model `pass@k` >= 15% (also annotate >= 20% ideal target)
    baseline_pass_at_1 = (
        float(funnel_by_arm["baseline"]["pass_rate"]) if "baseline" in funnel_by_arm else None
    )
    repair_pass_at_1 = (
        float(funnel_by_arm["harness_v2_repair"]["pass_rate"])
        if "harness_v2_repair" in funnel_by_arm
        else None
    )
    bon_verifier_pass_at_1 = (
        float(funnel_by_arm["harness_v2_bon"]["pass_rate"])
        if "harness_v2_bon" in funnel_by_arm
        else None
    )
    bon_oracle_pass_at_n = (
        float(bon_summary["oracle_pass_at_n"]) if bon_summary is not None else None
    )

    candidate_rates = [
        r
        for r in (
            repair_pass_at_1,
            bon_oracle_pass_at_n,
            bon_verifier_pass_at_1,
            baseline_pass_at_1,
        )
        if r is not None
    ]
    best_pass_at_k = max(candidate_rates) if candidate_rates else 0.0
    gate3_passed = bool(best_pass_at_k >= GATE3_MIN_PASS_AT_K)
    meets_ideal_20pct = bool(best_pass_at_k >= GATE3_IDEAL_PASS_AT_K)

    verdict = (
        VERDICT_PASS
        if (gate1_passed and gate2_passed and gate3_passed)
        else VERDICT_HOLD
    )

    return {
        "gate1_aci_format_reliability": {
            "passed": gate1_passed,
            "threshold_max_parse_apply_fail_rate": GATE1_MAX_PARSE_APPLY_FAIL_RATE,
            "best_harness_arm": best_harness_arm,
            "observed_parse_apply_fail_rate": best_pa_fail_rate,
        },
        "gate2_lossless_observability": {
            "passed": gate2_passed,
            "total_records": total_records,
            "schema_error_count": len(all_schema_errors),
            "schema_errors": all_schema_errors[:20],
            "applied_records_checked": applied_count,
            "missing_pytest_evidence_count": len(missing_pytest_ids),
            "missing_pytest_evidence_records": missing_pytest_ids[:20],
        },
        "gate3_base_pass_at_k_ceiling": {
            "passed": gate3_passed,
            "threshold_min_pass_at_k": GATE3_MIN_PASS_AT_K,
            "ideal_target_pass_at_k": GATE3_IDEAL_PASS_AT_K,
            "meets_ideal_20pct": meets_ideal_20pct,
            "best_pass_at_k": best_pass_at_k,
            "baseline_pass_at_1": baseline_pass_at_1,
            "repair_pass_at_1": repair_pass_at_1,
            "bon_verifier_pass_at_1": bon_verifier_pass_at_1,
            "bon_oracle_pass_at_n": bon_oracle_pass_at_n,
        },
        "verdict": verdict,
    }


def _pct(rate: float | None) -> str:
    if rate is None:
        return "N/A"
    return f"{rate * 100:.1f}%"


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Render clean, `docs/repair.md`-ready Markdown containing all 5 quantitative tables."""
    arms: list[str] = list(analysis["arms"])
    funnel_rows: list[dict[str, Any]] = list(analysis["table1_funnel"]["rows"])
    all_subtypes: list[str] = list(analysis["table1_funnel"]["all_subtypes"])

    lines: list[str] = [
        "# Phase 3 Execution-Guided Harness-v2 A/B Analysis Report",
        "",
        f"- **Run Directory**: `{analysis['run_dir']}`",
        f"- **Evaluated Arms**: {', '.join(f'`{a}`' for a in arms)}",
        f"- **Automated Post-Training Verdict**: **`{analysis['table5_gates']['verdict']}`**",
        "",
        "## 1. Four-Stage Error Funnel & Subtype Attribution",
        "",
        "| arm | total | parse_fail | apply_fail | pytest_fail | pass | infra_error | parse_apply_fail_rate | pass_rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in funnel_rows:
        lines.append(
            f"| `{r['arm']}` | {r['total']} | {r['parse_fail']} | {r['apply_fail']} | "
            f"{r['pytest_fail']} | **{r['pass']}** | {r['infra_error']} | "
            f"{_pct(r['parse_apply_fail_rate'])} ({r['parse_apply_fail_rate']:.4f}) | "
            f"**{_pct(r['pass_rate'])}** ({r['pass_rate']:.4f}) |"
        )

    lines.extend([
        "",
        "### 1b. Error Subtype Breakdown Across Arms",
        "",
        "| error_subtype | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "| :--- | " + " | ".join("---:" for _ in arms) + " |",
    ])
    funnel_map = {r["arm"]: r for r in funnel_rows}
    for st in all_subtypes:
        counts_str = " | ".join(str(funnel_map[a]["subtypes"].get(st, 0)) for a in arms)
        lines.append(f"| `{st}` | {counts_str} |")

    # Table 2: Split & Repository Breakdown
    lines.extend([
        "",
        "## 2. Split & Repository Pass-Rate Breakdown",
        "",
        "### 2a. By Split (`train_discriminative` vs `heldout`)",
        "",
        "| split_tag | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "| :--- | " + " | ".join("---:" for _ in arms) + " |",
    ])
    for sp, arm_dict in analysis["table2_breakdown"]["by_split"].items():
        cells = [
            f"{arm_dict[a]['pass']}/{arm_dict[a]['valid_total']} ({_pct(arm_dict[a]['pass_rate'])})"
            for a in arms
        ]
        lines.append(f"| `{sp}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "### 2b. By Repository",
        "",
        "| repo | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "| :--- | " + " | ".join("---:" for _ in arms) + " |",
    ])
    for rp, arm_dict in analysis["table2_breakdown"]["by_repo"].items():
        cells = [
            f"{arm_dict[a]['pass']}/{arm_dict[a]['valid_total']} ({_pct(arm_dict[a]['pass_rate'])})"
            for a in arms
        ]
        lines.append(f"| `{rp}` | " + " | ".join(cells) + " |")

    # Table 3: Paired Migration Matrix vs Baseline
    lines.extend([
        "",
        "## 3. Paired Task Migration Matrix (Anchor: `baseline`)",
        "",
    ])
    paired = analysis["table3_paired"]
    if not paired:
        lines.append("_No paired comparison available (`baseline` arm not present)._")
    else:
        lines.extend([
            "| comparison | paired_n | Both Pass | Fixed (Base Fail -> v2 Pass) | Regressed (Base Pass -> v2 Fail) | Both Fail | Net Gain | Exact McNemar p-value |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for comp in paired:
            net_str = f"{comp['net_gain']:+d}"
            lines.append(
                f"| `baseline` vs `{comp['treatment_arm']}` | {comp['paired_total']} | "
                f"{comp['both_pass']} | **{comp['fixed']}** | {comp['regressed']} | "
                f"{comp['both_fail']} | {net_str} | `{comp['mcnemar_p_value']:.6f}` |"
            )
        lines.append("")
        for comp in paired:
            fixed_str = ", ".join(f"`{x}`" for x in comp["fixed_ids"]) or "none"
            reg_str = ", ".join(f"`{x}`" for x in comp["regressed_ids"]) or "none"
            lines.append(f"- **`{comp['treatment_arm']}` Fixed ({comp['fixed']})**: {fixed_str}")
            lines.append(f"- **`{comp['treatment_arm']}` Regressed ({comp['regressed']})**: {reg_str}")

    # Table 4: Test-Time Compute Cost Ledger
    lines.extend([
        "",
        "## 4. Test-Time Compute Cost Ledger",
        "",
        "| arm | prompt_tokens (total / avg) | completion_tokens (total / avg) | wall_seconds (total / avg) | avg_attempts | marginal_tokens_per_net_pass |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in analysis["table4_compute"]["arms"]:
        if row["arm"] == "baseline":
            marg = "—"
        elif row["marginal_tokens_per_net_pass"] is not None:
            marg = f"{row['marginal_tokens_per_net_pass']:,.1f}"
        else:
            marg = "N/A (net_gain<=0)"
        lines.append(
            f"| `{row['arm']}` | {row['total_prompt_tokens']:,} / {row['avg_prompt_tokens']:,.1f} | "
            f"{row['total_completion_tokens']:,} / {row['avg_completion_tokens']:,.1f} | "
            f"{row['total_wall_seconds']:.2f}s / {row['avg_wall_seconds']:.2f}s | "
            f"{row['avg_attempts']:.2f} | {marg} |"
        )

    bon_info = analysis["table4_compute"]["bon_verifier_vs_oracle"]
    if bon_info is not None:
        prec_str = (
            f"{_pct(bon_info['verifier_precision_given_oracle'])} "
            f"({bon_info['verifier_pass_count']}/{bon_info['oracle_pass_count']})"
            if bon_info["verifier_precision_given_oracle"] is not None
            else "N/A (oracle_pass=0)"
        )
        lines.extend([
            "",
            "### 4b. Best-of-N (`harness_v2_bon`) Verifier vs Oracle Selection Efficiency",
            "",
            "| valid_tasks | verifier_pass_rate | oracle_pass_at_n | verifier_selection_precision (`verifier / oracle`) |",
            "| ---: | ---: | ---: | ---: |",
            f"| {bon_info['valid_total']} | {_pct(bon_info['verifier_pass_rate'])} "
            f"({bon_info['verifier_pass_count']}/{bon_info['valid_total']}) | "
            f"**{_pct(bon_info['oracle_pass_at_n'])}** "
            f"({bon_info['oracle_pass_count']}/{bon_info['valid_total']}) | {prec_str} |",
        ])

    # Table 5: Post-Training Hard Gates Verdict
    gates = analysis["table5_gates"]
    g1 = gates["gate1_aci_format_reliability"]
    g2 = gates["gate2_lossless_observability"]
    g3 = gates["gate3_base_pass_at_k_ceiling"]
    ideal_tag = "YES (>=20.0% ideal)" if g3["meets_ideal_20pct"] else "NO (<20.0% ideal)"

    lines.extend([
        "",
        "## 5. Post-Training Hard Gates Verdict",
        "",
        "| Gate | Criterion | Observed Evidence | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Gate #1** | Best Harness Arm `parse + apply` fail rate `< 5.0%` | "
        f"`{g1['best_harness_arm']}` = `{_pct(g1['observed_parse_apply_fail_rate'])}` "
        f"(`{g1['observed_parse_apply_fail_rate']:.4f}`) | "
        f"**{'PASS' if g1['passed'] else 'FAIL'}** |",
        f"| **Gate #2** | 100% schema-valid & 0 applied patches missing `pytest` rc/output | "
        f"`schema_errors={g2['schema_error_count']}`, "
        f"`missing_pytest_on_applied={g2['missing_pytest_evidence_count']}` "
        f"(`checked={g2['total_records']}`) | "
        f"**{'PASS' if g2['passed'] else 'FAIL'}** |",
        f"| **Gate #3** | Fixed model `pass@k >= 15.0%` (`>= 20.0%` ideal) | "
        f"`repair_pass@1={_pct(g3['repair_pass_at_1'])}`, "
        f"`bon_oracle_pass@N={_pct(g3['bon_oracle_pass_at_n'])}`, "
        f"`best={_pct(g3['best_pass_at_k'])}` (`ideal_20pct`: {ideal_tag}) | "
        f"**{'PASS' if g3['passed'] else 'FAIL'}** |",
        "",
        f"### Final Automated Decision: **`{gates['verdict']}`**",
        "",
    ])
    return "\n".join(lines)


def analyze_run_dir(
    run_dir: str | Path,
    *,
    subset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full Phase 3 quantitative analysis on `<run_dir>` and return structured JSON dict."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {rdir}")

    arms = discover_run_arms(rdir)
    if not arms:
        raise FileNotFoundError(f"No `*_trajectories.jsonl` files found under {rdir}")

    eff_subset = Path(subset_path) if subset_path is not None else None
    subset_meta = load_subset_metadata(eff_subset)

    trajs_by_arm: dict[str, list[dict[str, Any]]] = {}
    telem_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    schema_errors_by_arm: dict[str, list[str]] = {}
    funnel_by_arm: dict[str, dict[str, Any]] = {}
    subtype_union: set[str] = set()

    for arm in arms:
        trajs, tmap, errs = _load_arm_files(rdir, arm)
        trajs_by_arm[arm] = trajs
        telem_by_arm[arm] = tmap
        schema_errors_by_arm[arm] = errs
        f_row = _compute_arm_funnel_row(arm, trajs)
        funnel_by_arm[arm] = f_row
        subtype_union.update(f_row["subtypes"].keys())

    by_split, by_repo = _compute_slice_breakdown(arms, trajs_by_arm, telem_by_arm, subset_meta)
    paired = _compute_paired_comparisons(arms, trajs_by_arm)
    ledger, bon_summary = _compute_cost_ledger(arms, funnel_by_arm, trajs_by_arm, telem_by_arm)
    gates = _evaluate_posttraining_gates(
        arms,
        funnel_by_arm,
        trajs_by_arm,
        schema_errors_by_arm,
        bon_summary,
    )

    return {
        "run_dir": str(rdir),
        "subset_path": str(eff_subset) if eff_subset is not None else None,
        "arms": arms,
        "table1_funnel": {
            "rows": [funnel_by_arm[a] for a in arms],
            "all_subtypes": sorted(subtype_union),
        },
        "table2_breakdown": {
            "by_split": by_split,
            "by_repo": by_repo,
        },
        "table3_paired": paired,
        "table4_compute": {
            "arms": ledger,
            "bon_verifier_vs_oracle": bon_summary,
        },
        "table5_gates": gates,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="analyze_ab.py",
        description="Generate Phase 3 A/B comparison tables and Post-Training Gate verdict.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing `<arm>_trajectories.jsonl` and `<arm>_telemetry.jsonl`.",
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=ROOT_DIR / "configs" / "ab_subset.json",
        help="Path to calibrated subset metadata JSON (default: configs/ab_subset.json).",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Output Markdown path (default: <run-dir>/ab_analysis_report.md).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output JSON path (default: <run-dir>/ab_analysis_report.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    analysis = analyze_run_dir(args.run_dir, subset_path=args.subset)
    markdown = render_markdown_report(analysis)

    out_md = args.out_md if args.out_md is not None else (args.run_dir / "ab_analysis_report.md")
    out_json = (
        args.out_json if args.out_json is not None else (args.run_dir / "ab_analysis_report.json")
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown, encoding="utf-8")
    out_json.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
