"""Two-stage isolated A/B evaluation driver with hidden grading and atomic `--resume`.

Stage 1 (Zero-Leakage Rollout):
    Builds `task_public` with byte-identical `posttraining/cells/st_task.py` prompts while
    stripping `patch` and `test_patch`, then invokes `scripts/agent_v2.py`.
Stage 2 (Hidden Grading):
    Evaluates the locked submission patch against `test_patch` via `scripts/eval_harness.py`,
    validates every row with `eval_schema.validate_trajectory_record`, and optionally grades
    all Best-of-N candidates post-hoc (`oracle_pass_at_n`, Gate #3).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from scripts.agent_v2 import (
        MODE_DEFAULTS,
        SUPPORTED_ARMS,
        OpenAIChatClient,
        assert_no_leakage,
        resolve_api_key,
        run_agent,
    )
    from scripts.eval_harness import (
        _load_st_namespace,
        _prepare_isolated_git_clone,
        evaluate_sample,
        resolve_repo_dir,
    )
    from scripts.eval_schema import (
        compute_error_funnel,
        format_funnel_table,
        load_trajectories_jsonl,
        validate_trajectory_record,
    )
except ImportError:  # pragma: no cover
    from agent_v2 import (  # type: ignore[no-redef]
        MODE_DEFAULTS,
        SUPPORTED_ARMS,
        OpenAIChatClient,
        assert_no_leakage,
        resolve_api_key,
        run_agent,
    )
    from eval_harness import (  # type: ignore[no-redef]
        _load_st_namespace,
        _prepare_isolated_git_clone,
        evaluate_sample,
        resolve_repo_dir,
    )
    from eval_schema import (  # type: ignore[no-redef]
        compute_error_funnel,
        format_funnel_table,
        load_trajectories_jsonl,
        validate_trajectory_record,
    )


def load_tasks_jsonl(tasks_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load `tasks.jsonl` keyed by `instance_id`."""
    tasks_by_id: dict[str, dict[str, Any]] = {}
    with Path(tasks_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            iid = str(row.get("instance_id") or row.get("id") or "")
            if iid:
                tasks_by_id[iid] = row
    return tasks_by_id


def load_subset_spec(subset_path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Load ordered `instance_ids` and optional `split_tag` mapping from `ab_subset.json`."""
    p = Path(subset_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    split_map: dict[str, str] = {}

    if isinstance(data, list):
        ids = [str(x) for x in data]
        return ids, split_map

    if not isinstance(data, dict):
        raise ValueError(f"Unsupported subset JSON root type in {p}: {type(data).__name__}")

    for item in data.get("tasks") or []:
        if isinstance(item, dict) and item.get("instance_id") and item.get("split_tag"):
            split_map[str(item["instance_id"])] = str(item["split_tag"])
    for iid in data.get("train_discriminative_ids") or []:
        split_map.setdefault(str(iid), "train_discriminative")
    for iid in data.get("heldout_ids") or []:
        split_map.setdefault(str(iid), "heldout")

    if "instance_ids" in data and isinstance(data["instance_ids"], list):
        return [str(x) for x in data["instance_ids"]], split_map

    merged: list[str] = []
    for val in data.values():
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            for x in val:
                if x not in merged:
                    merged.append(x)
    return merged, split_map


def prepare_task_public(
    raw_task: dict[str, Any],
    base_repo_dir: str | Path,
) -> dict[str, Any]:
    """Construct zero-leakage `task_public` reusing `posttraining/cells/st_task.py` byte-for-byte."""
    st = _load_st_namespace()
    patch_text = str(raw_task.get("patch") or "")
    problem = str(raw_task.get("problem_statement") or "")

    with tempfile.TemporaryDirectory(prefix="ab_task_ctx_") as tmp_dir:
        work_repo = Path(tmp_dir) / "repo"
        _prepare_isolated_git_clone(
            Path(base_repo_dir),
            work_repo,
            raw_task.get("base_commit"),
        )

        def read_base(rel_path: str) -> str | None:
            direct = work_repo / rel_path
            if direct.is_file():
                return direct.read_bytes().decode("utf-8", errors="replace")
            nested = [cand for cand in work_repo.glob(f"*/{rel_path}") if cand.is_file()]
            if len(nested) == 1:
                return nested[0].read_bytes().decode("utf-8", errors="replace")
            return None

        context: list[dict[str, Any]] = []
        if patch_text.strip():
            rt = st["st_roundtrip"](patch_text, read_base)
            if rt.get("context"):
                context = list(rt["context"])
            else:
                files = st["st_parse_patch"](patch_text)
                context = list(st["st_context"](files, read_base))

        prompt = str(st["st_prompt"](problem, context))

    task_public: dict[str, Any] = {
        "instance_id": str(raw_task["instance_id"]),
        "repo": str(raw_task["repo"]),
        "base_commit": raw_task.get("base_commit"),
        "problem_statement": problem,
        "context": context,
        "prompt": prompt,
    }
    assert_no_leakage(task_public)
    return task_public


def _append_jsonl_atomic(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON record followed by `flush()` + `os.fsync()`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def evaluate_one_task(
    raw_task: dict[str, Any],
    *,
    arm: str,
    client: OpenAIChatClient,
    model: str,
    repos_root: Path,
    max_attempts: int | None,
    n_samples: int | None,
    temperature: float | None,
    max_tokens: int,
    seed: int | None,
    grade_all_candidates: bool,
    pytest_timeout: float,
    split_tag: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 1 zero-leakage rollout + Stage 2 hidden grading (+ Gate #3 post-hoc BoN)."""
    repo_dir = resolve_repo_dir(raw_task, repos_root)

    # Stage 1: Zero-leakage rollout (`patch` and `test_patch` stripped)
    task_public = prepare_task_public(raw_task, repo_dir)
    rollout = run_agent(
        task_public,
        arm=arm,
        client=client,
        model=model,
        base_repo_dir=repo_dir,
        max_attempts=max_attempts,
        n_samples=n_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )

    # Stage 2: Hidden grading on the locked winning candidate
    grading_task = {
        **raw_task,
        "context": task_public["context"],
        "prompt": task_public["prompt"],
    }
    winning_sample: dict[str, Any] = {
        "instance_id": task_public["instance_id"],
        "prompt": rollout["prompt"],
        "raw_output": rollout["raw_output"],
        "finish_reason": rollout["finish_reason"],
        "arm": arm,
        "model_id": model,
        "attempt_count": int(rollout["attempt_count"]),
    }
    if rollout.get("request_error"):
        winning_sample["request_error"] = rollout["request_error"]

    trajectory = evaluate_sample(
        grading_task,
        winning_sample,
        base_repo_dir=repo_dir,
        timeout_seconds=pytest_timeout,
    )
    validate_trajectory_record(trajectory)

    # Post-hoc Gate #3 (`harness_v2_bon` + `grade_all_candidates`): never fed back to Agent
    candidate_grades: list[dict[str, Any]] = []
    oracle_pass_at_n: bool | None = None
    candidates_passed_count: int | None = None

    if arm == "harness_v2_bon" and grade_all_candidates:
        selected_idx = int(rollout.get("selected_candidate_index", 0))
        patch_grade_cache: dict[str, dict[str, Any]] = {}
        if trajectory["parsed_patch"]:
            patch_grade_cache[trajectory["parsed_patch"]] = trajectory

        for cand in rollout.get("candidates") or []:
            c_idx = int(cand["candidate_index"])
            c_patch = str(cand.get("parsed_patch") or "")
            if c_idx == selected_idx:
                c_eval = trajectory
            elif c_patch and c_patch in patch_grade_cache:
                c_eval = patch_grade_cache[c_patch]
            else:
                c_sample = {
                    "instance_id": task_public["instance_id"],
                    "prompt": rollout["prompt"],
                    "raw_output": cand["raw_output"],
                    "finish_reason": cand["finish_reason"],
                    "arm": arm,
                    "model_id": model,
                    "attempt_count": 1,
                    "k": c_idx,
                }
                c_eval = evaluate_sample(
                    grading_task,
                    c_sample,
                    base_repo_dir=repo_dir,
                    timeout_seconds=pytest_timeout,
                )
                if c_eval["parsed_patch"]:
                    patch_grade_cache[c_eval["parsed_patch"]] = c_eval

            candidate_grades.append({
                "candidate_index": c_idx,
                "selected_by_verifier": c_idx == selected_idx,
                "verifier_tuple": cand["verifier_tuple"],
                "l2_status": cand["precheck"]["l2_status"],
                "pass_fail": c_eval["pass_fail"],
                "error_stage": c_eval["error_stage"],
                "error_subtype": c_eval["error_subtype"],
                "pytest_returncode": c_eval["pytest_returncode"],
            })

        candidates_passed_count = sum(
            1 for item in candidate_grades if item["pass_fail"] == "pass"
        )
        oracle_pass_at_n = bool(candidates_passed_count > 0)

    # Keep `<arm>_trajectories.jsonl` strictly validated by `eval_schema.validate_trajectory_record`
    validate_trajectory_record(trajectory)

    telemetry: dict[str, Any] = {
        "instance_id": trajectory["instance_id"],
        "arm": arm,
        "model_id": model,
        "split_tag": split_tag,
        "pass_fail": trajectory["pass_fail"],
        "error_stage": trajectory["error_stage"],
        "error_subtype": trajectory["error_subtype"],
        "attempt_count": trajectory["attempt_count"],
        "prompt_tokens": int(rollout.get("prompt_tokens", 0)),
        "completion_tokens": int(rollout.get("completion_tokens", 0)),
        "latency_seconds": float(rollout.get("latency_seconds", 0.0)),
        "reasoning_content": str(rollout.get("reasoning_content") or ""),
        "repair_trace": rollout.get("repair_trace") or [],
        "selected_candidate_index": rollout.get("selected_candidate_index"),
        "selected_verifier_tuple": rollout.get("selected_verifier_tuple"),
        "oracle_pass_at_n": oracle_pass_at_n,
        "candidates_passed_count": candidates_passed_count,
        "candidate_grades": candidate_grades,
        "n_fallback_triggered": bool(client.n_fallback_triggered),
        "seed_stripped": bool(client.seed_stripped),
    }
    return trajectory, telemetry


def build_enriched_funnel(
    trajectories: list[dict[str, Any]],
    telemetry_rows: list[dict[str, Any]],
    *,
    arm: str,
    model: str,
    split_map: dict[str, str],
) -> dict[str, Any]:
    """Compute error funnel plus token usage, attempt stats, split breakdown, and BoN Gate #3."""
    funnel = compute_error_funnel(trajectories)
    telem_by_id = {str(r["instance_id"]): r for r in telemetry_rows if "instance_id" in r}

    total_prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in telem_by_id.values())
    total_completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in telem_by_id.values())
    total_latency = round(
        sum(float(r.get("latency_seconds", 0.0)) for r in telem_by_id.values()),
        4,
    )
    mean_attempts = (
        round(
            sum(int(t.get("attempt_count", 1)) for t in trajectories) / len(trajectories),
            4,
        )
        if trajectories
        else 0.0
    )

    funnel["arm"] = arm
    funnel["model_id"] = model
    funnel["telemetry_summary"] = {
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "total_model_latency_seconds": total_latency,
        "mean_attempts": mean_attempts,
    }

    if split_map:
        by_split: dict[str, list[dict[str, Any]]] = {}
        for rec in trajectories:
            sp = split_map.get(str(rec["instance_id"]), "unknown")
            by_split.setdefault(sp, []).append(rec)
        funnel["by_split"] = {
            sp: compute_error_funnel(rows) for sp, rows in sorted(by_split.items())
        }

    bon_rows = [
        r for r in telem_by_id.values() if r.get("oracle_pass_at_n") is not None
    ]
    if bon_rows:
        valid_total = int(funnel["valid_total"])
        oracle_hits = sum(1 for r in bon_rows if r.get("oracle_pass_at_n") is True)
        verifier_hits = int(funnel["pass"])
        funnel["bon_gate3"] = {
            "graded_tasks": len(bon_rows),
            "verifier_pass_count": verifier_hits,
            "oracle_pass_at_n_count": oracle_hits,
            "verifier_pass_rate": round(verifier_hits / valid_total, 4) if valid_total else 0.0,
            "oracle_pass_at_n": round(oracle_hits / valid_total, 4) if valid_total else 0.0,
            "selection_gap": round((oracle_hits - verifier_hits) / valid_total, 4)
            if valid_total
            else 0.0,
        }

    return funnel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated Stage-1 rollout + Stage-2 hidden evaluation for A/B arms."
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=Path("configs/ab_subset.json"),
        help="Path to calibrated task subset JSON (default: configs/ab_subset.json).",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/public/tasks.jsonl"),
        help="Path to tasks.jsonl metadata (default: data/public/tasks.jsonl).",
    )
    parser.add_argument(
        "--repos-root",
        type=Path,
        default=Path("data/repos"),
        help="Root directory of local git repositories (default: data/repos).",
    )
    parser.add_argument(
        "--arm",
        choices=SUPPORTED_ARMS,
        required=True,
        help="Experimental arm (`baseline` | `harness_v2_repair` | `harness_v2_bon`).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="OpenAI-compatible server base URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Bearer API key for hosted OpenAI-compatible gateways (never written to disk).",
    )
    parser.add_argument(
        "--api-key-file",
        type=str,
        default="",
        help="Path to plain-text file holding the Bearer API key (stripped on read).",
    )
    parser.add_argument(
        "--min-interval-seconds",
        type=float,
        default=0.0,
        help="Thread-safe minimum interval in seconds between HTTP requests (default: 0.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum HTTP retries on 429/5xx or transient network errors (default: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="google/gemma-4-31B-it",
        help="Model identifier served at --base-url (default: google/gemma-4-31B-it).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for `<arm>_trajectories.jsonl`, `<arm>_telemetry.jsonl`, and `<arm>_funnel.json`.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Override max rollout attempts (defaults to arm preset).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Override Best-of-N candidate count (defaults to arm preset).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override sampling temperature (defaults to arm preset).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens per turn (default: 4096).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed (default: 42).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent task workers (default: 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N tasks in the subset.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip instance_ids already persisted in `<out_dir>/<arm>_trajectories.jsonl`.",
    )
    parser.add_argument(
        "--grade-all-candidates",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Post-hoc grade all BoN candidates for `oracle_pass_at_n` (enabled by default on `harness_v2_bon`).",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="HTTP request timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--pytest-timeout",
        type=float,
        default=180.0,
        help="Hidden evaluation pytest timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--fail-on-infra-error",
        action="store_true",
        help="Exit non-zero if any evaluated task ends in `infra_error` (useful for smoke gates).",
    )
    return parser.parse_args(argv)


def run_ab_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full or resumed A/B evaluation run and return the enriched funnel report."""
    tasks_by_id = load_tasks_jsonl(args.tasks)
    if args.subset and Path(args.subset).is_file():
        ordered_ids, split_map = load_subset_spec(args.subset)
    else:
        ordered_ids = sorted(tasks_by_id.keys())
        split_map = {}

    missing = [iid for iid in ordered_ids if iid not in tasks_by_id]
    if missing:
        raise KeyError(f"Tasks from subset missing in {args.tasks}: {missing[:10]}")

    if args.limit is not None:
        ordered_ids = ordered_ids[: max(0, int(args.limit))]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / f"{args.arm}_trajectories.jsonl"
    telem_path = out_dir / f"{args.arm}_telemetry.jsonl"
    funnel_path = out_dir / f"{args.arm}_funnel.json"

    completed_ids: set[str] = set()
    if args.resume and traj_path.is_file():
        existing_rows = load_trajectories_jsonl(traj_path)
        seen_resume: set[str] = set()
        dedup_rows: list[dict[str, Any]] = []
        for row in existing_rows:
            iid = str(row["instance_id"])
            if iid not in seen_resume:
                seen_resume.add(iid)
                dedup_rows.append(row)
        if len(dedup_rows) != len(existing_rows):
            # Rewrite deduplicated prefix atomically without altering existing records
            tmp_dedup = traj_path.with_suffix(".jsonl.tmp")
            with tmp_dedup.open("w", encoding="utf-8") as handle:
                for row in dedup_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            tmp_dedup.replace(traj_path)
        completed_ids = seen_resume
    elif not args.resume:
        traj_path.unlink(missing_ok=True)
        telem_path.unlink(missing_ok=True)

    pending_ids = [iid for iid in ordered_ids if iid not in completed_ids]
    eff_grade_all = (
        (args.arm == "harness_v2_bon")
        if args.grade_all_candidates is None
        else bool(args.grade_all_candidates)
    )

    resolved_key = resolve_api_key(
        api_key=args.api_key or None,
        api_key_file=args.api_key_file or None,
    )
    client = OpenAIChatClient(
        args.base_url,
        api_key=resolved_key,
        timeout=args.request_timeout,
        max_retries=args.max_retries,
        min_interval_seconds=args.min_interval_seconds,
    )
    write_lock = threading.Lock()

    def _worker(iid: str) -> tuple[str, str, str]:
        traj, telem = evaluate_one_task(
            tasks_by_id[iid],
            arm=args.arm,
            client=client,
            model=args.model,
            repos_root=Path(args.repos_root),
            max_attempts=args.max_attempts,
            n_samples=args.n_samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            grade_all_candidates=eff_grade_all,
            pytest_timeout=args.pytest_timeout,
            split_tag=split_map.get(iid, ""),
        )
        with write_lock:
            _append_jsonl_atomic(traj_path, traj)
            _append_jsonl_atomic(telem_path, telem)
        return iid, traj["pass_fail"], traj["error_subtype"]

    max_workers = max(1, int(args.concurrency))
    if max_workers == 1 or len(pending_ids) <= 1:
        for iid in pending_ids:
            _worker(iid)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, iid) for iid in pending_ids]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

    target_set = set(ordered_ids)
    all_trajs = [
        r for r in load_trajectories_jsonl(traj_path)
        if str(r["instance_id"]) in target_set
    ]
    # Deduplicate by instance_id preserving order
    unique_trajs_map: dict[str, dict[str, Any]] = {}
    for row in all_trajs:
        unique_trajs_map.setdefault(str(row["instance_id"]), row)
    final_trajs = [unique_trajs_map[iid] for iid in ordered_ids if iid in unique_trajs_map]

    all_telem = [
        r for r in _read_jsonl_dicts(telem_path)
        if str(r.get("instance_id")) in target_set
    ]

    funnel = build_enriched_funnel(
        final_trajs,
        all_telem,
        arm=args.arm,
        model=args.model,
        split_map=split_map,
    )
    funnel_path.write_text(json.dumps(funnel, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(format_funnel_table(funnel))
    tsum = funnel["telemetry_summary"]
    print(
        f"[{args.arm}] total={funnel['total']} pass={funnel['pass']} "
        f"pass_rate={funnel['rates']['pass_rate']:.4f} "
        f"mean_attempts={tsum['mean_attempts']:.2f} "
        f"tokens={tsum['total_tokens']} (prompt={tsum['total_prompt_tokens']}, "
        f"completion={tsum['total_completion_tokens']})"
    )
    if "bon_gate3" in funnel:
        g3 = funnel["bon_gate3"]
        print(
            f"[{args.arm} Gate #3] verifier_pass_rate={g3['verifier_pass_rate']:.4f} "
            f"oracle_pass_at_n={g3['oracle_pass_at_n']:.4f} "
            f"({g3['verifier_pass_count']} vs {g3['oracle_pass_at_n_count']})"
        )

    if args.fail_on_infra_error and int(funnel.get("infra_error", 0)) > 0:
        raise RuntimeError(
            f"Aborting due to {funnel['infra_error']} infra_error sample(s) in {args.arm}"
        )
    return funnel


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_ab_eval(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
