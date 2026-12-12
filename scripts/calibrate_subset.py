"""Zero-GPU Gold / Null blind calibration on local repositories to lock a clean A/B subset.

Reuses `resolve_repo_dir`, `extract_patch_paths`, `check_and_apply_patch`, and `run_pytest`
from `scripts/eval_harness.py` without invoking any LLM or installing any packages.
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from scripts.eval_harness import (
        check_and_apply_patch,
        extract_patch_paths,
        resolve_repo_dir,
        run_pytest,
    )
except ImportError:  # pragma: no cover
    from eval_harness import (  # type: ignore[no-redef]
        check_and_apply_patch,
        extract_patch_paths,
        resolve_repo_dir,
        run_pytest,
    )


def _clone_at_commit(repo_dir: Path, dest_dir: Path, base_commit: str) -> None:
    subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-checkout", str(repo_dir), str(dest_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(dest_dir), "checkout", "-q", "--detach", base_commit],
        check=True,
        capture_output=True,
        text=True,
    )


def _reset_test_paths(repo_dir: Path, paths: Sequence[str]) -> None:
    for rel in paths:
        tracked = (
            subprocess.run(
                ["git", "-C", str(repo_dir), "cat-file", "-e", f"HEAD:{rel}"],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        if tracked:
            subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", "-q", "HEAD", "--", rel],
                capture_output=True,
                check=True,
            )
        else:
            cand = repo_dir / rel
            if cand.exists() or cand.is_symlink():
                cand.unlink()


def _classify_failure_detail(py_res: dict[str, Any] | None, apply_status: str) -> str:
    if apply_status != "applied" or py_res is None:
        return f"apply_{apply_status}"
    if py_res["timed_out"]:
        return "timeout"
    rc = py_res["pytest_returncode"]
    output = py_res["pytest_stdout_stderr"]
    m_mod = re.search(r"ModuleNotFoundError: No module named '([^']+)'", output)
    if m_mod:
        return f"missing_module:{m_mod.group(1)}"
    if "recursive dependency involving fixture 'httpbin'" in output or "fixture 'httpbin' not found" in output:
        return "missing_fixture:httpbin(pytest-httpbin)"
    if "ImportError" in output and rc == 4:
        return "conftest_import_error(rc=4)"
    return f"rc={rc}"


def calibrate_one_task(
    task: dict[str, Any],
    *,
    repos_root: Path,
    split_tag: str,
    d27_rate: float | None,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Run isolated Gold Check (`exit==0`) and Null Check (`exit==1`) on one task."""
    t0 = time.monotonic()
    iid = str(task["instance_id"])
    repo_name = str(task["repo"])
    base_commit = str(task["base_commit"])
    repo_dir = resolve_repo_dir(task, repos_root)
    tp_paths = extract_patch_paths(task["test_patch"])
    tp_py_files = [p for p in tp_paths if p.endswith(".py")]

    with tempfile.TemporaryDirectory(prefix=f"calib_{iid}_") as tmp:
        tmp_path = Path(tmp)

        # 1. Null Check: clean base_commit + test_patch ONLY (bypassing empty-patch shortcut)
        null_dir = tmp_path / "null"
        _clone_at_commit(repo_dir, null_dir, base_commit)
        null_tp_apply = check_and_apply_patch(null_dir, task["test_patch"])
        null_py: dict[str, Any] | None = None
        if null_tp_apply["git_apply_status"] == "applied":
            null_py = run_pytest(null_dir, test_files=tp_py_files, timeout_seconds=timeout_seconds)

        # 2. Gold Check: clean base_commit + reference patch + test_patch
        gold_dir = tmp_path / "gold"
        _clone_at_commit(repo_dir, gold_dir, base_commit)
        gold_patch_apply = check_and_apply_patch(gold_dir, task["patch"])
        gold_tp_apply = {"git_apply_status": "skipped", "git_apply_stderr": ""}
        gold_py: dict[str, Any] | None = None
        if gold_patch_apply["git_apply_status"] == "applied":
            _reset_test_paths(gold_dir, tp_paths)
            gold_tp_apply = check_and_apply_patch(gold_dir, task["test_patch"])
            if gold_tp_apply["git_apply_status"] == "applied":
                gold_py = run_pytest(gold_dir, test_files=tp_py_files, timeout_seconds=timeout_seconds)

    gold_pass = bool(
        gold_patch_apply["git_apply_status"] == "applied"
        and gold_tp_apply["git_apply_status"] == "applied"
        and gold_py is not None
        and gold_py["pytest_returncode"] == 0
        and not gold_py["timed_out"]
    )
    null_exit1 = bool(
        null_tp_apply["git_apply_status"] == "applied"
        and null_py is not None
        and null_py["pytest_returncode"] == 1
        and not null_py["timed_out"]
    )
    both_clean = gold_pass and null_exit1

    gold_detail = "ok(rc=0)" if gold_pass else _classify_failure_detail(
        gold_py,
        gold_tp_apply["git_apply_status"]
        if gold_patch_apply["git_apply_status"] == "applied"
        else gold_patch_apply["git_apply_status"],
    )
    null_detail = "ok(rc=1)" if null_exit1 else _classify_failure_detail(
        null_py,
        null_tp_apply["git_apply_status"],
    )

    if both_clean:
        drop_reason = "none"
    elif not gold_pass and not null_exit1 and gold_detail == null_detail:
        drop_reason = gold_detail
    elif not gold_pass:
        drop_reason = f"gold:{gold_detail}"
    else:
        drop_reason = f"null:{null_detail}"

    return {
        "instance_id": iid,
        "repo": repo_name,
        "base_commit": base_commit,
        "split_tag": split_tag,
        "d27_base_pass_rate": d27_rate,
        "test_files": tp_py_files,
        "gold_patch_apply_status": gold_patch_apply["git_apply_status"],
        "gold_test_patch_apply_status": gold_tp_apply["git_apply_status"],
        "gold_pytest_returncode": gold_py["pytest_returncode"] if gold_py else None,
        "gold_timed_out": gold_py["timed_out"] if gold_py else False,
        "gold_pass": gold_pass,
        "null_test_patch_apply_status": null_tp_apply["git_apply_status"],
        "null_pytest_returncode": null_py["pytest_returncode"] if null_py else None,
        "null_timed_out": null_py["timed_out"] if null_py else False,
        "null_exit1": null_exit1,
        "both_clean": both_clean,
        "drop_reason": drop_reason,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }


def select_tasks_for_split(
    split: str,
    t16_cfg: dict[str, Any],
    r02_cfg: dict[str, Any],
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """Return `(ordered_ids, split_tags, d27_rates)` for the requested split."""
    train_set = set(t16_cfg["train"])
    heldout_set = set(t16_cfg["heldout"])
    d27_rates: dict[str, float] = {
        k: float(v)
        for k, v in (r02_cfg.get("stage_constants", {}).get("R02_D27_RATES") or {}).items()
    }
    priority_ids = list(r02_cfg["task_ids"])
    discriminative_set = {iid for iid in priority_ids if iid in train_set}

    split_tags: dict[str, str] = {}
    for iid in train_set | heldout_set:
        if iid in heldout_set:
            split_tags[iid] = "heldout"
        elif iid in discriminative_set:
            split_tags[iid] = "train_discriminative"
        else:
            split_tags[iid] = "train_other"

    if split == "priority47":
        ordered = priority_ids
    elif split == "train":
        ordered = list(t16_cfg["train"])
    elif split == "heldout":
        ordered = list(t16_cfg["heldout"])
    elif split == "all":
        ordered = sorted(train_set | heldout_set)
    else:
        raise ValueError(f"Unsupported split: {split!r}")
    return ordered, split_tags, d27_rates


def deterministic_cap_subset(clean_rows: list[dict[str, Any]], max_tasks: int) -> list[dict[str, Any]]:
    """If `len(clean_rows) <= max_tasks`, keep all in original order; else round-robin across repos."""
    if len(clean_rows) <= max_tasks:
        return list(clean_rows)

    by_repo: dict[str, collections.deque[dict[str, Any]]] = {}
    for row in clean_rows:
        by_repo.setdefault(row["repo"], collections.deque()).append(row)

    picked_ids: set[str] = set()
    repo_names = sorted(by_repo)
    while len(picked_ids) < max_tasks and any(by_repo.values()):
        for rname in repo_names:
            if by_repo[rname] and len(picked_ids) < max_tasks:
                picked_ids.add(by_repo[rname].popleft()["instance_id"])

    return [row for row in clean_rows if row["instance_id"] in picked_ids]


def summarize_by_repo(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)

    out: dict[str, dict[str, Any]] = {}
    for repo, rlist in sorted(by_repo.items()):
        drops = collections.Counter(r["drop_reason"] for r in rlist if not r["both_clean"])
        out[repo] = {
            "total": len(rlist),
            "gold_pass": sum(1 for r in rlist if r["gold_pass"]),
            "null_exit1": sum(1 for r in rlist if r["null_exit1"]),
            "both_clean": sum(1 for r in rlist if r["both_clean"]),
            "drop_reasons": dict(drops.most_common()),
        }
    return out


def format_repo_table(by_repo: dict[str, dict[str, Any]]) -> str:
    lines = [
        "repo | total | gold_pass | null_exit1 | both_clean | top_drop_reasons",
        "--- | ---: | ---: | ---: | ---: | ---",
    ]
    tot = gp = ne = bc = 0
    for repo, info in by_repo.items():
        tot += info["total"]
        gp += info["gold_pass"]
        ne += info["null_exit1"]
        bc += info["both_clean"]
        reasons = ", ".join(f"{k} ({v})" for k, v in info["drop_reasons"].items()) or "none"
        lines.append(
            f"{repo} | {info['total']} | {info['gold_pass']} | {info['null_exit1']} | "
            f"{info['both_clean']} | {reasons}"
        )
    lines.append(f"TOTAL | {tot} | {gp} | {ne} | {bc} | -")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="calibrate_subset.py",
        description="Run Gold + Null blind calibration on local git repositories.",
    )
    parser.add_argument("--tasks", type=Path, default=ROOT_DIR / "data" / "public" / "tasks.jsonl")
    parser.add_argument(
        "--subset",
        type=Path,
        default=None,
        help="Optional locked subset JSON (e.g. configs/ab_subset.json) to verify directly without t16/r02 configs.",
    )
    parser.add_argument("--t16-config", type=Path, default=ROOT_DIR / "posttraining" / "configs" / "t16.json")
    parser.add_argument("--r02-config", type=Path, default=ROOT_DIR / "posttraining" / "configs" / "r02.json")
    parser.add_argument("--repos-root", type=Path, default=ROOT_DIR / "data" / "repos")
    parser.add_argument(
        "--split",
        choices=("priority47", "train", "heldout", "all"),
        default="priority47",
        help="Task slice from T16 to calibrate (default: priority47 = 31 discriminative train + 16 heldout).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of tasks to run.")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-pytest timeout in seconds (default: 45).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel calibration workers (default: 8).")
    parser.add_argument("--min-clean", type=int, default=20, help="Minimum clean tasks required to lock subset.")
    parser.add_argument("--max-subset", type=int, default=45, help="Maximum tasks in locked subset.")
    parser.add_argument(
        "--report-out",
        type=Path,
        default=ROOT_DIR / "configs" / "calibration_report.json",
    )
    parser.add_argument(
        "--subset-out",
        type=Path,
        default=ROOT_DIR / "configs" / "ab_subset.json",
    )
    parser.add_argument(
        "--no-write-subset",
        action="store_true",
        help="Run calibration and write --report-out only, without modifying --subset-out.",
    )
    parser.add_argument(
        "--fail-below-min-clean",
        action="store_true",
        help="Exit with code 1 if clean tasks fall below --min-clean (for preflight gates).",
    )
    args = parser.parse_args(argv)

    started = time.monotonic()
    tasks_by_id = {
        json.loads(line)["instance_id"]: json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if args.subset is not None:
        sub_cfg = json.loads(args.subset.read_text(encoding="utf-8"))
        ordered_ids = [str(x) for x in sub_cfg["instance_ids"]]
        split_tags: dict[str, str] = {}
        d27_rates: dict[str, float] = {}
        for iid in sub_cfg.get("train_discriminative_ids") or []:
            split_tags[str(iid)] = "train_discriminative"
        for iid in sub_cfg.get("heldout_ids") or []:
            split_tags[str(iid)] = "heldout"
        for item in sub_cfg.get("tasks") or []:
            iid = str(item["instance_id"])
            if item.get("split_tag"):
                split_tags[iid] = str(item["split_tag"])
            if item.get("d27_base_pass_rate") is not None:
                d27_rates[iid] = float(item["d27_base_pass_rate"])
        for iid in ordered_ids:
            split_tags.setdefault(iid, "unknown")
        split_label = f"subset:{args.subset.name}"
    else:
        t16_cfg = json.loads(args.t16_config.read_text(encoding="utf-8"))
        r02_cfg = json.loads(args.r02_config.read_text(encoding="utf-8"))
        ordered_ids, split_tags, d27_rates = select_tasks_for_split(args.split, t16_cfg, r02_cfg)
        split_label = args.split
    if args.limit is not None:
        ordered_ids = ordered_ids[: args.limit]

    def _job(iid: str) -> dict[str, Any]:
        return calibrate_one_task(
            tasks_by_id[iid],
            repos_root=args.repos_root,
            split_tag=split_tags[iid],
            d27_rate=d27_rates.get(iid),
            timeout_seconds=args.timeout,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rows = list(pool.map(_job, ordered_ids))

    total_seconds = round(time.monotonic() - started, 2)
    by_repo = summarize_by_repo(rows)
    clean_rows = [r for r in rows if r["both_clean"]]
    split_clean_counts = dict(sorted(collections.Counter(r["split_tag"] for r in clean_rows).items()))

    try:
        rel_py = str(Path(sys.executable).relative_to(ROOT_DIR))
    except ValueError:
        rel_py = sys.executable

    report = {
        "split": split_label,
        "limit": args.limit,
        "timeout_seconds": args.timeout,
        "python_executable": rel_py,
        "python_version": sys.version.split()[0],
        "wall_seconds": total_seconds,
        "totals": {
            "evaluated": len(rows),
            "gold_pass": sum(1 for r in rows if r["gold_pass"]),
            "null_exit1": sum(1 for r in rows if r["null_exit1"]),
            "both_clean": len(clean_rows),
            "clean_by_split_tag": split_clean_counts,
        },
        "by_repo": by_repo,
        "tasks": rows,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_repo_table(by_repo))
    print(
        f"\nCalibrated {len(rows)} tasks in {total_seconds}s: "
        f"both_clean={len(clean_rows)} (by split: {split_clean_counts}) -> {args.report_out}"
    )

    skip_write_subset = bool(
        args.no_write_subset
        or (
            args.subset is not None
            and args.subset.resolve() == args.subset_out.resolve()
        )
    )

    if len(clean_rows) >= args.min_clean and not skip_write_subset:
        selected = deterministic_cap_subset(clean_rows, args.max_subset)
        repo_counts = dict(sorted(collections.Counter(r["repo"] for r in selected).items()))
        split_counts = dict(sorted(collections.Counter(r["split_tag"] for r in selected).items()))
        subset_payload = {
            "name": "ab_subset_v1",
            "source_split": args.split,
            "selection_rule": (
                "Deterministic, zero-cherry-pick filter: keep all tasks from the frozen Priority-47 slice "
                "(31 D27 0<p<1 train_discriminative + 16 heldout tasks in posttraining/configs/r02.json) "
                "that pass both Gold Check (reference patch + test_patch -> pytest exit 0) and Null Check "
                "(clean base_commit + test_patch -> pytest exit 1) within 45s in local offline .venv-adk, "
                "preserving sorted instance_id order."
            ),
            "python_executable": rel_py,
            "python_version": sys.version.split()[0],
            "timeout_seconds": args.timeout,
            "total_tasks": len(selected),
            "repo_counts": repo_counts,
            "split_counts": split_counts,
            "instance_ids": [r["instance_id"] for r in selected],
            "train_discriminative_ids": [
                r["instance_id"] for r in selected if r["split_tag"] == "train_discriminative"
            ],
            "heldout_ids": [
                r["instance_id"] for r in selected if r["split_tag"] == "heldout"
            ],
            "tasks": [
                {
                    "instance_id": r["instance_id"],
                    "repo": r["repo"],
                    "base_commit": r["base_commit"],
                    "split_tag": r["split_tag"],
                    "d27_base_pass_rate": r["d27_base_pass_rate"],
                    "test_files": r["test_files"],
                }
                for r in selected
            ],
        }
        args.subset_out.parent.mkdir(parents=True, exist_ok=True)
        args.subset_out.write_text(
            json.dumps(subset_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"Locked {len(selected)} clean tasks into {args.subset_out} "
            f"(repos={repo_counts}, splits={split_counts})"
        )
    elif len(clean_rows) < args.min_clean:
        print(
            f"Clean task count ({len(clean_rows)}) < min_clean ({args.min_clean}); "
            f"skipped writing {args.subset_out}.",
            file=sys.stderr if args.fail_below_min_clean else sys.stdout,
        )
        if args.fail_below_min_clean:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
