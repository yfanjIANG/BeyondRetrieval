"""Unified trajectory JSONL schema, validation, legacy mapping, and error-funnel statistics.

Pure Python standard-library module with zero GPU, Docker, or cloud-path dependencies.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

REQUIRED_FIELDS: tuple[str, ...] = (
    "instance_id",
    "prompt",
    "raw_output",
    "parsed_patch",
    "parse_status",
    "git_apply_status",
    "git_apply_stderr",
    "pytest_returncode",
    "pytest_stdout_stderr",
    "pass_fail",
    "error_stage",
    "error_subtype",
    "dropped_files",
    "arm",
    "model_id",
    "attempt_count",
)

PARSE_STATUSES: frozenset[str] = frozenset({
    "ok",
    "empty_patch",
    "truncated",
    "parse_fail",
    "request_error",
})

GIT_APPLY_STATUSES: frozenset[str] = frozenset({
    "applied",
    "apply_fail",
    "skipped",
})

PASS_FAIL_VALUES: frozenset[str] = frozenset({"pass", "fail"})

ERROR_STAGES: frozenset[str] = frozenset({
    "parse_fail",
    "apply_fail",
    "pytest_fail",
    "infra_error",
    "none",
})

ERROR_SUBTYPES: frozenset[str] = frozenset({
    "truncated",
    "syntax_parse_fail",
    "empty_patch",
    "protected_files_only",
    "search_not_found",
    "search_ambiguous",
    "git_apply_conflict",
    "pytest_assert_fail",
    "pytest_exit4_import_error",
    "pytest_timeout",
    "test_patch_apply_fail",
    "request_error",
    "sandbox_error",
    "none",
})


def _legacy_outcome(
    parse_status: str,
    git_apply_status: str,
    error_subtype: str,
) -> str:
    """Map unified statuses back to the legacy single-turn `outcome` field."""
    if parse_status == "request_error":
        return "request_error"
    if parse_status == "truncated" or error_subtype == "truncated":
        return "truncated"
    if parse_status == "empty_patch":
        return "no_change"
    if parse_status == "parse_fail":
        return "parse_fail"
    if git_apply_status == "apply_fail":
        return "apply_fail"
    if git_apply_status == "applied":
        return "applied"
    return "parse_fail"


def build_trajectory_record(
    *,
    instance_id: str,
    prompt: str,
    raw_output: str,
    parsed_patch: str,
    parse_status: str,
    git_apply_status: str,
    git_apply_stderr: str,
    pytest_returncode: int | None,
    pytest_stdout_stderr: str,
    pass_fail: str,
    error_stage: str,
    error_subtype: str,
    dropped_files: list[str] | tuple[str, ...] = (),
    arm: str = "baseline",
    model_id: str = "",
    attempt_count: int = 1,
    parse_error: str = "",
    git_apply_returncode: int | None = None,
    pytest_executed: bool | None = None,
    timed_out: bool = False,
    wall_seconds: float = 0.0,
    sample_k: int = 0,
    finish_reason: str = "stop",
    grading_error: str = "",
) -> dict[str, Any]:
    """Construct and validate a unified, backward-compatible trajectory record."""
    executed = (
        pytest_executed
        if pytest_executed is not None
        else (pytest_returncode is not None or bool(timed_out))
    )
    dropped_list = [str(p) for p in dropped_files]
    outcome = _legacy_outcome(parse_status, git_apply_status, error_subtype)
    reward = 1 if pass_fail == "pass" else 0

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "instance_id": str(instance_id),
        "prompt": str(prompt),
        "raw_output": str(raw_output),
        "parsed_patch": str(parsed_patch),
        "parse_status": parse_status,
        "git_apply_status": git_apply_status,
        "git_apply_stderr": str(git_apply_stderr),
        "pytest_returncode": pytest_returncode,
        "pytest_stdout_stderr": str(pytest_stdout_stderr),
        "pass_fail": pass_fail,
        "error_stage": error_stage,
        "error_subtype": error_subtype,
        "dropped_files": dropped_list,
        "arm": str(arm),
        "model_id": str(model_id),
        "attempt_count": int(attempt_count),
        # Diagnostic auxiliary fields
        "parse_error": str(parse_error),
        "git_apply_returncode": git_apply_returncode,
        "pytest_executed": bool(executed),
        "timed_out": bool(timed_out),
        "wall_seconds": round(float(wall_seconds), 4),
        # Backward-compatible legacy aliases (D27 / D28 / R01 / recompute consumers)
        "id": str(instance_id),
        "k": int(sample_k),
        "outcome": outcome,
        "patch": str(parsed_patch),
        "reward": reward,
        "finish_reason": str(finish_reason),
        "grading_error": str(grading_error),
    }
    validate_trajectory_record(record)
    return record


def validate_trajectory_record(record: dict[str, Any]) -> None:
    """Validate required fields, types, and stage-transition invariants on a trajectory record."""
    if not isinstance(record, dict):
        raise ValueError(f"Trajectory record must be a dict, got {type(record).__name__}")

    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Missing required trajectory fields: {missing}")

    if not isinstance(record["instance_id"], str) or not record["instance_id"].strip():
        raise ValueError("instance_id must be a non-empty string")

    for str_field in (
        "prompt",
        "raw_output",
        "parsed_patch",
        "git_apply_stderr",
        "pytest_stdout_stderr",
        "arm",
        "model_id",
    ):
        if not isinstance(record[str_field], str):
            raise ValueError(f"{str_field} must be a string, got {type(record[str_field]).__name__}")

    if not record["arm"].strip():
        raise ValueError("arm must be a non-empty string")

    if isinstance(record["attempt_count"], bool) or not isinstance(record["attempt_count"], int):
        raise ValueError("attempt_count must be an integer")
    if record["attempt_count"] < 1:
        raise ValueError(f"attempt_count must be >= 1, got {record['attempt_count']}")

    if not isinstance(record["dropped_files"], list) or not all(
        isinstance(p, str) for p in record["dropped_files"]
    ):
        raise ValueError("dropped_files must be a list of strings")

    if record["parse_status"] not in PARSE_STATUSES:
        raise ValueError(f"Invalid parse_status: {record['parse_status']!r}")
    if record["git_apply_status"] not in GIT_APPLY_STATUSES:
        raise ValueError(f"Invalid git_apply_status: {record['git_apply_status']!r}")
    if record["pass_fail"] not in PASS_FAIL_VALUES:
        raise ValueError(f"Invalid pass_fail: {record['pass_fail']!r}")
    if record["error_stage"] not in ERROR_STAGES:
        raise ValueError(f"Invalid error_stage: {record['error_stage']!r}")
    if record["error_subtype"] not in ERROR_SUBTYPES:
        raise ValueError(f"Invalid error_subtype: {record['error_subtype']!r}")

    rc = record["pytest_returncode"]
    if rc is not None and (isinstance(rc, bool) or not isinstance(rc, int)):
        raise ValueError(f"pytest_returncode must be int or None, got {rc!r}")

    # Mutual-exclusion & funnel stage invariants
    if record["pass_fail"] == "pass":
        if record["error_stage"] != "none" or record["error_subtype"] != "none":
            raise ValueError(
                "Passing record must have error_stage='none' and error_subtype='none'"
            )
        if record["parse_status"] != "ok" or record["git_apply_status"] != "applied":
            raise ValueError(
                "Passing record must have parse_status='ok' and git_apply_status='applied'"
            )
        if rc != 0:
            raise ValueError(f"Passing record must have pytest_returncode == 0, got {rc!r}")
    else:
        if record["error_stage"] == "none" or record["error_subtype"] == "none":
            raise ValueError("Failing record cannot have error_stage='none' or error_subtype='none'")

    if record["error_stage"] in ("parse_fail", "apply_fail") and rc is not None:
        raise ValueError(
            f"pytest_returncode must be None when error_stage={record['error_stage']!r}, got {rc!r}"
        )


def adapt_legacy_report_row(row: dict[str, Any], *, arm: str = "baseline") -> dict[str, Any]:
    """Convert a legacy dev_evaluation `results.json` row into a unified trajectory record."""
    iid = str(row.get("id") or row.get("instance_id") or "")
    status = str(row.get("status") or "")
    resolved = bool(row.get("resolved") is True)
    patch = str(row.get("agent_patch") or row.get("patch") or "")
    patch_chars = int(row.get("patch_chars", len(patch)) or 0)
    exit_code = row.get("test_exit_code")
    err = str(row.get("error") or "")
    test_out = str(row.get("test_output") or "")

    if resolved and status == "passed":
        return build_trajectory_record(
            instance_id=iid,
            prompt="",
            raw_output="",
            parsed_patch=patch,
            parse_status="ok",
            git_apply_status="applied",
            git_apply_stderr="",
            pytest_returncode=0 if exit_code is None else int(exit_code),
            pytest_stdout_stderr=test_out,
            pass_fail="pass",
            error_stage="none",
            error_subtype="none",
            arm=arm,
            grading_error=err,
        )

    if status == "patch_apply_error" or err.startswith("Failed to apply agent patch:"):
        return build_trajectory_record(
            instance_id=iid,
            prompt="",
            raw_output="",
            parsed_patch=patch,
            parse_status="ok",
            git_apply_status="apply_fail",
            git_apply_stderr=err or test_out,
            pytest_returncode=None,
            pytest_stdout_stderr="",
            pass_fail="fail",
            error_stage="apply_fail",
            error_subtype="git_apply_conflict",
            arm=arm,
            grading_error=err,
        )

    if patch_chars == 0 and exit_code in (None, -1):
        return build_trajectory_record(
            instance_id=iid,
            prompt="",
            raw_output="",
            parsed_patch="",
            parse_status="empty_patch",
            git_apply_status="skipped",
            git_apply_stderr="",
            pytest_returncode=None,
            pytest_stdout_stderr="",
            pass_fail="fail",
            error_stage="parse_fail",
            error_subtype="empty_patch",
            arm=arm,
            parse_error=err,
            grading_error=err,
        )

    py_rc = None if exit_code in (None, -1) else int(exit_code)
    subtype = "pytest_exit4_import_error" if py_rc == 4 else "pytest_assert_fail"
    return build_trajectory_record(
        instance_id=iid,
        prompt="",
        raw_output="",
        parsed_patch=patch,
        parse_status="ok",
        git_apply_status="applied",
        git_apply_stderr="",
        pytest_returncode=py_rc,
        pytest_stdout_stderr=test_out,
        pass_fail="fail",
        error_stage="pytest_fail",
        error_subtype=subtype,
        arm=arm,
        grading_error=err,
    )


def load_trajectories_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate all trajectory rows from a JSONL file."""
    records: list[dict[str, Any]] = []
    jsonl_path = Path(path)
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                validate_trajectory_record(rec)
            except Exception as exc:
                raise ValueError(f"{jsonl_path}:{lineno}: {exc}") from exc
            records.append(rec)
    return records


def write_trajectories_jsonl(
    records: Iterable[dict[str, Any]],
    path: str | Path,
) -> int:
    """Validate and atomically write trajectory records to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            validate_trajectory_record(rec)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    tmp_path.replace(out_path)
    return count


def _summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    stage_counts = collections.Counter(r["error_stage"] for r in rows)
    subtype_counts = collections.Counter(r["error_subtype"] for r in rows)

    parse_fail = stage_counts.get("parse_fail", 0)
    apply_fail = stage_counts.get("apply_fail", 0)
    pytest_fail = stage_counts.get("pytest_fail", 0)
    passed = stage_counts.get("none", 0)
    infra_error = stage_counts.get("infra_error", 0)

    if parse_fail + apply_fail + pytest_fail + passed + infra_error != total:
        raise AssertionError("Funnel stage counts do not sum to total")

    valid_total = total - infra_error
    parsed_ok = valid_total - parse_fail
    applied_ok = parsed_ok - apply_fail

    return {
        "total": total,
        "valid_total": valid_total,
        "parse_fail": parse_fail,
        "apply_fail": apply_fail,
        "pytest_fail": pytest_fail,
        "pass": passed,
        "infra_error": infra_error,
        "dropped_files_runs": sum(1 for r in rows if r["dropped_files"]),
        "subtypes": dict(sorted(subtype_counts.items())),
        "rates": {
            "pass_rate": round(passed / valid_total, 4) if valid_total > 0 else 0.0,
            "parse_pass_rate": round(parsed_ok / valid_total, 4) if valid_total > 0 else 0.0,
            "apply_pass_rate_given_parsed": (
                round(applied_ok / parsed_ok, 4) if parsed_ok > 0 else 0.0
            ),
            "pytest_pass_rate_given_applied": (
                round(passed / applied_ok, 4) if applied_ok > 0 else 0.0
            ),
        },
    }


def compute_error_funnel(
    source: str | Path | Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compute a deterministic, conserved error-classification funnel from JSONL or dicts."""
    if isinstance(source, (str, Path)):
        records = load_trajectories_jsonl(source)
    else:
        records = list(source)
        for rec in records:
            validate_trajectory_record(rec)

    overall = _summarize_bucket(records)
    by_arm_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_arm_rows[rec["arm"]].append(rec)

    overall["by_arm"] = {
        arm: _summarize_bucket(arm_rows)
        for arm, arm_rows in sorted(by_arm_rows.items())
    }
    return overall


def format_funnel_table(funnel: dict[str, Any]) -> str:
    """Format a compact ASCII summary of the error funnel."""
    lines = [
        "arm | total | parse_fail | apply_fail | pytest_fail | pass | infra_error | pass_rate",
        "--- | ---: | ---: | ---: | ---: | ---: | ---: | ---:",
    ]
    for arm, bucket in funnel.get("by_arm", {}).items():
        lines.append(
            f"{arm} | {bucket['total']} | {bucket['parse_fail']} | {bucket['apply_fail']} | "
            f"{bucket['pytest_fail']} | {bucket['pass']} | {bucket['infra_error']} | "
            f"{bucket['rates']['pass_rate']:.4f}"
        )
    if len(funnel.get("by_arm", {})) != 1:
        lines.append(
            f"ALL | {funnel['total']} | {funnel['parse_fail']} | {funnel['apply_fail']} | "
            f"{funnel['pytest_fail']} | {funnel['pass']} | {funnel['infra_error']} | "
            f"{funnel['rates']['pass_rate']:.4f}"
        )
    return "\n".join(lines)
