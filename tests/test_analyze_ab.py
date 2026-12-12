"""Zero-GPU offline unit tests for Phase 3 A/B analyzer (`scripts/analyze_ab.py`) and preflight guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.analyze_ab import (
    VERDICT_HOLD,
    VERDICT_PASS,
    analyze_run_dir,
    exact_mcnemar_pvalue,
    main as analyze_ab_main,
    render_markdown_report,
)
from scripts.calibrate_subset import main as calibrate_subset_main
from scripts.eval_schema import build_trajectory_record

ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_traj(
    instance_id: str,
    *,
    arm: str,
    stage: str,
    subtype: str | None = None,
    attempt_count: int = 1,
    wall_seconds: float = 1.5,
    pytest_output: str = "STDOUT:\n1 passed\nSTDERR:\n",
) -> dict[str, Any]:
    """Construct a schema-valid trajectory row for each funnel stage."""
    if stage == "none":
        return build_trajectory_record(
            instance_id=instance_id,
            prompt="## Issue\nFix bug\n",
            raw_output="pkg/mod.py\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n",
            parsed_patch="diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1 @@\n-x\n+y\n",
            parse_status="ok",
            git_apply_status="applied",
            git_apply_stderr="",
            pytest_returncode=0,
            pytest_stdout_stderr=pytest_output,
            pass_fail="pass",
            error_stage="none",
            error_subtype="none",
            arm=arm,
            model_id="google/gemma-4-31B-it",
            attempt_count=attempt_count,
            wall_seconds=wall_seconds,
        )
    if stage == "pytest_fail":
        return build_trajectory_record(
            instance_id=instance_id,
            prompt="## Issue\nFix bug\n",
            raw_output="pkg/mod.py\n<<<<<<< SEARCH\nx\n=======\nz\n>>>>>>> REPLACE\n",
            parsed_patch="diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1 @@\n-x\n+z\n",
            parse_status="ok",
            git_apply_status="applied",
            git_apply_stderr="",
            pytest_returncode=1,
            pytest_stdout_stderr="STDOUT:\n1 failed\nSTDERR:\nAssertionError\n" if pytest_output != "" else "",
            pass_fail="fail",
            error_stage="pytest_fail",
            error_subtype=subtype or "pytest_assert_fail",
            arm=arm,
            model_id="google/gemma-4-31B-it",
            attempt_count=attempt_count,
            wall_seconds=wall_seconds,
        )
    if stage == "apply_fail":
        return build_trajectory_record(
            instance_id=instance_id,
            prompt="## Issue\nFix bug\n",
            raw_output="pkg/mod.py\n<<<<<<< SEARCH\nmissing\n=======\nz\n>>>>>>> REPLACE\n",
            parsed_patch="",
            parse_status="ok",
            git_apply_status="apply_fail",
            git_apply_stderr="SEARCH found 0 times in pkg/mod.py",
            pytest_returncode=None,
            pytest_stdout_stderr="",
            pass_fail="fail",
            error_stage="apply_fail",
            error_subtype=subtype or "search_not_found",
            arm=arm,
            model_id="google/gemma-4-31B-it",
            attempt_count=attempt_count,
            wall_seconds=wall_seconds,
        )
    # parse_fail
    return build_trajectory_record(
        instance_id=instance_id,
        prompt="## Issue\nFix bug\n",
        raw_output="unformatted thoughts",
        parsed_patch="",
        parse_status="parse_fail",
        git_apply_status="skipped",
        git_apply_stderr="",
        pytest_returncode=None,
        pytest_stdout_stderr="",
        pass_fail="fail",
        error_stage="parse_fail",
        error_subtype=subtype or "syntax_parse_fail",
        arm=arm,
        model_id="google/gemma-4-31B-it",
        attempt_count=attempt_count,
        wall_seconds=wall_seconds,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------------------
# 1. Full 3-Arm Analysis Tied to Real `configs/ab_subset.json` + McNemar + Gates
# ------------------------------------------------------------------------------
def test_full_three_arm_analysis_with_real_ab_subset_and_all_gates_passed(tmp_path: Path) -> None:
    subset_path = ROOT_DIR / "configs" / "ab_subset.json"
    subset_data = json.loads(subset_path.read_text(encoding="utf-8"))
    ids: list[str] = list(subset_data["instance_ids"])
    assert len(ids) == 32

    run_dir = tmp_path / "run_3arms"

    # Exact McNemar unit checks
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(3, 3) == 1.0
    assert exact_mcnemar_pvalue(6, 0) == pytest.approx(2.0 / 64.0)
    assert exact_mcnemar_pvalue(7, 1) == pytest.approx(18.0 / 256.0)

    # Baseline (32 tasks):
    #   idx 0..3   (4 tasks)  -> pass
    #   idx 4..11  (8 tasks)  -> parse_fail
    #   idx 12..15 (4 tasks)  -> apply_fail
    #   idx 16..31 (16 tasks) -> pytest_fail
    base_trajs: list[dict[str, Any]] = []
    base_telem: list[dict[str, Any]] = []
    for idx, iid in enumerate(ids):
        if idx < 4:
            st = "none"
        elif idx < 12:
            st = "parse_fail"
        elif idx < 16:
            st = "apply_fail"
        else:
            st = "pytest_fail"
        base_trajs.append(_make_traj(iid, arm="baseline", stage=st, attempt_count=1, wall_seconds=1.0))
        base_telem.append({
            "instance_id": iid,
            "arm": "baseline",
            "prompt_tokens": 1000,
            "completion_tokens": 300,
            "latency_seconds": 2.0,
        })

    # harness_v2_repair (32 tasks):
    #   idx 0      (1 task)   -> Regressed (Base Pass -> v2 Fail: pytest_fail)
    #   idx 1..3   (3 tasks)  -> Both Pass
    #   idx 4..10  (7 tasks)  -> Fixed (Base Fail -> v2 Pass)  => total pass = 10/32 (31.25%), net_gain = +6
    #   idx 11     (1 task)   -> apply_fail (parse+apply fail = 1/32 = 3.125% < 5%)
    #   idx 12..31 (20 tasks) -> pytest_fail
    repair_trajs: list[dict[str, Any]] = []
    repair_telem: list[dict[str, Any]] = []
    for idx, iid in enumerate(ids):
        if idx == 0:
            st = "pytest_fail"
            att = 3
        elif 1 <= idx <= 10:
            st = "none"
            att = 1 if idx <= 3 else 2
        elif idx == 11:
            st = "apply_fail"
            att = 3
        else:
            st = "pytest_fail"
            att = 2
        repair_trajs.append(_make_traj(iid, arm="harness_v2_repair", stage=st, attempt_count=att, wall_seconds=1.5))
        repair_telem.append({
            "instance_id": iid,
            "arm": "harness_v2_repair",
            "prompt_tokens": 1000 * att,
            "completion_tokens": 350 * att,
            "latency_seconds": 2.0 * att,
        })

    # harness_v2_bon (32 tasks):
    #   idx 0..3   (4 tasks)  -> Both Pass
    #   idx 4..9   (6 tasks)  -> Fixed (b=6, c=0 => p = 2/64 = 0.03125), total Verifier pass = 10/32 (31.25%)
    #   idx 10..11 (2 tasks)  -> Verifier fail (pytest_fail), BUT `oracle_pass_at_n = True`! => Oracle = 12/32 (37.5%)
    #   idx 12..31 (20 tasks) -> pytest_fail, `oracle_pass_at_n = False` (0 parse/apply fails => 0.0% < 5%)
    bon_trajs: list[dict[str, Any]] = []
    bon_telem: list[dict[str, Any]] = []
    for idx, iid in enumerate(ids):
        st = "none" if idx <= 9 else "pytest_fail"
        oracle_ok = idx <= 11
        bon_trajs.append(_make_traj(iid, arm="harness_v2_bon", stage=st, attempt_count=4, wall_seconds=2.0))
        bon_telem.append({
            "instance_id": iid,
            "arm": "harness_v2_bon",
            "prompt_tokens": 1600,
            "completion_tokens": 1200,
            "latency_seconds": 4.0,
            "oracle_pass_at_n": oracle_ok,
            "candidates_passed_count": 1 if oracle_ok else 0,
        })

    _write_jsonl(run_dir / "baseline_trajectories.jsonl", base_trajs)
    _write_jsonl(run_dir / "baseline_telemetry.jsonl", base_telem)
    _write_jsonl(run_dir / "harness_v2_repair_trajectories.jsonl", repair_trajs)
    _write_jsonl(run_dir / "harness_v2_repair_telemetry.jsonl", repair_telem)
    _write_jsonl(run_dir / "harness_v2_bon_trajectories.jsonl", bon_trajs)
    _write_jsonl(run_dir / "harness_v2_bon_telemetry.jsonl", bon_telem)

    out_md = tmp_path / "REPORT_ab.md"
    out_json = tmp_path / "REPORT_ab.json"
    rc = analyze_ab_main([
        "--run-dir", str(run_dir),
        "--subset", str(subset_path),
        "--out-md", str(out_md),
        "--out-json", str(out_json),
    ])
    assert rc == 0
    assert out_md.is_file()
    assert out_json.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    md_text = out_md.read_text(encoding="utf-8")

    # Table 1: Funnel rates
    f_rows = {r["arm"]: r for r in report["table1_funnel"]["rows"]}
    assert f_rows["baseline"]["parse_apply_fail_rate"] == pytest.approx(12 / 32, abs=1e-4)
    assert f_rows["harness_v2_repair"]["parse_apply_fail_rate"] == pytest.approx(1 / 32, abs=1e-4)
    assert f_rows["harness_v2_bon"]["parse_apply_fail_rate"] == 0.0
    assert f_rows["harness_v2_repair"]["pass_rate"] == pytest.approx(10 / 32, abs=1e-4)

    # Table 2: Split (21 train_discriminative + 11 heldout) and Repo (16 rich, 12 fastapi, 3 requests, 1 httpx)
    by_split = report["table2_breakdown"]["by_split"]
    assert by_split["train_discriminative"]["baseline"]["valid_total"] == 21
    assert by_split["heldout"]["baseline"]["valid_total"] == 11
    by_repo = report["table2_breakdown"]["by_repo"]
    assert by_repo["Textualize/rich"]["baseline"]["valid_total"] == 16
    assert by_repo["fastapi/fastapi"]["baseline"]["valid_total"] == 12
    assert by_repo["psf/requests"]["baseline"]["valid_total"] == 3
    assert by_repo["encode/httpx"]["baseline"]["valid_total"] == 1

    # Table 3: Paired comparisons + exact McNemar p-values + Fixed/Regressed IDs
    paired = {p["treatment_arm"]: p for p in report["table3_paired"]}
    p_rep = paired["harness_v2_repair"]
    assert (p_rep["both_pass"], p_rep["fixed"], p_rep["regressed"], p_rep["both_fail"]) == (3, 7, 1, 21)
    assert p_rep["regressed_ids"] == [ids[0]]
    assert p_rep["fixed_ids"] == sorted(ids[4:11])
    assert p_rep["mcnemar_p_value"] == pytest.approx(18.0 / 256.0, abs=1e-6)

    p_bon = paired["harness_v2_bon"]
    assert (p_bon["both_pass"], p_bon["fixed"], p_bon["regressed"], p_bon["both_fail"]) == (4, 6, 0, 22)
    assert p_bon["mcnemar_p_value"] == pytest.approx(2.0 / 64.0, abs=1e-6)

    # Table 4: Marginal tokens & BoN Verifier vs Oracle selection efficiency
    bon_eff = report["table4_compute"]["bon_verifier_vs_oracle"]
    assert bon_eff["verifier_pass_rate"] == pytest.approx(10 / 32, abs=1e-4)
    assert bon_eff["oracle_pass_at_n"] == pytest.approx(12 / 32, abs=1e-4)
    assert bon_eff["verifier_precision_given_oracle"] == pytest.approx(10 / 12, abs=1e-4)

    arms_cost = {r["arm"]: r for r in report["table4_compute"]["arms"]}
    expected_extra_bon = 32 * (1600 + 1200) - 32 * (1000 + 300)
    assert arms_cost["harness_v2_bon"]["marginal_tokens_per_net_pass"] == pytest.approx(
        expected_extra_bon / 6.0,
        abs=0.2,
    )

    # Table 5: All 3 gates pass & ideal 20% reached
    gates = report["table5_gates"]
    assert gates["gate1_aci_format_reliability"]["passed"] is True
    assert gates["gate2_lossless_observability"]["passed"] is True
    assert gates["gate3_base_pass_at_k_ceiling"]["passed"] is True
    assert gates["gate3_base_pass_at_k_ceiling"]["meets_ideal_20pct"] is True
    assert gates["verdict"] == VERDICT_PASS
    assert VERDICT_PASS in md_text
    assert ids[0] in md_text


# ------------------------------------------------------------------------------
# 2. Gate Boundary Tests (`ALL_GATES_PASSED` vs `HOLD_POSTTRAINING_SHIP_HARNESS_MVP`)
# ------------------------------------------------------------------------------
def test_three_gates_boundary_failures_trigger_hold_verdict(tmp_path: Path) -> None:
    ids = [f"rich_{i}" for i in range(20)]

    # Helper to write a 20-task baseline + repair dir
    def build_dir(name: str, repair_rows: list[dict[str, Any]]) -> Path:
        d = tmp_path / name
        base_rows = [_make_traj(iid, arm="baseline", stage="pytest_fail") for iid in ids]
        _write_jsonl(d / "baseline_trajectories.jsonl", base_rows)
        _write_jsonl(d / "harness_v2_repair_trajectories.jsonl", repair_rows)
        return d

    # Boundary A: Gate #1 fails when parse+apply fail rate == 5.0% (1/20, requires strictly < 5%)
    rows_g1_fail = [
        _make_traj(ids[0], arm="harness_v2_repair", stage="apply_fail"),
        *[_make_traj(iid, arm="harness_v2_repair", stage="none") for iid in ids[1:6]],
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail") for iid in ids[6:]],
    ]
    rep_g1 = analyze_run_dir(build_dir("g1_fail", rows_g1_fail), subset_path=None)
    assert rep_g1["table5_gates"]["gate1_aci_format_reliability"]["passed"] is False
    assert rep_g1["table5_gates"]["gate2_lossless_observability"]["passed"] is True
    assert rep_g1["table5_gates"]["gate3_base_pass_at_k_ceiling"]["passed"] is True
    assert rep_g1["table5_gates"]["verdict"] == VERDICT_HOLD

    # Boundary B: Gate #2 fails when an applied patch has empty/missing `pytest_stdout_stderr`
    rows_g2_empty_out = [
        _make_traj(ids[0], arm="harness_v2_repair", stage="none", pytest_output="   "),
        *[_make_traj(iid, arm="harness_v2_repair", stage="none") for iid in ids[1:5]],
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail") for iid in ids[5:]],
    ]
    rep_g2_out = analyze_run_dir(build_dir("g2_out_fail", rows_g2_empty_out), subset_path=None)
    assert rep_g2_out["table5_gates"]["gate1_aci_format_reliability"]["passed"] is True
    assert rep_g2_out["table5_gates"]["gate2_lossless_observability"]["passed"] is False
    assert rep_g2_out["table5_gates"]["gate2_lossless_observability"]["missing_pytest_evidence_count"] == 1
    assert rep_g2_out["table5_gates"]["verdict"] == VERDICT_HOLD

    # Boundary C: Gate #2 fails when a trajectory row violates `eval_schema.validate_trajectory_record`
    bad_schema_row = dict(_make_traj(ids[0], arm="harness_v2_repair", stage="none"))
    bad_schema_row["error_stage"] = "pytest_fail"  # illegal invariant when pass_fail == 'pass'
    rows_g2_schema = [
        bad_schema_row,
        *[_make_traj(iid, arm="harness_v2_repair", stage="none") for iid in ids[1:5]],
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail") for iid in ids[5:]],
    ]
    rep_g2_schema = analyze_run_dir(build_dir("g2_schema_fail", rows_g2_schema), subset_path=None)
    assert rep_g2_schema["table5_gates"]["gate2_lossless_observability"]["passed"] is False
    assert rep_g2_schema["table5_gates"]["gate2_lossless_observability"]["schema_error_count"] == 1
    assert rep_g2_schema["table5_gates"]["verdict"] == VERDICT_HOLD

    # Boundary D: Gate #3 fails when pass@k = 2/20 (10.0% < 15.0%)
    rows_g3_fail = [
        *[_make_traj(iid, arm="harness_v2_repair", stage="none") for iid in ids[:2]],
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail") for iid in ids[2:]],
    ]
    rep_g3 = analyze_run_dir(build_dir("g3_fail", rows_g3_fail), subset_path=None)
    assert rep_g3["table5_gates"]["gate1_aci_format_reliability"]["passed"] is True
    assert rep_g3["table5_gates"]["gate2_lossless_observability"]["passed"] is True
    assert rep_g3["table5_gates"]["gate3_base_pass_at_k_ceiling"]["passed"] is False
    assert rep_g3["table5_gates"]["verdict"] == VERDICT_HOLD

    # Boundary E: Gate #3 passes at exactly 15.0% (3/20) while flagging `meets_ideal_20pct == False`
    rows_g3_edge_pass = [
        *[_make_traj(iid, arm="harness_v2_repair", stage="none") for iid in ids[:3]],
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail") for iid in ids[3:]],
    ]
    rep_g3_ok = analyze_run_dir(build_dir("g3_15pct_pass", rows_g3_edge_pass), subset_path=None)
    assert rep_g3_ok["table5_gates"]["gate3_base_pass_at_k_ceiling"]["passed"] is True
    assert rep_g3_ok["table5_gates"]["gate3_base_pass_at_k_ceiling"]["meets_ideal_20pct"] is False
    assert rep_g3_ok["table5_gates"]["verdict"] == VERDICT_PASS


# ------------------------------------------------------------------------------
# 3. 2-Arm Graceful Degradation (`baseline` + `harness_v2_repair`, No `bon`)
# ------------------------------------------------------------------------------
def test_two_arm_degradation_without_bon_arm(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_2arms_only"
    ids = ["fastapi_11194", "rich_2725", "requests_6644", "httpx_3672"]

    base_rows = [_make_traj(iid, arm="baseline", stage="pytest_fail") for iid in ids]
    repair_rows = [
        _make_traj(ids[0], arm="harness_v2_repair", stage="none", attempt_count=2),
        *[_make_traj(iid, arm="harness_v2_repair", stage="pytest_fail", attempt_count=2) for iid in ids[1:]],
    ]
    _write_jsonl(run_dir / "baseline_trajectories.jsonl", base_rows)
    _write_jsonl(run_dir / "harness_v2_repair_trajectories.jsonl", repair_rows)

    analysis = analyze_run_dir(run_dir, subset_path=ROOT_DIR / "configs" / "ab_subset.json")
    md = render_markdown_report(analysis)

    assert analysis["arms"] == ["baseline", "harness_v2_repair"]
    assert analysis["table4_compute"]["bon_verifier_vs_oracle"] is None
    assert analysis["table5_gates"]["gate3_base_pass_at_k_ceiling"]["bon_oracle_pass_at_n"] is None
    assert analysis["table5_gates"]["gate3_base_pass_at_k_ceiling"]["repair_pass_at_1"] == 0.25
    assert analysis["table5_gates"]["verdict"] == VERDICT_PASS
    assert "### 4b. Best-of-N" not in md


# ------------------------------------------------------------------------------
# 4. Preflight `calibrate_subset.py --subset --no-write-subset` Smoke Test
# ------------------------------------------------------------------------------
def test_calibrate_subset_preflight_mode_preserves_locked_subset(tmp_path: Path) -> None:
    subset_file = ROOT_DIR / "configs" / "ab_subset.json"
    tasks_file = ROOT_DIR / "data" / "public" / "tasks.jsonl"
    repos_root = ROOT_DIR / "data" / "repos"
    if not (subset_file.is_file() and tasks_file.is_file() and repos_root.is_dir()):
        pytest.skip("Local repos/tasks not present")

    before_bytes = subset_file.read_bytes()
    preflight_report = tmp_path / "preflight_report.json"

    # Run 2 clean tasks from `ab_subset.json` -> passes `--min-clean 2`
    rc_ok = calibrate_subset_main([
        "--subset", str(subset_file),
        "--tasks", str(tasks_file),
        "--repos-root", str(repos_root),
        "--limit", "2",
        "--workers", "2",
        "--min-clean", "2",
        "--report-out", str(preflight_report),
        "--no-write-subset",
        "--fail-below-min-clean",
    ])
    assert rc_ok == 0
    assert subset_file.read_bytes() == before_bytes
    rep = json.loads(preflight_report.read_text(encoding="utf-8"))
    assert rep["totals"]["both_clean"] == 2

    # Require `--min-clean 3` on `--limit 1` -> exits 1 for preflight abort
    rc_fail = calibrate_subset_main([
        "--subset", str(subset_file),
        "--tasks", str(tasks_file),
        "--repos-root", str(repos_root),
        "--limit", "1",
        "--workers", "1",
        "--min-clean", "3",
        "--report-out", str(tmp_path / "preflight_fail.json"),
        "--no-write-subset",
        "--fail-below-min-clean",
    ])
    assert rc_fail == 1
    assert subset_file.read_bytes() == before_bytes
