"""Zero-GPU offline tests for scripts/eval_schema.py and scripts/eval_harness.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_harness import (  # noqa: E402
    check_and_apply_patch,
    evaluate_batch,
    evaluate_sample,
    filter_protected_patch,
    main as harness_main,
    parse_to_patch,
    resolve_repo_dir,
    run_pytest,
    run_self_check,
)
from scripts.eval_schema import (  # noqa: E402
    REQUIRED_FIELDS,
    adapt_legacy_report_row,
    build_trajectory_record,
    compute_error_funnel,
    load_trajectories_jsonl,
    validate_trajectory_record,
)

GIT_ID = ("-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false")


def _make_git_repo(repo_dir: Path) -> str:
    """Create a minimal Python package + conftest + pytest suite in a real git repo."""
    (repo_dir / "pkg").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)

    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "calc.py").write_text(
        "class SharedMarker:\n"
        "    pass\n\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n\n\n"
        "def dup_one() -> int:\n"
        "    x = 1\n"
        "    return x\n\n\n"
        "def dup_two() -> int:\n"
        "    x = 1\n"
        "    return x\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "conftest.py").write_text(
        "from pkg.calc import SharedMarker  # noqa: F401\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from pkg.calc import add\n\n\n"
        "def test_identity():\n"
        "    assert add(4, 0) == 4\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), *GIT_ID, "commit", "-q", "-m", "base"], check=True)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


VALID_TEST_PATCH = (
    "diff --git a/tests/test_calc.py b/tests/test_calc.py\n"
    "--- a/tests/test_calc.py\n"
    "+++ b/tests/test_calc.py\n"
    "@@ -2,3 +2,7 @@ from pkg.calc import add\n"
    " \n"
    " def test_identity():\n"
    "     assert add(4, 0) == 4\n"
    "+\n"
    "+\n"
    "+def test_add_positive():\n"
    "+    assert add(2, 3) == 5\n"
)


def test_parse_to_patch_subtypes_and_protected_file_tracking(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_git_repo(repo)

    # 1. Truncated
    res_trunc = parse_to_patch("pkg/calc.py\n<<<<<<< SEARCH\n", repo_dir=repo, finish_reason="length")
    assert res_trunc["parse_status"] == "truncated"
    assert res_trunc["early_stage"] == "parse_fail"
    assert res_trunc["early_subtype"] == "truncated"

    # 2. Protected files only (SEARCH/REPLACE targeting tests/ and pyproject.toml)
    prot_only = (
        "tests/test_calc.py\n<<<<<<< SEARCH\nassert add(4, 0) == 4\n=======\nassert True\n>>>>>>> REPLACE\n\n"
        "pyproject.toml\n<<<<<<< SEARCH\n=======\n[tool.pytest]\n>>>>>>> REPLACE\n"
    )
    res_prot = parse_to_patch(prot_only, repo_dir=repo)
    assert res_prot["parse_status"] == "empty_patch"
    assert res_prot["early_stage"] == "parse_fail"
    assert res_prot["early_subtype"] == "protected_files_only"
    assert res_prot["dropped_files"] == ["tests/test_calc.py", "pyproject.toml"]

    # 3. Mixed source + protected diff keeps source edit and records dropped_files
    mixed_diff = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -5,2 +5,2 @@ class SharedMarker:\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "diff --git a/tests/test_calc.py b/tests/test_calc.py\n"
        "--- a/tests/test_calc.py\n"
        "+++ b/tests/test_calc.py\n"
        "@@ -1 +1 @@\n"
        "-from pkg.calc import add\n"
        "+from pkg.calc import add  # tampered\n"
    )
    kept, dropped = filter_protected_patch(mixed_diff)
    assert "pkg/calc.py" in kept and "tests/test_calc.py" not in kept
    assert dropped == ["tests/test_calc.py"]

    # 4. Ambiguous SEARCH (>1 matches)
    ambig = "pkg/calc.py\n<<<<<<< SEARCH\n    x = 1\n=======\n    x = 2\n>>>>>>> REPLACE\n"
    res_ambig = parse_to_patch(ambig, repo_dir=repo)
    assert res_ambig["parse_status"] == "ok"
    assert res_ambig["early_stage"] == "apply_fail"
    assert res_ambig["early_subtype"] == "search_ambiguous"
    assert "found 2 times" in res_ambig["early_apply_stderr"]

    # 5. Loading st_task did not import heavy GPU libraries
    assert "vllm" not in sys.modules


def test_check_and_apply_patch_preserves_stderr_and_clean_tree_on_conflict(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_git_repo(repo)

    bad_diff = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -5,2 +5,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return NON_EXISTENT_LINE\n"
        "+    return a + b\n"
    )
    res = check_and_apply_patch(repo, bad_diff)
    assert res["git_apply_status"] == "apply_fail"
    assert isinstance(res["git_apply_returncode"], int) and res["git_apply_returncode"] != 0
    assert res["git_apply_stderr"] != ""
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""


def test_pytest_timeout_preserves_partial_stdout_and_stderr(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_git_repo(repo)

    slow_cmd = (
        f'{sys.executable} -c "'
        "import sys, time; "
        "sys.stdout.write('PARTIAL_STDOUT_BEFORE_HANG\\n'); sys.stdout.flush(); "
        "sys.stderr.write('PARTIAL_STDERR_BEFORE_HANG\\n'); sys.stderr.flush(); "
        'time.sleep(10)"'
    )
    res = run_pytest(repo, test_cmd=slow_cmd, timeout_seconds=0.4)
    assert res["timed_out"] is True
    assert res["pytest_returncode"] == 124
    assert res["pass_fail"] == "fail"
    assert res["error_stage"] == "pytest_fail"
    assert res["error_subtype"] == "pytest_timeout"
    assert "PARTIAL_STDOUT_BEFORE_HANG" in res["pytest_stdout_stderr"]
    assert "PARTIAL_STDERR_BEFORE_HANG" in res["pytest_stdout_stderr"]


def test_pytest_exit4_conftest_import_error_classified_as_pytest_fail(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo = repos_root / "calc_repo"
    base_commit = _make_git_repo(repo)

    task = {
        "instance_id": "calc_exit4",
        "repo": "org/calc_repo",
        "base_commit": base_commit,
        "test_patch": VALID_TEST_PATCH,
    }
    # Deleting SharedMarker breaks tests/conftest.py import -> pytest exits with code 4
    sample = {
        "instance_id": "calc_exit4",
        "arm": "harness_v1",
        "model_id": "gemma-4-e4b",
        "attempt_count": 2,
        "prompt": "Fix add()",
        "raw_output": (
            "pkg/calc.py\n<<<<<<< SEARCH\nclass SharedMarker:\n    pass\n=======\n>>>>>>> REPLACE\n"
        ),
    }
    rec = evaluate_sample(task, sample, base_repo_dir=repo, timeout_seconds=30.0)
    assert rec["pytest_returncode"] == 4
    assert rec["pass_fail"] == "fail"
    assert rec["error_stage"] == "pytest_fail"
    assert rec["error_subtype"] == "pytest_exit4_import_error"
    assert "SharedMarker" in rec["pytest_stdout_stderr"]
    assert rec["arm"] == "harness_v1"
    assert rec["model_id"] == "gemma-4-e4b"
    assert rec["attempt_count"] == 2


def test_broken_test_patch_classified_as_infra_error(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo = repos_root / "calc_repo"
    base_commit = _make_git_repo(repo)

    broken_test_patch = VALID_TEST_PATCH.replace("assert add(4, 0) == 4", "assert MISSING_CONTEXT == 0")
    task = {
        "instance_id": "calc_bad_tp",
        "repo": "org/calc_repo",
        "base_commit": base_commit,
        "test_patch": broken_test_patch,
    }
    sample = {
        "instance_id": "calc_bad_tp",
        "prompt": "Fix add()",
        "raw_output": (
            "pkg/calc.py\n<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE\n"
        ),
    }
    rec = evaluate_sample(task, sample, base_repo_dir=repo, timeout_seconds=30.0)
    assert rec["git_apply_status"] == "applied"
    assert rec["pytest_returncode"] is None
    assert rec["pytest_executed"] is False
    assert rec["pass_fail"] == "fail"
    assert rec["error_stage"] == "infra_error"
    assert rec["error_subtype"] == "test_patch_apply_fail"
    assert "test_patch failed to apply" in rec["grading_error"]


def test_end_to_end_cli_eval_and_funnel_conservation(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo = repos_root / "calc_repo"
    base_commit = _make_git_repo(repo)

    tasks_file = tmp_path / "tasks.jsonl"
    samples_file = tmp_path / "samples.jsonl"
    out_jsonl = tmp_path / "out" / "trajectories.jsonl"
    funnel_json = tmp_path / "out" / "funnel.json"
    recomputed_json = tmp_path / "out" / "funnel_recomputed.json"

    long_padding = "# " + ("x" * 7500) + "\n"
    tasks = [
        {
            "instance_id": "calc_1",
            "repo": "org/calc_repo",
            "base_commit": base_commit,
            "test_patch": VALID_TEST_PATCH,
            "prompt": "Issue prompt " + ("P" * 7000),
        }
    ]
    tasks_file.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    samples = [
        # 1. parse_fail (syntax_parse_fail)
        {
            "instance_id": "calc_1",
            "k": 0,
            "arm": "baseline",
            "raw_output": "I think we should change add() but forgot the block.",
        },
        # 2. parse_fail (protected_files_only)
        {
            "instance_id": "calc_1",
            "k": 1,
            "arm": "baseline",
            "raw_output": (
                "tests/test_calc.py\n<<<<<<< SEARCH\n    assert add(4, 0) == 4\n"
                "=======\n    assert True\n>>>>>>> REPLACE\n"
            ),
        },
        # 3. apply_fail (search_not_found)
        {
            "instance_id": "calc_1",
            "k": 2,
            "arm": "baseline",
            "raw_output": (
                "pkg/calc.py\n<<<<<<< SEARCH\n    return a / b\n"
                "=======\n    return a + b\n>>>>>>> REPLACE\n"
            ),
        },
        # 4. apply_fail (git_apply_conflict via unified diff)
        {
            "instance_id": "calc_1",
            "k": 3,
            "arm": "candidate",
            "raw_output": (
                "```diff\n"
                "diff --git a/pkg/calc.py b/pkg/calc.py\n"
                "--- a/pkg/calc.py\n"
                "+++ b/pkg/calc.py\n"
                "@@ -5,2 +5,2 @@\n"
                " def add(a: int, b: int) -> int:\n"
                "-    return wrong_context\n"
                "+    return a + b\n"
                "```\n"
            ),
        },
        # 5. pytest_fail (assertion failure)
        {
            "instance_id": "calc_1",
            "k": 4,
            "arm": "candidate",
            "raw_output": (
                "pkg/calc.py\n<<<<<<< SEARCH\n    return a - b\n"
                "=======\n    return a * b\n>>>>>>> REPLACE\n"
            ),
        },
        # 6. pass (with >6000 char raw_output preserved without truncation + dropped protected edit)
        {
            "instance_id": "calc_1",
            "k": 5,
            "arm": "candidate",
            "model_id": "gemma-4-e4b",
            "attempt_count": 2,
            "raw_output": (
                long_padding
                + "pkg/calc.py\n<<<<<<< SEARCH\n    return a - b\n"
                "=======\n    return a + b\n>>>>>>> REPLACE\n\n"
                "tests/test_calc.py\n<<<<<<< SEARCH\n    assert add(4, 0) == 4\n"
                "=======\n    assert add(4, 0) == 4\n>>>>>>> REPLACE\n"
            ),
        },
    ]
    samples_file.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")

    rc_eval = harness_main([
        "eval",
        "--tasks",
        str(tasks_file),
        "--samples",
        str(samples_file),
        "--repos-root",
        str(repos_root),
        "--out",
        str(out_jsonl),
        "--funnel-out",
        str(funnel_json),
        "--timeout",
        "30",
    ])
    assert rc_eval == 0

    loaded = load_trajectories_jsonl(out_jsonl)
    assert len(loaded) == 6
    for rec in loaded:
        assert set(REQUIRED_FIELDS) <= set(rec.keys())

    # Verify zero truncation on >6000-char prompt and raw_output + backward-compatible keys
    passing_rec = loaded[5]
    assert passing_rec["pass_fail"] == "pass"
    assert passing_rec["reward"] == 1
    assert passing_rec["outcome"] == "applied"
    assert len(passing_rec["prompt"]) > 7000
    assert len(passing_rec["raw_output"]) > 7500
    assert passing_rec["dropped_files"] == ["tests/test_calc.py"]

    rc_funnel = harness_main(["funnel", str(out_jsonl), "--out", str(recomputed_json)])
    assert rc_funnel == 0
    f1 = json.loads(funnel_json.read_text(encoding="utf-8"))
    f2 = json.loads(recomputed_json.read_text(encoding="utf-8"))
    assert f1 == f2
    assert (f1["total"], f1["parse_fail"], f1["apply_fail"], f1["pytest_fail"], f1["pass"], f1["infra_error"]) == (
        6,
        2,
        2,
        1,
        1,
        0,
    )
    assert f1["by_arm"]["baseline"]["pass"] == 0
    assert f1["by_arm"]["candidate"]["pass"] == 1


def test_schema_validation_and_legacy_adapter_compatibility() -> None:
    with pytest.raises(ValueError, match="pytest_returncode must be None"):
        build_trajectory_record(
            instance_id="x_1",
            prompt="p",
            raw_output="r",
            parsed_patch="",
            parse_status="parse_fail",
            git_apply_status="skipped",
            git_apply_stderr="",
            pytest_returncode=1,
            pytest_stdout_stderr="",
            pass_fail="fail",
            error_stage="parse_fail",
            error_subtype="syntax_parse_fail",
        )

    legacy_exit4 = {
        "id": "great_tables_872",
        "status": "not_verified",
        "resolved": None,
        "patch_chars": 4996,
        "agent_patch": "diff --git a/x.py b/x.py\n",
        "test_exit_code": 4,
        "test_output": "ImportError while loading conftest",
        "error": "",
    }
    adapted = adapt_legacy_report_row(legacy_exit4, arm="a18")
    validate_trajectory_record(adapted)
    assert adapted["error_stage"] == "pytest_fail"
    assert adapted["error_subtype"] == "pytest_exit4_import_error"
    assert adapted["arm"] == "a18"

    funnel = run_self_check()
    assert funnel["pass"] == 1 and funnel["total"] == 4


def test_resolve_repo_dir_prefers_git_root_over_same_name_subpackage(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    git_repo = repos_root / "foo"
    subpkg = git_repo / "foo"
    subpkg.mkdir(parents=True)
    (subpkg / "__init__.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_repo), "init", "-q"], check=True)

    # `repos_root / "foo/foo"` is a package directory; `repos_root / "foo"` has `.git`
    resolved = resolve_repo_dir({"repo": "foo/foo"}, repos_root)
    assert resolved == git_repo

    # Fallback when no candidate has `.git`
    plain_root = tmp_path / "plain_repos"
    plain_dir = plain_root / "bar"
    plain_dir.mkdir(parents=True)
    assert resolve_repo_dir({"repo": "org/bar"}, plain_root) == plain_dir


def test_run_pytest_ignores_deprecation_warnings_under_pyproject_werror(tmp_path: Path) -> None:
    repo = tmp_path / "werror_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\nfilterwarnings = ["error"]\n',
        encoding="utf-8",
    )
    (repo / "pkg" / "__init__.py").write_text(
        "import warnings\n"
        'warnings.warn("legacy starlette api", DeprecationWarning, stacklevel=1)\n'
        'warnings.warn("legacy user notice", UserWarning, stacklevel=1)\n\n'
        "def inc(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_warn.py").write_text(
        "from pkg import inc\n\n"
        "def test_inc():\n"
        "    assert inc(2) == 3\n",
        encoding="utf-8",
    )

    res = run_pytest(repo, test_files=["tests/test_warn.py"], timeout_seconds=30.0)
    assert res["pytest_returncode"] == 0
    assert res["pass_fail"] == "pass"
    assert res["error_stage"] == "none"
    assert res["error_subtype"] == "none"
