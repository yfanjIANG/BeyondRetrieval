"""Zero-GPU offline unit tests for Execution-Guided Harness-v2 and A/B evaluation driver.

Uses real temporary git repositories (`tmp_path`) + local threaded `http.server` Mock OpenAI
servers to verify all 6 required guarantees without network access or model weights.
"""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
import http.server
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import pytest

from scripts.agent_v2 import (
    OpenAIChatClient,
    assert_no_leakage,
    build_initial_prompt,
    discover_existing_tests,
    format_repair_feedback,
    resolve_api_key,
    resolve_chat_completions_url,
    run_agent,
    run_l1_l2_precheck,
)
from scripts.eval_harness import _load_st_namespace, resolve_repo_dir
from scripts.eval_schema import load_trajectories_jsonl, validate_trajectory_record
from scripts.run_ab_eval import (
    load_subset_spec,
    load_tasks_jsonl,
    main as run_ab_eval_main,
    prepare_task_public,
)

ROOT_DIR = Path(__file__).resolve().parents[1]

_GIT_ENV_ARGS = (
    "-c",
    "user.name=test_agent_v2",
    "-c",
    "user.email=test@localhost",
    "-c",
    "commit.gpgsign=false",
)


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *_GIT_ENV_ARGS, *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _create_sample_git_repo(repos_root: Path, repo_name: str = "demo/calc") -> tuple[Path, str]:
    """Create a real local git repository at `base_commit` with source + pre-existing tests."""
    repo_dir = repos_root / repo_name
    (repo_dir / "pkg").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)

    (repo_dir / "pkg" / "__init__.py").write_text(
        "from .calc import add, safe_divide\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "untested_mod.py").write_text(
        "def tag(name: str) -> str:\n"
        "    return f'[{name}]'\n",
        encoding="utf-8",
    )
    # Pre-existing base_commit regression test (checks `add` and normal division)
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from pkg.calc import add, safe_divide\n"
        "\n"
        "\n"
        "def test_existing_add_and_normal_div():\n"
        "    assert add(2, 3) == 5\n"
        "    assert safe_divide(10.0, 2.0) == 5.0\n",
        encoding="utf-8",
    )

    _git(repo_dir, "init", "-q")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-q", "-m", "base commit")
    base_commit = _git(repo_dir, "rev-parse", "HEAD")
    return repo_dir, base_commit


def _build_calc_raw_task(
    instance_id: str,
    base_commit: str,
    *,
    repo_name: str = "demo/calc",
    require_negative_zero_guard: bool = False,
) -> dict[str, Any]:
    """Construct a synthetic SWE-bench-style task dict with `patch` and hidden `test_patch`."""
    gold_patch = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -5,3 +5,5 @@ def add(a: int, b: int) -> int:\n"
        " def safe_divide(a: float, b: float) -> float:\n"
        "     # BUG: crashes on b == 0 instead of returning 0.0\n"
        "+    if b == 0:\n"
        "+        return 0.0\n"
        "     return a / b\n"
    )
    extra_hidden_assert = (
        "    assert safe_divide(5.0, float('nan')) == 0.0\n"
        if require_negative_zero_guard
        else ""
    )
    hidden_test_patch = (
        "diff --git a/tests/test_calc_hidden_zero.py b/tests/test_calc_hidden_zero.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_calc_hidden_zero.py\n"
        f"@@ -0,0 +1,{5 + (1 if extra_hidden_assert else 0)} @@\n"
        "+from pkg.calc import add, safe_divide\n"
        "+\n"
        "+def test_safe_divide_zero_and_regression():\n"
        "+    assert add(4, 6) == 10\n"
        "+    assert safe_divide(9.0, 0.0) == 0.0\n"
        + (f"+{extra_hidden_assert}" if extra_hidden_assert else "")
    )
    return {
        "instance_id": instance_id,
        "repo": repo_name,
        "base_commit": base_commit,
        "problem_statement": "Make `safe_divide(a, b)` return `0.0` when `b == 0`.",
        "patch": gold_patch,
        "test_patch": hidden_test_patch,
    }


class MockOpenAIServer:
    """Thread-backed local `http.server` mocking `/v1/chat/completions`."""

    def __init__(
        self,
        responder: Callable[
            [dict[str, Any], int],
            tuple[int, dict[str, Any]] | tuple[int, dict[str, Any], dict[str, str]],
        ],
    ) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self.request_headers: list[dict[str, str]] = []
        self.request_paths: list[str] = []
        self.request_timestamps: list[float] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                arrived = time.monotonic()
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k: v for k, v in self.headers.items()}
                with parent._lock:
                    call_idx = len(parent.requests)
                    parent.requests.append(payload)
                    parent.request_headers.append(hdrs)
                    parent.request_paths.append(self.path)
                    parent.request_timestamps.append(arrived)
                out = parent.responder(payload, call_idx)
                if len(out) == 3:
                    status_code, resp_body, extra_headers = out
                else:
                    status_code, resp_body = out
                    extra_headers = {}
                encoded = json.dumps(resp_body).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> MockOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def _chat_resp(
    choices: list[dict[str, Any]],
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> dict[str, Any]:
    formatted = []
    for idx, ch in enumerate(choices):
        formatted.append({
            "index": idx,
            "finish_reason": ch.get("finish_reason", "stop"),
            "message": {
                "role": "assistant",
                "content": ch.get("content", ""),
                "reasoning_content": ch.get("reasoning_content"),
            },
        })
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": formatted,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ------------------------------------------------------------------------------
# 1. Leakage Guard + Base-Commit Existing Test Discovery
# ------------------------------------------------------------------------------
def test_leakage_guard_and_base_commit_only_l2_discovery(tmp_path: Path) -> None:
    repo_dir, base_commit = _create_sample_git_repo(tmp_path / "repos")
    raw_task = _build_calc_raw_task("calc_1", base_commit)

    # Create a post-base_commit test file on HEAD to prove L2 checks out `base_commit` only
    (repo_dir / "tests" / "test_calc_future_leak.py").write_text(
        "def test_future_commit_should_not_be_seen():\n    assert False\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-q", "-m", "later commit after base_commit")

    task_public = prepare_task_public(raw_task, repo_dir)
    assert "patch" not in task_public
    assert "test_patch" not in task_public

    # Injecting `patch` or `test_patch` must immediately raise ValueError across all entrypoints
    for forbidden_key in ("patch", "test_patch"):
        tainted = {**task_public, forbidden_key: "diff --git a/x.py b/x.py\n"}
        with pytest.raises(ValueError, match="Leakage guard"):
            assert_no_leakage(tainted)
        with pytest.raises(ValueError, match="Leakage guard"):
            build_initial_prompt(tainted)
        with pytest.raises(ValueError, match="Leakage guard"):
            run_l1_l2_precheck(tainted, "", base_repo_dir=repo_dir)
        with pytest.raises(ValueError, match="Leakage guard"):
            run_agent(
                tainted,
                arm="baseline",
                client=OpenAIChatClient("http://127.0.0.1:9", backoff_base=0.0),
                model="mock-model",
                base_repo_dir=repo_dir,
            )

    # Valid edit on `pkg/calc.py` must ONLY run `tests/test_calc.py` from `base_commit`
    valid_reply = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )
    pre = run_l1_l2_precheck(task_public, valid_reply, base_repo_dir=repo_dir)
    assert pre["l1_passed"] is True
    assert pre["l2_matched_tests"] == ["tests/test_calc.py"]
    assert "tests/test_calc_future_leak.py" not in pre["l2_matched_tests"]
    assert "tests/test_calc_hidden_zero.py" not in pre["l2_matched_tests"]
    assert pre["l2_status"] == "passed"

    # Edit on a module with no matching test stem marks `no_matching_tests` (not failure)
    untested_task_public = {
        "instance_id": "untested_1",
        "repo": "demo/calc",
        "base_commit": base_commit,
        "problem_statement": "Change tag formatting",
        "context": None,
        "prompt": "Fix tag",
    }
    untested_reply = (
        "pkg/untested_mod.py\n"
        "<<<<<<< SEARCH\n"
        "def tag(name: str) -> str:\n"
        "    return f'[{name}]'\n"
        "=======\n"
        "def tag(name: str) -> str:\n"
        "    return f'<{name}>'\n"
        ">>>>>>> REPLACE\n"
    )
    pre_untested = run_l1_l2_precheck(untested_task_public, untested_reply, base_repo_dir=repo_dir)
    assert pre_untested["l1_passed"] is True
    assert pre_untested["l2_matched_tests"] == []
    assert pre_untested["l2_status"] == "no_matching_tests"
    assert discover_existing_tests(["tests/test_calc.py"], ["pkg/untested_mod.py"]) == []


# ------------------------------------------------------------------------------
# 2. L1 3-Turn Self-Repair + Gemma 4 `reasoning_content` Stripping + HTTP Retry
# ------------------------------------------------------------------------------
def test_l1_self_repair_strips_reasoning_in_history_and_preserves_telemetry(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo_dir, base_commit = _create_sample_git_repo(repos_root)
    raw_task = _build_calc_raw_task("calc_repair_l1", base_commit)

    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(raw_task) + "\n", encoding="utf-8")
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(json.dumps({"instance_ids": ["calc_repair_l1"]}), encoding="utf-8")
    out_dir = tmp_path / "out_repair"

    turn1_search_miss = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    return a / b  # wrong non-matching comment\n"
        "=======\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    return 0.0 if b == 0 else a / b\n"
        ">>>>>>> REPLACE\n"
    )
    turn2_broken_import = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "import nonexistent_ghost_pkg_xyz\n"
        "\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    return 0.0 if b == 0 else a / b\n"
        ">>>>>>> REPLACE\n"
    )
    turn3_good_fix = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        # Inject one transient HTTP 503 on very first request to verify client backoff retry
        if call_idx == 0:
            return 503, {"error": "temporary capacity spike"}
        turn_num = len(payload["messages"]) // 2 + 1
        if turn_num == 1:
            return 200, _chat_resp([{
                "content": turn1_search_miss,
                "reasoning_content": "THINK_TURN_1: trying initial SEARCH block.",
            }])
        if turn_num == 2:
            return 200, _chat_resp([{
                "content": turn2_broken_import,
                "reasoning_content": "THINK_TURN_2: fixing line match, adding helper import.",
            }])
        return 200, _chat_resp([{
            "content": turn3_good_fix,
            "reasoning_content": "THINK_TURN_3: removing invalid import and guarding b == 0.",
        }])

    with MockOpenAIServer(responder) as srv:
        rc = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "harness_v2_repair",
            "--base-url", srv.base_url,
            "--model", "google/gemma-4-31B-it",
            "--out-dir", str(out_dir),
            "--max-attempts", "3",
        ])
        assert rc == 0
        # 1 transient 503 + 3 logical repair turns = 4 HTTP calls
        assert len(srv.requests) == 4

        turn2_req = srv.requests[2]
        turn3_req = srv.requests[3]

        # Verify Gemma 4 multi-turn rule: historical assistant messages NEVER include reasoning_content
        for req in (turn2_req, turn3_req):
            assistant_msgs = [m for m in req["messages"] if m["role"] == "assistant"]
            assert len(assistant_msgs) >= 1
            for am in assistant_msgs:
                assert set(am.keys()) == {"role", "content"}
                assert "reasoning_content" not in am
                assert "THINK_TURN_" not in am["content"]

        # Turn 2 user feedback must report `search_not_found` + numbered target file context
        turn2_feedback = turn2_req["messages"][-1]["content"]
        assert "error_subtype=search_not_found" in turn2_feedback
        assert "pkg/calc.py" in turn2_feedback
        assert "   5 | def safe_divide" in turn2_feedback

        # Turn 3 user feedback must report L1 import precheck failure
        turn3_feedback = turn3_req["messages"][-1]["content"]
        assert "error_subtype=pytest_exit4_import_error" in turn3_feedback
        assert "nonexistent_ghost_pkg_xyz" in turn3_feedback

    trajs = load_trajectories_jsonl(out_dir / "harness_v2_repair_trajectories.jsonl")
    assert len(trajs) == 1
    assert trajs[0]["pass_fail"] == "pass"
    assert trajs[0]["attempt_count"] == 3

    telem_rows = [
        json.loads(line)
        for line in (out_dir / "harness_v2_repair_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(telem_rows) == 1
    trace = telem_rows[0]["repair_trace"]
    assert [t["reasoning_content"] for t in trace] == [
        "THINK_TURN_1: trying initial SEARCH block.",
        "THINK_TURN_2: fixing line match, adding helper import.",
        "THINK_TURN_3: removing invalid import and guarding b == 0.",
    ]


# ------------------------------------------------------------------------------
# 3. L2 Existing-Test Regression Failure Triggers Self-Repair
# ------------------------------------------------------------------------------
def test_l2_regression_failure_triggers_second_turn_repair(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo_dir, base_commit = _create_sample_git_repo(repos_root)
    raw_task = _build_calc_raw_task("calc_repair_l2", base_commit)
    task_public = prepare_task_public(raw_task, repo_dir)

    # Turn 1: syntactically valid & applies cleanly, fixes b==0, BUT breaks `add(2, 3) == 5`!
    turn1_breaks_existing_test = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "=======\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        ">>>>>>> REPLACE\n\n"
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    return 0.0 if b == 0 else a / b\n"
        ">>>>>>> REPLACE\n"
    )
    turn2_clean_fix = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            return 200, _chat_resp([{"content": turn1_breaks_existing_test}])
        return 200, _chat_resp([{"content": turn2_clean_fix}])

    with MockOpenAIServer(responder) as srv:
        client = OpenAIChatClient(srv.base_url, backoff_base=0.01)
        result = run_agent(
            task_public,
            arm="harness_v2_repair",
            client=client,
            model="mock-gemma4",
            base_repo_dir=repo_dir,
            max_attempts=3,
        )
        assert result["attempt_count"] == 2
        assert result["repair_trace"][0]["precheck"]["l1_passed"] is True
        assert result["repair_trace"][0]["precheck"]["l2_status"] == "failed"
        assert "test_existing_add_and_normal_div" in srv.requests[1]["messages"][-1]["content"]
        assert result["repair_trace"][1]["precheck"]["l2_status"] == "passed"


# ------------------------------------------------------------------------------
# 4. Best-of-4 Verifier Ranking & Post-hoc `oracle_pass_at_n` (Gate #3)
# ------------------------------------------------------------------------------
def test_best_of_4_verifier_ranking_and_oracle_pass_at_n_divergence(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    _, base_commit = _create_sample_git_repo(repos_root)

    # Task A: 4 candidates -> (0: parse_fail, 1: apply_fail, 2: L2 fail, 3: full pass) -> Verifier picks #3
    task_a = _build_calc_raw_task("calc_bon_win", base_commit)
    # Task B: Hidden test ALSO checks `math.isnan(b)`!
    # Candidate 0 is shorter (`if b == 0: return 0.0`) -> passes L1 + L2 (`changed_lines=2`), wins Verifier,
    #   but FAILS hidden NaN assertion!
    # Candidate 1 is longer (`import math ... if b == 0 or math.isnan(b): ...`, `changed_lines=6`) -> loses
    #   tie-breaker on `-changed_lines`, yet PASSES hidden test!
    task_b = _build_calc_raw_task(
        "calc_bon_gap",
        base_commit,
        require_negative_zero_guard=True,
    )

    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        json.dumps(task_a) + "\n" + json.dumps(task_b) + "\n",
        encoding="utf-8",
    )
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(
        json.dumps({"instance_ids": ["calc_bon_win", "calc_bon_gap"]}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_bon"

    cand_parse_fail = "pkg/calc.py\n<<<<<<< SEARCH\nunterminated block\n"
    cand_apply_fail = (
        "pkg/calc.py\n<<<<<<< SEARCH\ndef missing_symbol():\n    pass\n=======\n>>>>>>> REPLACE\n"
    )
    cand_l2_fail = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "=======\n"
        "def add(a: int, b: int) -> int:\n"
        "    return 999\n"
        ">>>>>>> REPLACE\n"
    )
    cand_zero_only = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a / b\n"
        "=======\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )
    cand_zero_and_nan = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    # BUG: crashes on b == 0 instead of returning 0.0\n"
        "    return a / b\n"
        "=======\n"
        "import math\n"
        "\n"
        "def safe_divide(a: float, b: float) -> float:\n"
        "    if b == 0 or math.isnan(b):\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        assert payload["n"] == 4
        if call_idx == 0:
            # Task A (`calc_bon_win`)
            return 200, _chat_resp([
                {"content": cand_parse_fail},
                {"content": cand_apply_fail},
                {"content": cand_l2_fail},
                {"content": cand_zero_only},
            ])
        # Task B (`calc_bon_gap`)
        return 200, _chat_resp([
            {"content": cand_zero_only},
            {"content": cand_zero_and_nan},
            {"content": cand_parse_fail},
            {"content": cand_apply_fail},
        ])

    with MockOpenAIServer(responder) as srv:
        rc = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "harness_v2_bon",
            "--base-url", srv.base_url,
            "--model", "google/gemma-4-31B-it",
            "--out-dir", str(out_dir),
            "--n-samples", "4",
        ])
        assert rc == 0

    trajs = {
        r["instance_id"]: r
        for r in load_trajectories_jsonl(out_dir / "harness_v2_bon_trajectories.jsonl")
    }
    telem = {
        r["instance_id"]: r
        for r in (
            json.loads(ln)
            for ln in (out_dir / "harness_v2_bon_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    funnel = json.loads((out_dir / "harness_v2_bon_funnel.json").read_text(encoding="utf-8"))

    # Task A: Verifier deterministically picks index 3 (the 4th candidate)
    assert telem["calc_bon_win"]["selected_candidate_index"] == 3
    assert trajs["calc_bon_win"]["pass_fail"] == "pass"
    assert telem["calc_bon_win"]["oracle_pass_at_n"] is True
    assert telem["calc_bon_win"]["candidates_passed_count"] == 1

    # Task B: Verifier picks index 0 (`cand_zero_only`, fewer changed lines), which fails hidden NaN check,
    # while post-hoc Gate #3 detects that index 1 (`cand_zero_and_nan`) passes hidden tests!
    assert telem["calc_bon_gap"]["selected_candidate_index"] == 0
    assert trajs["calc_bon_gap"]["pass_fail"] == "fail"
    assert telem["calc_bon_gap"]["oracle_pass_at_n"] is True
    assert telem["calc_bon_gap"]["candidates_passed_count"] == 1

    # Funnel Gate #3 summary captures verifier_pass_rate (0.5) vs oracle_pass_at_n (1.0)
    assert funnel["bon_gate3"]["verifier_pass_rate"] == 0.5
    assert funnel["bon_gate3"]["oracle_pass_at_n"] == 1.0


def test_sample_n_tops_up_when_server_returns_single_choice() -> None:
    def single_choice_responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        return 200, _chat_resp(
            [{"content": f"reply_{call_idx}"}],
            prompt_tokens=10,
            completion_tokens=5,
        )

    with MockOpenAIServer(single_choice_responder) as srv:
        client = OpenAIChatClient(srv.base_url, backoff_base=0.0)
        res = client.sample_n(
            model="mock-gemma4",
            messages=[{"role": "user", "content": "hi"}],
            n=4,
            temperature=0.6,
            max_tokens=64,
            seed=100,
        )
        assert len(srv.requests) == 4
        assert srv.requests[0]["n"] == 4
        assert [r["seed"] for r in srv.requests] == [100, 101, 102, 103]
        assert [c["content"] for c in res["choices"]] == ["reply_0", "reply_1", "reply_2", "reply_3"]
        assert res["prompt_tokens"] == 40
        assert res["completion_tokens"] == 20


# ------------------------------------------------------------------------------
# 5. End-to-End `run_ab_eval.py` + `--limit 1` + `--resume` Idempotency
# ------------------------------------------------------------------------------
def test_run_ab_eval_limit_and_resume_idempotency(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    _, base_commit = _create_sample_git_repo(repos_root)

    tasks = [
        _build_calc_raw_task("calc_t1", base_commit),
        _build_calc_raw_task("calc_t2", base_commit),
        _build_calc_raw_task("calc_t3", base_commit),
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(
        json.dumps({
            "instance_ids": ["calc_t1", "calc_t2", "calc_t3"],
            "train_discriminative_ids": ["calc_t1", "calc_t2"],
            "heldout_ids": ["calc_t3"],
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_resume"

    replies_by_call = [
        # Call 0 (`calc_t1` during --limit 1): valid fix -> pass
        (
            "pkg/calc.py\n"
            "<<<<<<< SEARCH\n"
            "    return a / b\n"
            "=======\n"
            "    return 0.0 if b == 0 else a / b\n"
            ">>>>>>> REPLACE\n"
        ),
        # Call 1 (`calc_t2` during --resume): empty output -> parse_fail
        "I am not sure what to edit.",
        # Call 2 (`calc_t3` during --resume): wrong logic -> pytest_fail
        (
            "pkg/calc.py\n"
            "<<<<<<< SEARCH\n"
            "    return a / b\n"
            "=======\n"
            "    return -1.0 if b == 0 else a / b\n"
            ">>>>>>> REPLACE\n"
        ),
    ]

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        return 200, _chat_resp([{"content": replies_by_call[call_idx]}])

    with MockOpenAIServer(responder) as srv:
        # Step 1: Run with `--limit 1`
        rc1 = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "baseline",
            "--base-url", srv.base_url,
            "--model", "mock-gemma4",
            "--out-dir", str(out_dir),
            "--limit", "1",
        ])
        assert rc1 == 0
        assert len(srv.requests) == 1

        # Step 2: Resume full 3-task evaluation (`calc_t1` must be skipped, NOT re-requested)
        rc2 = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "baseline",
            "--base-url", srv.base_url,
            "--model", "mock-gemma4",
            "--out-dir", str(out_dir),
            "--resume",
        ])
        assert rc2 == 0
        assert len(srv.requests) == 3

        # Step 3: Re-running `--resume` again when all 3 are done issues 0 new requests
        rc3 = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "baseline",
            "--base-url", srv.base_url,
            "--model", "mock-gemma4",
            "--out-dir", str(out_dir),
            "--resume",
        ])
        assert rc3 == 0
        assert len(srv.requests) == 3

    traj_lines = (out_dir / "baseline_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(traj_lines) == 3

    records = [json.loads(line) for line in traj_lines]
    for rec in records:
        validate_trajectory_record(rec)
    assert [r["instance_id"] for r in records] == ["calc_t1", "calc_t2", "calc_t3"]

    funnel = json.loads((out_dir / "baseline_funnel.json").read_text(encoding="utf-8"))
    assert funnel["total"] == 3
    assert (
        funnel["parse_fail"]
        + funnel["apply_fail"]
        + funnel["pytest_fail"]
        + funnel["pass"]
        + funnel["infra_error"]
        == 3
    )
    assert funnel["pass"] == 1
    assert funnel["parse_fail"] == 1
    assert funnel["pytest_fail"] == 1
    assert set(funnel["by_split"].keys()) == {"heldout", "train_discriminative"}


# ------------------------------------------------------------------------------
# 6. Real-Repo `st_task.py` Prompt Compatibility Smoke Test (Zero Leakage)
# ------------------------------------------------------------------------------
def test_real_repo_st_task_prompt_compatibility_and_zero_test_patch_leakage() -> None:
    subset_file = ROOT_DIR / "configs" / "ab_subset.json"
    tasks_file = ROOT_DIR / "data" / "public" / "tasks.jsonl"
    repos_root = ROOT_DIR / "data" / "repos"
    if not (subset_file.is_file() and tasks_file.is_file() and repos_root.is_dir()):
        pytest.skip("Local data/public/tasks.jsonl or data/repos not present")

    ordered_ids, _ = load_subset_spec(subset_file)
    tasks_by_id = load_tasks_jsonl(tasks_file)
    raw_task = tasks_by_id[ordered_ids[0]]
    repo_dir = resolve_repo_dir(raw_task, repos_root)

    task_public = prepare_task_public(raw_task, repo_dir)
    prompt = build_initial_prompt(task_public)

    st = _load_st_namespace()
    expected_prompt = st["st_prompt"](raw_task["problem_statement"], task_public["context"])

    assert prompt == expected_prompt
    assert "## Issue" in prompt
    assert "## Code" in prompt
    assert "<<<<<<< SEARCH" in prompt
    assert "patch" not in task_public
    assert "test_patch" not in task_public

    # Verify hidden `test_patch` added test assertions do not leak into `prompt`
    added_test_lines = [
        ln[1:].strip()
        for ln in str(raw_task.get("test_patch") or "").splitlines()
        if ln.startswith("+") and not ln.startswith("+++") and "def test_" in ln
    ]
    assert added_test_lines, "Expected at least one `def test_...` in real task test_patch"
    for test_def in added_test_lines:
        assert test_def not in prompt


# ------------------------------------------------------------------------------
# 7. Hosted OpenAI-Compatible Gateway Compatibility Suite (4 Mock Tests)
# ------------------------------------------------------------------------------
def test_resolve_chat_completions_url_across_hosted_gateways() -> None:
    # Local vLLM (bare host:port)
    assert (
        resolve_chat_completions_url("http://127.0.0.1:8000")
        == "http://127.0.0.1:8000/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("http://127.0.0.1:8000/")
        == "http://127.0.0.1:8000/v1/chat/completions"
    )
    # TokenRouter (`/v1`)
    assert (
        resolve_chat_completions_url("https://api.tokenrouter.com/v1")
        == "https://api.tokenrouter.com/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("https://api.tokenrouter.com/v1/")
        == "https://api.tokenrouter.com/v1/chat/completions"
    )
    # Google AI Studio (`/v1beta/openai`)
    assert (
        resolve_chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert (
        resolve_chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai/")
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    # OpenRouter (`/api/v1`)
    assert (
        resolve_chat_completions_url("https://openrouter.ai/api/v1")
        == "https://openrouter.ai/api/v1/chat/completions"
    )
    # Full endpoint already specified
    assert (
        resolve_chat_completions_url("https://api.tokenrouter.com/v1/chat/completions/")
        == "https://api.tokenrouter.com/v1/chat/completions"
    )


def test_bearer_auth_forwarding_key_priority_and_zero_disk_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_k in (
        "TOKENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPINFRA_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(env_k, raising=False)

    # Keyless default -> empty string (no Authorization header on local vLLM)
    assert resolve_api_key() == ""

    key_file = tmp_path / ".mock_api_key"
    fake_secret = "sk-mock-secret-do-not-persist-99887766"
    key_file.write_text(f"  {fake_secret}\n", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    monkeypatch.setenv("TOKENROUTER_API_KEY", "env-tokenrouter-key")
    assert resolve_api_key() == "env-tokenrouter-key"
    assert resolve_api_key(api_key_file=key_file) == fake_secret
    assert resolve_api_key(api_key="explicit-top-key", api_key_file=key_file) == "explicit-top-key"

    repos_root = tmp_path / "repos"
    _, base_commit = _create_sample_git_repo(repos_root)
    raw_task = _build_calc_raw_task("calc_auth_1", base_commit)
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(raw_task) + "\n", encoding="utf-8")
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(json.dumps({"instance_ids": ["calc_auth_1"]}), encoding="utf-8")
    out_dir = tmp_path / "out_auth"

    valid_fix = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a / b\n"
        "=======\n"
        "    return 0.0 if b == 0 else a / b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        return 200, _chat_resp([{"content": valid_fix}])

    with MockOpenAIServer(responder) as srv:
        rc = run_ab_eval_main([
            "--subset", str(subset_path),
            "--tasks", str(tasks_path),
            "--repos-root", str(repos_root),
            "--arm", "baseline",
            "--base-url", f"{srv.base_url}/v1",
            "--api-key-file", str(key_file),
            "--model", "google/gemma-4-31b-it",
            "--out-dir", str(out_dir),
        ])
        assert rc == 0
        assert len(srv.request_headers) == 1
        assert srv.request_paths[0] == "/v1/chat/completions"
        assert srv.request_headers[0].get("Authorization") == f"Bearer {fake_secret}"

    # Guarantee secret never appears anywhere in persisted artifacts
    for persisted in out_dir.iterdir():
        if persisted.is_file():
            content = persisted.read_text(encoding="utf-8")
            assert fake_secret not in content


def test_http_429_retry_after_and_threadsafe_min_interval_throttling() -> None:
    def responder(
        payload: dict[str, Any],
        call_idx: int,
    ) -> tuple[int, dict[str, Any]] | tuple[int, dict[str, Any], dict[str, str]]:
        if call_idx == 0:
            return 429, {"error": "rate limited"}, {"Retry-After": "0"}
        return 200, _chat_resp([{"content": f"ok_{call_idx}"}])

    with MockOpenAIServer(responder) as srv:
        client = OpenAIChatClient(
            f"{srv.base_url}/v1",
            api_key="",
            max_retries=3,
            min_interval_seconds=0.12,
            backoff_base=5.0,  # Retry-After: 0 must override the 5.0s backoff!
        )
        t_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                client.chat_completions,
                model="mock-gemma4",
                messages=[{"role": "user", "content": "req1"}],
            )
            f2 = pool.submit(
                client.chat_completions,
                model="mock-gemma4",
                messages=[{"role": "user", "content": "req2"}],
            )
            r1 = f1.result()
            r2 = f2.result()
        elapsed = time.monotonic() - t_start

        assert r1["choices"][0]["content"].startswith("ok_")
        assert r2["choices"][0]["content"].startswith("ok_")
        # 3 total HTTP requests (1st 429 + retry + 2nd concurrent call), spaced >= 0.12s apart,
        # yet well below 5.0s proving `Retry-After: 0` was respected over exponential backoff.
        assert len(srv.request_timestamps) == 3
        assert elapsed < 3.0
        ts = sorted(srv.request_timestamps)
        assert ts[1] - ts[0] >= 0.09
        assert ts[2] - ts[1] >= 0.09


def test_n_gt_1_http_400_fallback_seed_stripping_and_reasoning_field() -> None:
    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if payload.get("n", 1) > 1:
            return 400, {"error": {"message": "Parameter n > 1 is not supported by this provider"}}
        if "seed" in payload:
            return 400, {"error": {"message": "Unsupported parameter: 'seed'"}}
        return 200, {
            "id": f"cmpl-{call_idx}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": (
                        {
                            "role": "assistant",
                            "content": f"<thought>HOSTED_REASONING_TRACE_{call_idx}</thought>\npatch_candidate_{call_idx}",
                        }
                        if call_idx == 2
                        else {
                            "role": "assistant",
                            "content": f"patch_candidate_{call_idx}",
                            "reasoning": f"HOSTED_REASONING_TRACE_{call_idx}",
                        }
                    ),
                }
            ],
            "usage": (
                {"prompt_tokens": 25, "completion_tokens": 0, "total_tokens": 40}
                if call_idx == 2
                else {"prompt_tokens": 25, "completion_tokens": 15, "total_tokens": 40}
            ),
        }

    with MockOpenAIServer(responder) as srv:
        client = OpenAIChatClient(f"{srv.base_url}/v1", api_key="", backoff_base=0.0)
        res = client.sample_n(
            model="google/gemma-4-31b-it",
            messages=[{"role": "user", "content": "fix issue"}],
            n=4,
            temperature=0.6,
            max_tokens=256,
            seed=42,
        )

        assert res["n_fallback_triggered"] is True
        assert res["seed_stripped"] is True
        assert len(res["choices"]) == 4
        assert all("HOSTED_REASONING_TRACE_" in c["reasoning_content"] for c in res["choices"])
        assert all(c["content"].startswith("patch_candidate_") for c in res["choices"])
        assert res["prompt_tokens"] == 100
        assert res["completion_tokens"] == 60
        # 1st call: n=4 -> 400; 2nd call: n=1 with seed -> 400 (strips seed) -> retries without seed (200);
        # followed by 3 more n=1 seedless calls (200) => 6 total HTTP requests.
        assert len(srv.requests) == 6
        assert srv.requests[0]["n"] == 4
        assert "seed" not in srv.requests[-1]


# ------------------------------------------------------------------------------
# 8. Harness-v2.1 Trace-Driven Refinements (3 Offline Tests)
# ------------------------------------------------------------------------------
def test_lazy_differential_l2_preexisting_base_failure_early_stops(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo_dir, _ = _create_sample_git_repo(repos_root)

    # Add a pre-existing broken test on `base_commit` matching `*calc*.py`
    (repo_dir / "tests" / "test_calc_legacy_env_broken.py").write_text(
        "def test_broken_on_clean_base():\n    assert 1 == 2\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-q", "-m", "add pre-existing broken test on base_commit")
    broken_base_commit = _git(repo_dir, "rev-parse", "HEAD")

    raw_task = _build_calc_raw_task("calc_lazy_l2", broken_base_commit)
    task_public = prepare_task_public(raw_task, repo_dir)

    valid_fix = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a / b\n"
        "=======\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        return 200, _chat_resp([{"content": valid_fix}])

    with MockOpenAIServer(responder) as srv:
        client = OpenAIChatClient(srv.base_url, api_key="", backoff_base=0.0)
        result = run_agent(
            task_public,
            arm="harness_v2_repair",
            client=client,
            model="mock-gemma4",
            base_repo_dir=repo_dir,
            max_attempts=3,
        )
        # Lazy differential check sees clean `base_commit` also fails -> early stops on Attempt 1!
        assert len(srv.requests) == 1
        assert result["attempt_count"] == 1
        assert result["selected_attempt"] == 1
        pre = result["repair_trace"][0]["precheck"]
        assert pre["l1_passed"] is True
        assert pre["l2_status"] == "preexisting_base_failure"
        assert pre["base_l2_returncode"] != 0


def test_cross_turn_best_candidate_preserves_applied_patch_over_final_truncation(
    tmp_path: Path,
) -> None:
    repos_root = tmp_path / "repos"
    repo_dir, base_commit = _create_sample_git_repo(repos_root)
    raw_task = _build_calc_raw_task("calc_best_turn", base_commit)
    task_public = prepare_task_public(raw_task, repo_dir)

    # Turn 2 applies cleanly (L1 passes) though L2 fails (`add` broken), whereas Turn 1 & Turn 3 truncate!
    turn2_applied_but_l2_fail = (
        "pkg/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "=======\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        ">>>>>>> REPLACE\n"
    )

    def responder(payload: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx in (0, 2):
            return 200, _chat_resp([{
                "content": "",
                "reasoning_content": "long unfinished thinking...",
                "finish_reason": "length",
            }])
        return 200, _chat_resp([{
            "content": turn2_applied_but_l2_fail,
            "reasoning_content": "turn 2 concise reasoning",
            "finish_reason": "stop",
        }])

    with MockOpenAIServer(responder) as srv:
        client = OpenAIChatClient(srv.base_url, api_key="", backoff_base=0.0)
        result = run_agent(
            task_public,
            arm="harness_v2_repair",
            client=client,
            model="mock-gemma4",
            base_repo_dir=repo_dir,
            max_attempts=3,
        )
        assert result["attempt_count"] == 3
        assert result["selected_attempt"] == 2
        assert result["selected_candidate_index"] == 1
        assert result["finish_reason"] == "stop"
        assert result["raw_output"] == turn2_applied_but_l2_fail
        assert "diff --git a/pkg/calc.py b/pkg/calc.py" in result["parsed_patch"]
        assert [s["selected_for_submission"] for s in result["repair_trace"]] == [False, True, False]


def test_targeted_feedback_for_truncation_and_nonexistent_path_typo(tmp_path: Path) -> None:
    repos_root = tmp_path / "repos"
    repo_dir, base_commit = _create_sample_git_repo(repos_root)
    raw_task = _build_calc_raw_task("calc_feedback_v21", base_commit)
    task_public = prepare_task_public(raw_task, repo_dir)

    # 1. Truncated response -> feedback must explicitly ask to compress `<thought>` reasoning
    pre_trunc = run_l1_l2_precheck(
        task_public,
        "",
        base_repo_dir=repo_dir,
        finish_reason="length",
    )
    fb_trunc = format_repair_feedback(pre_trunc)
    assert pre_trunc["error_subtype"] == "truncated"
    assert "compress your `<thought>` reasoning" in fb_trunc
    assert "SEARCH/REPLACE" in fb_trunc

    # 2. Misspelled non-existent path (`pkg/calcc_typo.py`) -> classified as `search_not_found`
    #    and feedback lists valid repository paths from `task_public["context"]` (`pkg/calc.py`)
    bad_path_reply = (
        "pkg/calcc_typo.py\n"
        "<<<<<<< SEARCH\n"
        "    return a / b\n"
        "=======\n"
        "    return 0.0 if b == 0 else a / b\n"
        ">>>>>>> REPLACE\n"
    )
    pre_typo = run_l1_l2_precheck(
        task_public,
        bad_path_reply,
        base_repo_dir=repo_dir,
        finish_reason="stop",
    )
    fb_typo = format_repair_feedback(pre_typo)
    assert pre_typo["error_subtype"] == "search_not_found"
    assert "pkg/calcc_typo.py" in fb_typo
    assert "Valid repository file paths in this task context:" in fb_typo
    assert "`pkg/calc.py`" in fb_typo
