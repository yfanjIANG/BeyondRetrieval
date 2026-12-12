"""Unified local CPU evaluation harness and reproducible error-funnel CLI.

Exposes decoupled, importable building blocks (`parse_to_patch`, `check_and_apply_patch`,
`run_pytest`, `evaluate_sample`, `evaluate_batch`) for zero-GPU local verification and
future Harness-v2 pre-check / retry loops.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import functools
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from scripts.eval_schema import (
        build_trajectory_record,
        compute_error_funnel,
        format_funnel_table,
        write_trajectories_jsonl,
    )
except ImportError:  # pragma: no cover
    from eval_schema import (  # type: ignore[no-redef]
        build_trajectory_record,
        compute_error_funnel,
        format_funnel_table,
        write_trajectories_jsonl,
    )

_PROTECTED_FILENAMES: frozenset[str] = frozenset({
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pyproject.toml",
    "tox.ini",
    "setup.cfg",
    "setup.py",
    "sitecustomize.py",
    "usercustomize.py",
    "_swegemma_stubs.py",
})

_GIT_IDENTITY: tuple[str, ...] = (
    "-c",
    "user.name=eval_harness",
    "-c",
    "user.email=eval@localhost",
    "-c",
    "commit.gpgsign=false",
)


@functools.lru_cache(maxsize=1)
def _load_st_namespace() -> dict[str, Any]:
    """Read-only load of oracle_hint.py + posttraining/cells/st_task.py (stdlib only)."""
    ns: dict[str, Any] = {}
    oracle_path = ROOT_DIR / "scripts" / "oracle_hint.py"
    st_path = ROOT_DIR / "posttraining" / "cells" / "st_task.py"
    for mod_path in (oracle_path, st_path):
        source = mod_path.read_text(encoding="utf-8")
        exec(compile(source, str(mod_path), "exec"), ns)  # noqa: S102
    return ns


def is_protected_path(rel_path: str, extra_protected_paths: Sequence[str] = ()) -> bool:
    """Return True if `rel_path` targets tests, runner config, or CI files."""
    clean = rel_path.strip().strip('"').removeprefix("a/").removeprefix("b/").lstrip("/")
    if not clean or clean == "dev/null":
        return False
    extra_norm = {p.strip().lstrip("/") for p in extra_protected_paths if p and p.strip()}
    if clean in extra_norm:
        return True
    p = Path(clean)
    name = p.name
    if name in _PROTECTED_FILENAMES or name.endswith(".pth"):
        return True
    if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
        return True
    dir_parts = {part.lower() for part in p.parts[:-1]}
    if ".github" in dir_parts:
        return True
    return bool({"tests", "test", "testing"} & dir_parts and name.endswith(".py"))


def extract_patch_paths(patch_text: str) -> list[str]:
    """Extract repository-relative file paths touched by a unified diff."""
    paths: list[str] = []
    for raw_line in (patch_text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("diff --git "):
            m = re.match(r'^diff --git\s+"?a/(.+?)"?\s+"?b/(.+?)"?$', line)
            if m:
                for candidate in (m.group(1), m.group(2)):
                    if candidate != "/dev/null" and candidate not in paths:
                        paths.append(candidate)
        elif line.startswith(("+++ ", "--- ")):
            target = line[4:].split("\t", 1)[0].strip().strip('"')
            if target in ("/dev/null", "a/dev/null", "b/dev/null"):
                continue
            if target.startswith(("a/", "b/")):
                target = target[2:]
            if target and target not in paths:
                paths.append(target)
    return paths


def filter_protected_patch(
    patch_text: str,
    extra_protected_paths: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Strip protected file sections from a unified diff and return `(kept_diff, dropped_files)`."""
    if not patch_text or not patch_text.strip():
        return "", []

    lines = patch_text.splitlines(keepends=True)
    sections: list[str] = []
    current: list[str] = []
    saw_hunk = False
    has_git_header = False

    for line in lines:
        if line.startswith("diff --git "):
            if current:
                sections.append("".join(current))
            current = [line]
            saw_hunk = False
            has_git_header = True
            continue
        if (
            line.startswith("--- ")
            and current
            and (saw_hunk or not has_git_header)
            and not any(x.startswith("diff --git ") and not saw_hunk for x in current[-2:])
        ):
            if saw_hunk:
                sections.append("".join(current))
                current = [line]
                saw_hunk = False
                has_git_header = False
                continue
        if line.startswith("@@ "):
            saw_hunk = True
        current.append(line)

    if current:
        sections.append("".join(current))

    kept: list[str] = []
    dropped: list[str] = []
    for sec in sections:
        sec_paths = extract_patch_paths(sec)
        bad_paths = [p for p in sec_paths if is_protected_path(p, extra_protected_paths)]
        if bad_paths:
            for p in bad_paths:
                if p not in dropped:
                    dropped.append(p)
        else:
            kept.append(sec)

    kept_text = "".join(kept)
    if kept_text.strip() and not kept_text.endswith("\n"):
        kept_text += "\n"
    return (kept_text if kept_text.strip() else ""), dropped


def _extract_unified_diff_candidate(text: str) -> str:
    """Extract a unified diff from fenced markdown or raw model text if present."""
    for match in re.finditer(r"```(?:diff|patch)?\s*\n(.*?)```", text, flags=re.DOTALL):
        body = match.group(1)
        if ("diff --git " in body or "--- " in body) and "@@ " in body:
            return body
    lines = text.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if line.startswith(("diff --git ", "--- a/", "--- /dev/null")):
            tail = "".join(lines[idx:])
            if "@@ " in tail and "+++ " in tail:
                return tail
    return ""


def parse_to_patch(
    raw_output: str,
    *,
    repo_dir: Path | None = None,
    context: Sequence[dict[str, Any]] | None = None,
    known_files: set[str] | None = None,
    finish_reason: str = "stop",
    extra_protected_paths: Sequence[str] = (),
    prebuilt_patch: str | None = None,
) -> dict[str, Any]:
    """Parse raw model output (SEARCH/REPLACE or unified diff) into a filtered unified diff.

    Pure function (read-only access to `repo_dir` when resolving base files for SEARCH/REPLACE).
    Returns a dict with:
        `parsed_patch`, `parse_status`, `parse_error`, `dropped_files`,
        and early failure hints `early_stage`, `early_subtype`, `early_apply_stderr`.
    """
    if finish_reason == "length":
        return {
            "parsed_patch": "",
            "parse_status": "truncated",
            "parse_error": "Model generation stopped due to max_tokens length limit",
            "dropped_files": [],
            "early_stage": "parse_fail",
            "early_subtype": "truncated",
            "early_apply_stderr": "",
        }

    # Case 1: Prebuilt diff (e.g. extracted from a multi-turn working tree)
    if prebuilt_patch is not None:
        if not prebuilt_patch.strip():
            return {
                "parsed_patch": "",
                "parse_status": "empty_patch",
                "parse_error": "",
                "dropped_files": [],
                "early_stage": "parse_fail",
                "early_subtype": "empty_patch",
                "early_apply_stderr": "",
            }
        kept, dropped = filter_protected_patch(prebuilt_patch, extra_protected_paths)
        if not kept:
            return {
                "parsed_patch": "",
                "parse_status": "empty_patch",
                "parse_error": "All modified files were protected test/config paths",
                "dropped_files": dropped,
                "early_stage": "parse_fail",
                "early_subtype": "protected_files_only" if dropped else "empty_patch",
                "early_apply_stderr": "",
            }
        return {
            "parsed_patch": kept,
            "parse_status": "ok",
            "parse_error": "",
            "dropped_files": dropped,
            "early_stage": None,
            "early_subtype": None,
            "early_apply_stderr": "",
        }

    text = raw_output or ""
    if not text.strip():
        return {
            "parsed_patch": "",
            "parse_status": "empty_patch",
            "parse_error": "",
            "dropped_files": [],
            "early_stage": "parse_fail",
            "early_subtype": "empty_patch",
            "early_apply_stderr": "",
        }

    st = _load_st_namespace()

    # Case 2: Single-turn SEARCH/REPLACE blocks
    if "<<<<<<< SEARCH" in text or ">>>>>>> REPLACE" in text:
        eff_known = set(known_files) if known_files is not None else (
            {entry["file"] for entry in context} if context is not None else None
        )
        parse_input = text
        if eff_known is None:
            # st_path_token with known=None only accepts '*.py' or paths with '/';
            # alias root-level protected config names so st_parse_edits recognizes them without modifying st_task.py.
            norm_lines: list[str] = []
            for ln in text.split("\n"):
                token = ln.strip().strip("`*:#()[]\"'").removeprefix("./")
                if token in _PROTECTED_FILENAMES and not token.endswith(".py") and "/" not in token:
                    norm_lines.append(f"__root_protected__/{token}")
                else:
                    norm_lines.append(ln)
            parse_input = "\n".join(norm_lines)
        try:
            raw_edits = st["st_parse_edits"](parse_input, eff_known)
            edits = [
                (p.removeprefix("__root_protected__/"), s, r)
                for p, s, r in raw_edits
            ]
        except ValueError as exc:
            return {
                "parsed_patch": "",
                "parse_status": "parse_fail",
                "parse_error": str(exc),
                "dropped_files": [],
                "early_stage": "parse_fail",
                "early_subtype": "syntax_parse_fail",
                "early_apply_stderr": "",
            }

        dropped_paths: list[str] = []
        kept_edits: list[tuple[str, str, str]] = []
        for path, search, replace in edits:
            if is_protected_path(path, extra_protected_paths):
                if path not in dropped_paths:
                    dropped_paths.append(path)
            else:
                kept_edits.append((path, search, replace))

        if not kept_edits:
            return {
                "parsed_patch": "",
                "parse_status": "empty_patch",
                "parse_error": "All SEARCH/REPLACE blocks targeted protected files",
                "dropped_files": dropped_paths,
                "early_stage": "parse_fail",
                "early_subtype": "protected_files_only" if dropped_paths else "empty_patch",
                "early_apply_stderr": "",
            }

        eff_context: list[dict[str, Any]]
        if context is not None:
            eff_context = list(context)
        elif repo_dir is not None:
            eff_context = []
            seen_files: set[str] = set()
            for path, _, _ in kept_edits:
                if path in seen_files:
                    continue
                seen_files.add(path)
                candidate = (Path(repo_dir) / path).resolve()
                root_resolved = Path(repo_dir).resolve()
                if not candidate.is_relative_to(root_resolved):
                    return {
                        "parsed_patch": "",
                        "parse_status": "parse_fail",
                        "parse_error": f"Unsafe path outside repository: {path}",
                        "dropped_files": dropped_paths,
                        "early_stage": "parse_fail",
                        "early_subtype": "syntax_parse_fail",
                        "early_apply_stderr": "",
                    }
                base_text = (
                    candidate.read_bytes().decode("utf-8", errors="replace")
                    if candidate.is_file()
                    else None
                )
                eff_context.append({"file": path, "base": base_text})
        else:
            raise ValueError("parse_to_patch requires `context` or `repo_dir` for SEARCH/REPLACE blocks")

        # Validate missing file when non-empty SEARCH targets a non-existent path
        base_map = {e["file"]: e["base"] for e in eff_context}
        for path, search, _ in kept_edits:
            if path not in base_map or (base_map[path] is None and search):
                msg = f"{path} does not exist on base commit (cannot match non-empty SEARCH)"
                return {
                    "parsed_patch": "",
                    "parse_status": "ok",
                    "parse_error": "",
                    "dropped_files": dropped_paths,
                    "early_stage": "apply_fail",
                    "early_subtype": "search_not_found",
                    "early_apply_stderr": msg,
                }

        try:
            after = st["st_apply_edits"](kept_edits, eff_context)
        except ValueError as exc:
            err_msg = str(exc)
            m_hits = re.search(r"SEARCH found (\d+) times", err_msg)
            if m_hits and int(m_hits.group(1)) > 1:
                subtype = "search_ambiguous"
            else:
                subtype = "search_not_found"
            return {
                "parsed_patch": "",
                "parse_status": "ok",
                "parse_error": "",
                "dropped_files": dropped_paths,
                "early_stage": "apply_fail",
                "early_subtype": subtype,
                "early_apply_stderr": err_msg,
            }

        if not after:
            return {
                "parsed_patch": "",
                "parse_status": "empty_patch",
                "parse_error": "Edits produced no net change",
                "dropped_files": dropped_paths,
                "early_stage": "parse_fail",
                "early_subtype": "protected_files_only" if dropped_paths else "empty_patch",
                "early_apply_stderr": "",
            }

        diff_text = st["st_patch"](base_map, after)
        return {
            "parsed_patch": diff_text,
            "parse_status": "ok",
            "parse_error": "",
            "dropped_files": dropped_paths,
            "early_stage": None,
            "early_subtype": None,
            "early_apply_stderr": "",
        }

    # Case 3: Unified diff inside model response
    diff_candidate = _extract_unified_diff_candidate(text)
    if diff_candidate:
        kept, dropped = filter_protected_patch(diff_candidate, extra_protected_paths)
        if not kept:
            return {
                "parsed_patch": "",
                "parse_status": "empty_patch",
                "parse_error": "All unified diff sections targeted protected files",
                "dropped_files": dropped,
                "early_stage": "parse_fail",
                "early_subtype": "protected_files_only" if dropped else "empty_patch",
                "early_apply_stderr": "",
            }
        return {
            "parsed_patch": kept,
            "parse_status": "ok",
            "parse_error": "",
            "dropped_files": dropped,
            "early_stage": None,
            "early_subtype": None,
            "early_apply_stderr": "",
        }

    # Non-empty text with neither SEARCH/REPLACE blocks nor a valid unified diff
    return {
        "parsed_patch": "",
        "parse_status": "parse_fail",
        "parse_error": "No valid SEARCH/REPLACE blocks or unified diff hunks found in output",
        "dropped_files": [],
        "early_stage": "parse_fail",
        "early_subtype": "syntax_parse_fail",
        "early_apply_stderr": "",
    }


def check_and_apply_patch(repo_dir: str | Path, patch_text: str) -> dict[str, Any]:
    """Run `git apply --check` followed by `git apply`, preserving exit code and stderr."""
    repo = Path(repo_dir)
    if not (patch_text or "").strip():
        return {
            "git_apply_status": "skipped",
            "git_apply_returncode": None,
            "git_apply_stderr": "",
        }

    normalized = patch_text if patch_text.endswith("\n") else patch_text + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".patch", delete=False) as handle:
        handle.write(normalized)
        patch_file = Path(handle.name)

    try:
        check_res = subprocess.run(
            ["git", "-C", str(repo), "apply", "--check", "--binary", "--whitespace=nowarn", str(patch_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if check_res.returncode != 0:
            err_detail = (check_res.stderr or check_res.stdout or "").strip()
            return {
                "git_apply_status": "apply_fail",
                "git_apply_returncode": check_res.returncode,
                "git_apply_stderr": err_detail,
            }

        apply_res = subprocess.run(
            ["git", "-C", str(repo), "apply", "--binary", "--whitespace=nowarn", str(patch_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if apply_res.returncode != 0:
            err_detail = (apply_res.stderr or apply_res.stdout or "").strip()
            return {
                "git_apply_status": "apply_fail",
                "git_apply_returncode": apply_res.returncode,
                "git_apply_stderr": err_detail,
            }

        return {
            "git_apply_status": "applied",
            "git_apply_returncode": 0,
            "git_apply_stderr": (apply_res.stderr or "").strip(),
        }
    finally:
        patch_file.unlink(missing_ok=True)


def _drain_pipe(stream: Any, chunks: list[bytes], max_bytes: int = 10 * 1024 * 1024) -> None:
    """Continuously drain a subprocess pipe so partial output is never lost on timeout."""
    kept = 0
    try:
        while True:
            data = stream.read(4096)
            if not data:
                break
            if kept < max_bytes:
                slice_bytes = data[: max_bytes - kept]
                chunks.append(slice_bytes)
                kept += len(slice_bytes)
    finally:
        try:
            stream.close()
        except OSError:
            pass


def run_pytest(
    repo_dir: str | Path,
    *,
    test_cmd: str | Sequence[str] | None = None,
    test_files: Sequence[str] = (),
    timeout_seconds: float = 180.0,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute pytest in `repo_dir`, preserving partial stdout/stderr even on timeout."""
    workspace = Path(repo_dir).resolve()
    if test_cmd is None:
        targets = [p for p in test_files if Path(p).name != "conftest.py"] or list(test_files)
        argv: list[str] = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:anyio",
            "-W",
            "ignore::DeprecationWarning",
            "-W",
            "ignore::UserWarning",
            *targets,
        ]
    elif isinstance(test_cmd, str):
        argv = ["/bin/bash", "-c", test_cmd]
    else:
        argv = [str(part) for part in test_cmd]

    py_paths = [str(workspace)]
    if (workspace / "src").is_dir():
        py_paths.insert(0, str(workspace / "src"))
    existing_py_path = os.environ.get("PYTHONPATH", "")
    if existing_py_path:
        py_paths.append(existing_py_path)

    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(py_paths),
    })
    if extra_env:
        env.update(extra_env)

    started = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=str(workspace),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(target=_drain_pipe, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_pipe, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        for sig_target in (proc.pid,):
            try:
                os.killpg(os.getpgid(sig_target), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

    t_out.join(timeout=3.0)
    t_err.join(timeout=3.0)
    elapsed = round(time.monotonic() - started, 4)

    stdout_str = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(err_chunks).decode("utf-8", errors="replace")
    combined = f"STDOUT:\n{stdout_str}\nSTDERR:\n{stderr_str}"

    if timed_out:
        returncode = 124
        error_stage = "pytest_fail"
        error_subtype = "pytest_timeout"
        pass_fail = "fail"
    else:
        returncode = int(proc.returncode if proc.returncode is not None else 1)
        if returncode == 0:
            pass_fail = "pass"
            error_stage = "none"
            error_subtype = "none"
        elif returncode == 4 or "ImportError while loading conftest" in combined:
            pass_fail = "fail"
            error_stage = "pytest_fail"
            error_subtype = "pytest_exit4_import_error"
        else:
            pass_fail = "fail"
            error_stage = "pytest_fail"
            error_subtype = "pytest_assert_fail"

    return {
        "pytest_returncode": returncode,
        "pytest_stdout_stderr": combined,
        "timed_out": timed_out,
        "pass_fail": pass_fail,
        "error_stage": error_stage,
        "error_subtype": error_subtype,
        "duration_seconds": elapsed,
    }


def _prepare_isolated_git_clone(
    source_repo: Path,
    dest_repo: Path,
    base_commit: str | None = None,
) -> None:
    """Create a clean, isolated git working tree at `base_commit` without touching `source_repo`."""
    src = Path(source_repo).resolve()
    dst = Path(dest_repo).resolve()
    if (src / ".git").exists():
        subprocess.run(
            ["git", "clone", "-q", "--shared", "--no-checkout", str(src), str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        target_ref = base_commit or "HEAD"
        subprocess.run(
            ["git", "-C", str(dst), "checkout", "-q", "--detach", target_ref],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        shutil.copytree(src, dst)
        subprocess.run(["git", "-C", str(dst), "init", "-q"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(dst), "add", "-A"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(dst), *_GIT_IDENTITY, "commit", "-q", "--allow-empty", "-m", "base"],
            check=True,
            capture_output=True,
        )


def _reset_paths_to_head(repo_dir: Path, paths: Sequence[str]) -> None:
    """Restore test paths to HEAD (or unlink untracked ones) before applying `test_patch`."""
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


def resolve_repo_dir(task: dict[str, Any], repos_root: str | Path) -> Path:
    """Locate the local git clone for `task['repo']` under `repos_root`."""
    root = Path(repos_root)
    repo_name = str(task.get("repo") or "")
    candidates = [
        root / repo_name,
        root / repo_name.replace("/", "__"),
        root / repo_name.split("/")[-1],
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / ".git").exists():
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"Local repository for {repo_name!r} not found under {root} (checked {[str(c) for c in candidates]})"
    )


def evaluate_sample(
    task: dict[str, Any],
    sample: dict[str, Any],
    *,
    base_repo_dir: str | Path,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run full isolated evaluation (`parse -> git apply -> test_patch -> pytest`) for one sample."""
    t_start = time.monotonic()
    instance_id = str(sample.get("instance_id") or sample.get("id") or task["instance_id"])
    prompt = str(sample.get("prompt") if sample.get("prompt") is not None else task.get("prompt", ""))
    raw_output = str(sample.get("raw_output") if sample.get("raw_output") is not None else sample.get("content", ""))
    finish_reason = str(sample.get("finish_reason") or "stop")
    arm = str(sample.get("arm") or "baseline")
    model_id = str(sample.get("model_id") or "")
    attempt_count = int(sample.get("attempt_count", 1))
    sample_k = int(sample.get("k", sample.get("sample_k", 0)))
    prebuilt_patch = sample.get("prebuilt_patch")

    if sample.get("request_error") or sample.get("outcome") == "request_error":
        err_msg = str(sample.get("request_error") or sample.get("grading_error") or "Model request failed")
        return build_trajectory_record(
            instance_id=instance_id,
            prompt=prompt,
            raw_output=raw_output,
            parsed_patch="",
            parse_status="request_error",
            git_apply_status="skipped",
            git_apply_stderr="",
            pytest_returncode=None,
            pytest_stdout_stderr="",
            pass_fail="fail",
            error_stage="infra_error",
            error_subtype="request_error",
            arm=arm,
            model_id=model_id,
            attempt_count=attempt_count,
            parse_error=err_msg,
            wall_seconds=time.monotonic() - t_start,
            sample_k=sample_k,
            finish_reason=finish_reason,
            grading_error=err_msg,
        )

    test_patch = str(task.get("test_patch") or "")
    test_patch_files = extract_patch_paths(test_patch)
    extra_protected = list(dict.fromkeys([*(task.get("test_files") or ()), *test_patch_files]))
    eff_timeout = float(
        timeout_seconds
        if timeout_seconds is not None
        else task.get("timeout_seconds", 180.0)
    )

    with tempfile.TemporaryDirectory(prefix="eval_harness_") as tmp_dir:
        work_repo = Path(tmp_dir) / "repo"
        try:
            _prepare_isolated_git_clone(Path(base_repo_dir), work_repo, task.get("base_commit"))
        except Exception as exc:
            err_msg = f"Failed to prepare isolated git workspace: {exc}"
            return build_trajectory_record(
                instance_id=instance_id,
                prompt=prompt,
                raw_output=raw_output,
                parsed_patch="",
                parse_status="request_error",
                git_apply_status="skipped",
                git_apply_stderr="",
                pytest_returncode=None,
                pytest_stdout_stderr="",
                pass_fail="fail",
                error_stage="infra_error",
                error_subtype="sandbox_error",
                arm=arm,
                model_id=model_id,
                attempt_count=attempt_count,
                wall_seconds=time.monotonic() - t_start,
                sample_k=sample_k,
                finish_reason=finish_reason,
                grading_error=err_msg,
            )

        parsed = parse_to_patch(
            raw_output,
            repo_dir=work_repo,
            context=task.get("context"),
            known_files=set(task["known_files"]) if task.get("known_files") else None,
            finish_reason=finish_reason,
            extra_protected_paths=extra_protected,
            prebuilt_patch=prebuilt_patch,
        )

        # Stage 1: Parse failure or empty / protected-only patch
        if parsed["early_stage"] == "parse_fail":
            return build_trajectory_record(
                instance_id=instance_id,
                prompt=prompt,
                raw_output=raw_output,
                parsed_patch="",
                parse_status=parsed["parse_status"],
                git_apply_status="skipped",
                git_apply_stderr="",
                pytest_returncode=None,
                pytest_stdout_stderr="",
                pass_fail="fail",
                error_stage="parse_fail",
                error_subtype=parsed["early_subtype"],
                dropped_files=parsed["dropped_files"],
                arm=arm,
                model_id=model_id,
                attempt_count=attempt_count,
                parse_error=parsed["parse_error"],
                wall_seconds=time.monotonic() - t_start,
                sample_k=sample_k,
                finish_reason=finish_reason,
            )

        # Stage 2a: Single-turn SEARCH match / ambiguity failure during edit resolution
        if parsed["early_stage"] == "apply_fail":
            return build_trajectory_record(
                instance_id=instance_id,
                prompt=prompt,
                raw_output=raw_output,
                parsed_patch="",
                parse_status="ok",
                git_apply_status="apply_fail",
                git_apply_stderr=parsed["early_apply_stderr"],
                pytest_returncode=None,
                pytest_stdout_stderr="",
                pass_fail="fail",
                error_stage="apply_fail",
                error_subtype=parsed["early_subtype"],
                dropped_files=parsed["dropped_files"],
                arm=arm,
                model_id=model_id,
                attempt_count=attempt_count,
                git_apply_returncode=1,
                wall_seconds=time.monotonic() - t_start,
                sample_k=sample_k,
                finish_reason=finish_reason,
                grading_error=parsed["early_apply_stderr"],
            )

        # Stage 2b: `git apply --check` + `git apply`
        apply_res = check_and_apply_patch(work_repo, parsed["parsed_patch"])
        if apply_res["git_apply_status"] != "applied":
            return build_trajectory_record(
                instance_id=instance_id,
                prompt=prompt,
                raw_output=raw_output,
                parsed_patch=parsed["parsed_patch"],
                parse_status="ok",
                git_apply_status="apply_fail",
                git_apply_stderr=apply_res["git_apply_stderr"],
                pytest_returncode=None,
                pytest_stdout_stderr="",
                pass_fail="fail",
                error_stage="apply_fail",
                error_subtype="git_apply_conflict",
                dropped_files=parsed["dropped_files"],
                arm=arm,
                model_id=model_id,
                attempt_count=attempt_count,
                git_apply_returncode=apply_res["git_apply_returncode"],
                wall_seconds=time.monotonic() - t_start,
                sample_k=sample_k,
                finish_reason=finish_reason,
                grading_error=apply_res["git_apply_stderr"],
            )

        # Stage 3a: Apply verification `test_patch` (infrastructure step)
        if test_patch.strip():
            _reset_paths_to_head(work_repo, test_patch_files)
            tp_res = check_and_apply_patch(work_repo, test_patch)
            if tp_res["git_apply_status"] != "applied":
                tp_err = f"test_patch failed to apply: {tp_res['git_apply_stderr']}"
                return build_trajectory_record(
                    instance_id=instance_id,
                    prompt=prompt,
                    raw_output=raw_output,
                    parsed_patch=parsed["parsed_patch"],
                    parse_status="ok",
                    git_apply_status="applied",
                    git_apply_stderr=apply_res["git_apply_stderr"],
                    pytest_returncode=None,
                    pytest_stdout_stderr="",
                    pass_fail="fail",
                    error_stage="infra_error",
                    error_subtype="test_patch_apply_fail",
                    dropped_files=parsed["dropped_files"],
                    arm=arm,
                    model_id=model_id,
                    attempt_count=attempt_count,
                    git_apply_returncode=0,
                    pytest_executed=False,
                    wall_seconds=time.monotonic() - t_start,
                    sample_k=sample_k,
                    finish_reason=finish_reason,
                    grading_error=tp_err,
                )

        # Stage 3b: Run pytest
        py_files = [p for p in extra_protected if p.endswith(".py")]
        py_res = run_pytest(
            work_repo,
            test_cmd=task.get("test_cmd"),
            test_files=py_files,
            timeout_seconds=eff_timeout,
        )

        return build_trajectory_record(
            instance_id=instance_id,
            prompt=prompt,
            raw_output=raw_output,
            parsed_patch=parsed["parsed_patch"],
            parse_status="ok",
            git_apply_status="applied",
            git_apply_stderr=apply_res["git_apply_stderr"],
            pytest_returncode=py_res["pytest_returncode"],
            pytest_stdout_stderr=py_res["pytest_stdout_stderr"],
            pass_fail=py_res["pass_fail"],
            error_stage=py_res["error_stage"],
            error_subtype=py_res["error_subtype"],
            dropped_files=parsed["dropped_files"],
            arm=arm,
            model_id=model_id,
            attempt_count=attempt_count,
            git_apply_returncode=0,
            pytest_executed=True,
            timed_out=py_res["timed_out"],
            wall_seconds=time.monotonic() - t_start,
            sample_k=sample_k,
            finish_reason=finish_reason,
        )


def evaluate_batch(
    tasks_by_id: dict[str, dict[str, Any]],
    samples: Iterable[dict[str, Any]],
    *,
    repos_root: str | Path,
    out_jsonl: str | Path,
    funnel_out: str | Path | None = None,
    timeout_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a stream of samples, persist unified `trajectories.jsonl`, and compute the funnel."""
    records: list[dict[str, Any]] = []
    for sample in samples:
        iid = str(sample.get("instance_id") or sample.get("id") or "")
        if iid not in tasks_by_id:
            raise KeyError(f"Sample references unknown task instance_id: {iid!r}")
        task = tasks_by_id[iid]
        repo_dir = resolve_repo_dir(task, repos_root)
        rec = evaluate_sample(
            task,
            sample,
            base_repo_dir=repo_dir,
            timeout_seconds=timeout_seconds,
        )
        records.append(rec)

    write_trajectories_jsonl(records, out_jsonl)
    funnel = compute_error_funnel(out_jsonl)
    if funnel_out is not None:
        funnel_path = Path(funnel_out)
        funnel_path.parent.mkdir(parents=True, exist_ok=True)
        funnel_path.write_text(json.dumps(funnel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return records, funnel


def _load_jsonl_dicts(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_self_check() -> dict[str, Any]:
    """Zero-GPU offline smoke test in a temporary git repository covering all 4 funnel stages."""
    with tempfile.TemporaryDirectory(prefix="eval_harness_selfcheck_") as tmp:
        tmp_root = Path(tmp)
        repos_root = tmp_root / "repos"
        repo_dir = repos_root / "toy"
        (repo_dir / "toy").mkdir(parents=True)
        (repo_dir / "tests").mkdir(parents=True)

        (repo_dir / "toy" / "__init__.py").write_text("", encoding="utf-8")
        (repo_dir / "toy" / "math_ops.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a - b\n",
            encoding="utf-8",
        )
        (repo_dir / "tests" / "test_math_ops.py").write_text(
            "from toy.math_ops import add\n\ndef test_zero():\n    assert add(2, 0) == 2\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(repo_dir), *_GIT_IDENTITY, "commit", "-q", "-m", "base"],
            check=True,
        )
        base_commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        test_patch = (
            "diff --git a/tests/test_math_ops.py b/tests/test_math_ops.py\n"
            "--- a/tests/test_math_ops.py\n"
            "+++ b/tests/test_math_ops.py\n"
            "@@ -2,3 +2,6 @@ from toy.math_ops import add\n"
            " \n"
            " def test_zero():\n"
            "     assert add(2, 0) == 2\n"
            "+\n"
            "+def test_positive():\n"
            "+    assert add(2, 3) == 5\n"
        )
        tasks = {
            "toy_1": {
                "instance_id": "toy_1",
                "repo": "org/toy",
                "base_commit": base_commit,
                "test_patch": test_patch,
                "prompt": "Fix toy/math_ops.py add(a, b) so it returns a + b.",
            }
        }
        samples = [
            {
                "instance_id": "toy_1",
                "k": 0,
                "arm": "self_check",
                "model_id": "mock-gemma4",
                "raw_output": "toy/math_ops.py\n<<<<<<< SEARCH\nunterminated",
            },
            {
                "instance_id": "toy_1",
                "k": 1,
                "arm": "self_check",
                "model_id": "mock-gemma4",
                "raw_output": (
                    "toy/math_ops.py\n<<<<<<< SEARCH\n    return a * b\n"
                    "=======\n    return a + b\n>>>>>>> REPLACE\n"
                ),
            },
            {
                "instance_id": "toy_1",
                "k": 2,
                "arm": "self_check",
                "model_id": "mock-gemma4",
                "raw_output": (
                    "toy/math_ops.py\n<<<<<<< SEARCH\n    return a - b\n"
                    "=======\n    return a * b\n>>>>>>> REPLACE\n"
                ),
            },
            {
                "instance_id": "toy_1",
                "k": 3,
                "arm": "self_check",
                "model_id": "mock-gemma4",
                "raw_output": (
                    "toy/math_ops.py\n<<<<<<< SEARCH\n    return a - b\n"
                    "=======\n    return a + b\n>>>>>>> REPLACE\n"
                ),
            },
        ]

        out_jsonl = tmp_root / "trajectories.jsonl"
        funnel_json = tmp_root / "funnel.json"
        _, funnel = evaluate_batch(
            tasks,
            samples,
            repos_root=repos_root,
            out_jsonl=out_jsonl,
            funnel_out=funnel_json,
            timeout_seconds=30.0,
        )
        assert (
            funnel["total"] == 4
            and funnel["parse_fail"] == 1
            and funnel["apply_fail"] == 1
            and funnel["pytest_fail"] == 1
            and funnel["pass"] == 1
            and funnel["infra_error"] == 0
        ), funnel
        print(format_funnel_table(funnel))
        print("SELF_CHECK_OK " + json.dumps(funnel, sort_keys=True))
        return funnel


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_harness.py",
        description="Unified zero-GPU local evaluation harness and error-funnel reporter.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run offline end-to-end self-check on a temporary git repo and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")

    eval_p = subparsers.add_parser("eval", help="Evaluate model samples into unified trajectories.jsonl")
    eval_p.add_argument("--tasks", required=True, type=Path, help="Path to tasks JSONL file")
    eval_p.add_argument("--samples", required=True, type=Path, help="Path to model outputs JSONL file")
    eval_p.add_argument("--repos-root", required=True, type=Path, help="Directory holding local git clones")
    eval_p.add_argument("--out", required=True, type=Path, help="Destination trajectories.jsonl path")
    eval_p.add_argument("--funnel-out", type=Path, default=None, help="Optional destination funnel JSON path")
    eval_p.add_argument("--timeout", type=float, default=None, help="Per-sample pytest timeout in seconds")

    funnel_p = subparsers.add_parser("funnel", help="Compute error funnel from an existing trajectories.jsonl")
    funnel_p.add_argument("jsonl", type=Path, help="Path to trajectories.jsonl")
    funnel_p.add_argument("--out", type=Path, default=None, help="Optional destination funnel JSON path")

    args = parser.parse_args(argv)

    if args.self_check:
        run_self_check()
        return 0

    if args.command == "eval":
        task_list = _load_jsonl_dicts(args.tasks)
        tasks_by_id = {str(t["instance_id"]): t for t in task_list}
        sample_list = _load_jsonl_dicts(args.samples)
        _, funnel = evaluate_batch(
            tasks_by_id,
            sample_list,
            repos_root=args.repos_root,
            out_jsonl=args.out,
            funnel_out=args.funnel_out,
            timeout_seconds=args.timeout,
        )
        print(format_funnel_table(funnel))
        return 0

    if args.command == "funnel":
        funnel = compute_error_funnel(args.jsonl)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(funnel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(format_funnel_table(funnel))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
