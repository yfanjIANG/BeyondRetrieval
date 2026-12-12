"""Execution-Guided Harness-v2 agent engine and stdlib OpenAI-compatible client.

Provides zero-leakage rollout execution across three arms:
  - `baseline`: single-shot greedy generation (`n=1, max_attempts=1, temperature=0.0`)
  - `harness_v2_repair`: L1 ACI + L2 local regression self-repair loop (`max_attempts=3`)
  - `harness_v2_bon`: Best-of-N sampling (`n=4, temperature=0.6`) ranked by a deterministic
    execution verifier tuple without touching hidden `test_patch` or gold `patch`.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import difflib
import email.utils
import datetime
import http.client
import json
import os
from pathlib import Path
import py_compile
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from scripts.eval_harness import (
        _load_st_namespace,
        _prepare_isolated_git_clone,
        check_and_apply_patch,
        extract_patch_paths,
        is_protected_path,
        parse_to_patch,
        run_pytest,
    )
except ImportError:  # pragma: no cover
    from eval_harness import (  # type: ignore[no-redef]
        _load_st_namespace,
        _prepare_isolated_git_clone,
        check_and_apply_patch,
        extract_patch_paths,
        is_protected_path,
        parse_to_patch,
        run_pytest,
    )

SUPPORTED_ARMS: tuple[str, ...] = (
    "baseline",
    "harness_v2_repair",
    "harness_v2_bon",
)

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "baseline": {"n_samples": 1, "max_attempts": 1, "temperature": 0.0},
    "harness_v2_repair": {"n_samples": 1, "max_attempts": 3, "temperature": 0.0},
    "harness_v2_bon": {"n_samples": 4, "max_attempts": 1, "temperature": 0.6},
}

_FORBIDDEN_TASK_KEYS: frozenset[str] = frozenset({"patch", "test_patch"})
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_L2_NON_FAIL_STATUSES: frozenset[str] = frozenset({
    "passed",
    "no_matching_tests",
    "preexisting_base_failure",
})
_BASE_L2_CACHE_LOCK = threading.Lock()
_BASE_L2_CACHE: dict[tuple[str, str, str, tuple[str, ...]], int] = {}
_API_KEY_ENV_VARS: tuple[str, ...] = (
    "TOKENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPINFRA_API_KEY",
    "GEMINI_API_KEY",
)


class _HTTPStatusError(RuntimeError):
    """Internal HTTP status wrapper carrying status code and response body (never credentials)."""

    def __init__(self, status_code: int, endpoint: str, detail: str) -> None:
        super().__init__(f"HTTP {status_code} from {endpoint}: {detail}")
        self.status_code = int(status_code)
        self.endpoint = endpoint
        self.detail = detail


def assert_no_leakage(task_public: dict[str, Any]) -> None:
    """Reject any input dictionary carrying hidden grading (`test_patch`) or gold (`patch`) data."""
    if not isinstance(task_public, dict):
        raise TypeError(f"task_public must be a dict, got {type(task_public).__name__}")
    leaked = sorted(_FORBIDDEN_TASK_KEYS & set(task_public.keys()))
    if leaked:
        raise ValueError(
            f"Leakage guard triggered: task_public must not contain forbidden keys {leaked}"
        )


def build_initial_prompt(task_public: dict[str, Any]) -> str:
    """Return byte-identical `st_task.py` initial user prompt from `task_public`."""
    assert_no_leakage(task_public)
    existing_prompt = task_public.get("prompt")
    if isinstance(existing_prompt, str) and existing_prompt:
        return existing_prompt
    st = _load_st_namespace()
    problem = str(task_public.get("problem_statement") or "")
    context = list(task_public.get("context") or [])
    return str(st["st_prompt"](problem, context))


def resolve_chat_completions_url(base_url: str) -> str:
    """Resolve an OpenAI-compatible base URL into its exact `/chat/completions` endpoint."""
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith(("/v1", "/openai")):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


_normalize_chat_endpoint = resolve_chat_completions_url


def resolve_api_key(
    api_key: str | None = None,
    api_key_file: str | Path | None = None,
) -> str:
    """Resolve API key by priority: explicit `api_key` -> `api_key_file` -> env vars -> `""`."""
    if api_key is not None and api_key.strip():
        return api_key.strip()
    if api_key_file is not None and str(api_key_file).strip():
        key_path = Path(str(api_key_file).strip()).expanduser()
        return key_path.read_text(encoding="utf-8").strip()
    for env_name in _API_KEY_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if val and val != "EMPTY":
            return val
    return ""


def _parse_retry_after_seconds(headers: Any, *, cap_seconds: float = 60.0) -> float | None:
    """Parse `Retry-After` HTTP header (delta-seconds or HTTP-date), capped at `cap_seconds`."""
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    val = str(raw).strip()
    if not val:
        return None
    try:
        return min(cap_seconds, max(0.0, float(val)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        return min(cap_seconds, max(0.0, delta))
    except Exception:
        return None


class OpenAIChatClient:
    """Pure `urllib.request` OpenAI-compatible `/chat/completions` client for vLLM & hosted gateways."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
        max_retries: int = 5,
        min_interval_seconds: float = 0.0,
        backoff_base: float = 0.5,
    ) -> None:
        self.endpoint = resolve_chat_completions_url(base_url)
        self.api_key = api_key.strip() if api_key is not None else resolve_api_key()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.backoff_base = float(backoff_base)
        self._rate_lock = threading.Lock()
        self._next_allowed_ts = 0.0
        self._supports_seed = True
        self.n_fallback_triggered = False
        self.seed_stripped = False

    def _wait_for_rate_slot(self) -> None:
        """Thread-safe minimum dispatch interval enforcement."""
        if self.min_interval_seconds <= 0.0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait_sec = max(0.0, self._next_allowed_ts - now)
            self._next_allowed_ts = (now + wait_sec) + self.min_interval_seconds
        if wait_sec > 0.0:
            time.sleep(wait_sec)

    def chat_completions(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        n: int = 1,
        seed: int | None = 42,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Issue one `/chat/completions` call with throttling, `Retry-After`, and `seed` fallback."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "n": int(n),
        }
        use_seed = seed is not None and self._supports_seed
        if use_seed and seed is not None:
            payload["seed"] = int(seed)

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Gemma4-Eval-Harness/2.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        eff_timeout = float(timeout if timeout is not None else self.timeout)
        last_exc: Exception | None = None
        seed_retried = False

        attempt = 0
        while attempt <= self.max_retries:
            self._wait_for_rate_slot()
            body = json.dumps(payload).encode("utf-8")
            t0 = time.monotonic()
            req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            retry_after: float | None = None
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:  # noqa: S310
                    raw_bytes = resp.read()
                latency = round(time.monotonic() - t0, 4)
                parsed = json.loads(raw_bytes.decode("utf-8"))
                out = self._parse_response(parsed, latency)
                out["seed_stripped"] = self.seed_stripped
                return out
            except urllib.error.HTTPError as exc:
                last_exc = exc
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass

                # Hosted gateway fallback: strip unsupported `seed` parameter on 400/422
                if (
                    exc.code in (400, 422)
                    and "seed" in payload
                    and not seed_retried
                    and "seed" in err_body.lower()
                ):
                    payload.pop("seed", None)
                    self._supports_seed = False
                    self.seed_stripped = True
                    seed_retried = True
                    continue

                if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= self.max_retries:
                    raise _HTTPStatusError(
                        exc.code,
                        self.endpoint,
                        err_body or str(exc.reason),
                    ) from exc
                retry_after = _parse_retry_after_seconds(exc.headers, cap_seconds=60.0)
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                http.client.HTTPException,
                ConnectionError,
                OSError,
            ) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Request to {self.endpoint} failed after {attempt + 1} attempts: {exc}"
                    ) from exc

            if retry_after is not None:
                if retry_after > 0.0:
                    time.sleep(retry_after)
            elif self.backoff_base > 0.0:
                base_delay = min(60.0, self.backoff_base * (2**attempt))
                jitter = random.uniform(0.0, 0.25 * base_delay)
                time.sleep(min(60.0, base_delay + jitter))
            attempt += 1

        raise RuntimeError(f"Request to {self.endpoint} failed: {last_exc}")

    def sample_n(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        n: int,
        temperature: float,
        max_tokens: int,
        seed: int | None = 42,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Request `n` completions; auto-downgrade to `n=1` loop on `400`/`422` or single-choice return."""
        target_n = max(1, int(n))
        choices: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        latency_seconds = 0.0
        n_downgraded = False

        if target_n == 1:
            first = self.chat_completions(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                n=1,
                seed=seed,
                timeout=timeout,
            )
            choices = list(first["choices"])
            prompt_tokens = int(first["prompt_tokens"])
            completion_tokens = int(first["completion_tokens"])
            latency_seconds = float(first["latency_seconds"])
        else:
            try:
                first = self.chat_completions(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=target_n,
                    seed=seed,
                    timeout=timeout,
                )
                choices = list(first["choices"])
                prompt_tokens = int(first["prompt_tokens"])
                completion_tokens = int(first["completion_tokens"])
                latency_seconds = float(first["latency_seconds"])
                if len(choices) < target_n:
                    n_downgraded = True
                    self.n_fallback_triggered = True
            except _HTTPStatusError as exc:
                if exc.status_code not in (400, 422):
                    raise
                n_downgraded = True
                self.n_fallback_triggered = True

        call_idx = len(choices)
        while len(choices) < target_n:
            next_seed = (int(seed) + call_idx) if seed is not None else None
            extra = self.chat_completions(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                n=1,
                seed=next_seed,
                timeout=timeout,
            )
            if not extra["choices"]:
                break
            choices.extend(extra["choices"][: target_n - len(choices)])
            prompt_tokens += int(extra["prompt_tokens"])
            completion_tokens += int(extra["completion_tokens"])
            latency_seconds = round(latency_seconds + float(extra["latency_seconds"]), 4)
            call_idx += 1

        return {
            "choices": choices[:target_n],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_seconds": round(latency_seconds, 4),
            "n_fallback_triggered": n_downgraded or self.n_fallback_triggered,
            "seed_stripped": self.seed_stripped,
        }

    @staticmethod
    def _parse_response(data: dict[str, Any], latency_seconds: float) -> dict[str, Any]:
        raw_choices = data.get("choices") or []
        choices: list[dict[str, Any]] = []
        for idx, ch in enumerate(raw_choices):
            msg = ch.get("message") or {}
            content_val = msg.get("content")
            content_str = "" if content_val is None else str(content_val)
            reasoning_val = msg.get("reasoning_content")
            if not reasoning_val:
                alt_reasoning = msg.get("reasoning")
                if alt_reasoning is not None:
                    reasoning_val = alt_reasoning
            reasoning_str = "" if reasoning_val is None else str(reasoning_val)

            # Google AI Studio `/v1beta/openai` embeds Gemma 4 reasoning inline in `<thought>...</thought>`
            if not reasoning_str and content_str.lstrip().startswith("<thought>"):
                m_closed = re.match(
                    r"^\s*<thought>(.*?)</thought>\s*(.*)$",
                    content_str,
                    flags=re.DOTALL,
                )
                if m_closed:
                    reasoning_str = m_closed.group(1)
                    content_str = m_closed.group(2)
                else:
                    m_open = re.match(r"^\s*<thought>(.*)$", content_str, flags=re.DOTALL)
                    if m_open:
                        reasoning_str = m_open.group(1)
                        content_str = ""

            choices.append({
                "index": int(ch.get("index", idx)),
                "content": content_str,
                "reasoning_content": reasoning_str,
                "finish_reason": str(ch.get("finish_reason") or "stop"),
            })
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or 0)
        if total_tokens > prompt_tokens + completion_tokens:
            completion_tokens = total_tokens - prompt_tokens
        return {
            "choices": choices,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_seconds": latency_seconds,
        }


def _list_repo_files(repo_dir: Path) -> list[str]:
    """List repository-relative file paths tracked/present in `repo_dir` at `base_commit`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())
    files: list[str] = []
    for p in repo_dir.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        files.append(p.relative_to(repo_dir).as_posix())
    return sorted(files)


def discover_existing_tests(
    base_existing_files: Sequence[str],
    modified_source_files: Sequence[str],
    *,
    max_files: int = 3,
) -> list[str]:
    """Match pre-existing `base_commit` test files by modified source file stems (zero leakage)."""
    stems: list[tuple[str, str]] = []
    for src_path in modified_source_files:
        raw_stem = Path(src_path).stem
        if not raw_stem or raw_stem == "__init__":
            continue
        clean_stem = raw_stem.lstrip("_") or raw_stem
        pair = (raw_stem.lower(), clean_stem.lower())
        if pair not in stems:
            stems.append(pair)

    if not stems:
        return []

    candidate_tests: list[str] = []
    for rel in base_existing_files:
        p = Path(rel)
        name = p.name
        if not name.endswith(".py") or name == "conftest.py" or name.startswith("__"):
            continue
        is_std_test_name = name.startswith("test_") or name.endswith(("_test.py", "_tests.py"))
        if is_std_test_name:
            candidate_tests.append(rel)

    matched: list[tuple[tuple[int, int, str], str]] = []
    seen: set[str] = set()
    for rel in candidate_tests:
        p = Path(rel)
        test_stem_lower = p.stem.lower()
        exact_rank: int | None = None
        for raw_s, clean_s in stems:
            if p.name.lower() in (
                f"test_{clean_s}.py",
                f"{clean_s}_test.py",
                f"test_{raw_s}.py",
                f"{raw_s}_test.py",
            ):
                exact_rank = 0
                break
            if clean_s in test_stem_lower or raw_s in test_stem_lower:
                exact_rank = 1 if exact_rank is None else min(exact_rank, 1)
        if exact_rank is not None and rel not in seen:
            seen.add(rel)
            matched.append(((exact_rank, len(p.parts), rel), rel))

    matched.sort(key=lambda item: item[0])
    return [rel for _, rel in matched[: max(1, int(max_files))]]


def _module_name_for_path(repo_dir: Path, rel_path: str) -> str | None:
    """Convert a repo-relative `.py` file into an importable dotted module name when valid."""
    norm = rel_path.strip().lstrip("/")
    if (repo_dir / "src").is_dir() and norm.startswith("src/"):
        norm = norm[len("src/") :]
    if not norm.endswith(".py"):
        return None
    stem_path = norm[:-3]
    if stem_path.endswith("/__init__"):
        stem_path = stem_path[: -len("/__init__")]
    elif stem_path == "__init__":
        return None
    parts = [seg for seg in stem_path.split("/") if seg]
    if not parts or not all(seg.isidentifier() for seg in parts):
        return None
    return ".".join(parts)


def _check_syntax_and_imports(
    work_repo: Path,
    modified_py_files: Sequence[str],
    *,
    timeout_seconds: float = 10.0,
) -> tuple[bool, str, str]:
    """Run `ast.parse` + `py_compile` + isolated 10s subprocess import precheck."""
    abs_targets: list[tuple[str, Path]] = []
    for rel in modified_py_files:
        target = work_repo / rel
        if target.is_file() and rel.endswith(".py"):
            abs_targets.append((rel, target))

    if not abs_targets:
        return True, "none", ""

    # 1. In-process AST + bytecode compile check
    for rel, target in abs_targets:
        try:
            source = target.read_bytes().decode("utf-8", errors="replace")
            ast.parse(source, filename=rel)
            with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tmp_pyc:
                py_compile.compile(str(target), cfile=tmp_pyc.name, doraise=True)
        except (SyntaxError, py_compile.PyCompileError) as exc:
            return False, "syntax_parse_fail", f"Syntax check failed in {rel}: {exc}"

    # 2. Subprocess import check (10s timeout, PYTHONPATH=<tmp_repo/src>:<tmp_repo>)
    mod_specs: list[dict[str, str]] = []
    for rel, target in abs_targets:
        dotted = _module_name_for_path(work_repo, rel)
        mod_specs.append({
            "rel": rel,
            "abs": str(target),
            "dotted": dotted or "",
        })

    runner_code = (
        "import importlib, importlib.util, json, sys\n"
        "specs = json.loads(sys.argv[1])\n"
        "for item in specs:\n"
        "    if item['dotted']:\n"
        "        importlib.import_module(item['dotted'])\n"
        "    else:\n"
        "        sp = importlib.util.spec_from_file_location('_precheck_mod', item['abs'])\n"
        "        mod = importlib.util.module_from_spec(sp)\n"
        "        sp.loader.exec_module(mod)\n"
    )

    py_paths = [str(work_repo)]
    if (work_repo / "src").is_dir():
        py_paths.insert(0, str(work_repo / "src"))
    existing_py = os.environ.get("PYTHONPATH", "")
    if existing_py:
        py_paths.append(existing_py)

    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(py_paths),
    })

    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner_code, json.dumps(mod_specs)],
            cwd=str(work_repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
        return (
            False,
            "pytest_exit4_import_error",
            f"Import precheck timed out after {timeout_seconds}s.\n{partial}".strip(),
        )

    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        subtype = (
            "syntax_parse_fail"
            if any(k in detail for k in ("SyntaxError:", "IndentationError:", "TabError:"))
            else "pytest_exit4_import_error"
        )
        return False, subtype, f"Subprocess import precheck failed (exit={proc.returncode}):\n{detail}"

    return True, "none", ""


def count_patch_changed_lines(patch_text: str) -> int:
    """Count added and removed lines inside unified diff hunks (excluding `+++`/`---` headers)."""
    changed = 0
    for line in (patch_text or "").splitlines():
        if line.startswith(("+++ ", "--- ")):
            continue
        if line.startswith(("+", "-")):
            changed += 1
    return changed


def compute_verifier_tuple(precheck: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    """Deterministic Best-of-N / cross-turn ranking key (higher is better):
    `(parse_ok, apply_ok, syntax_import_ok, l2_passed_not_failed, -l2_failed_flag, -changed_lines)`
    """
    parse_ok = int(bool(precheck.get("parse_ok")))
    apply_ok = int(bool(precheck.get("apply_ok")))
    syntax_import_ok = int(bool(precheck.get("syntax_import_ok")))
    l2_status = str(precheck.get("l2_status") or "skipped")
    l2_failed_flag = 1 if l2_status == "failed" else 0
    l2_passed_not_failed = 1 if (syntax_import_ok and l2_status in _L2_NON_FAIL_STATUSES) else 0
    changed_lines = int(precheck.get("changed_lines", 0))
    return (
        parse_ok,
        apply_ok,
        syntax_import_ok,
        l2_passed_not_failed,
        -l2_failed_flag,
        -changed_lines,
    )


def _extract_valid_context_paths(
    work_repo: Path,
    context: Sequence[dict[str, Any]] | None,
    base_existing_files: Sequence[str] = (),
) -> list[str]:
    """Return valid repository file paths from task `context` (or fallback repo `.py` files)."""
    valid: list[str] = []
    for entry in context or []:
        p = str(entry.get("file") or "").strip()
        if p and p not in valid and ((work_repo / p).is_file() or entry.get("mode") == "new"):
            valid.append(p)
    if not valid:
        for entry in context or []:
            p = str(entry.get("file") or "").strip()
            if p and p not in valid:
                valid.append(p)
    if not valid and base_existing_files:
        for rel in base_existing_files:
            if rel.endswith(".py") and not is_protected_path(rel):
                valid.append(rel)
                if len(valid) >= 12:
                    break
    return valid


def _check_clean_base_l2_returncode(
    base_repo_dir: Path,
    base_commit: str | None,
    instance_id: str,
    matched_tests: Sequence[str],
    *,
    timeout_seconds: float = 20.0,
) -> int:
    """Lazy differential L2 check: run `matched_tests` on unpatched `base_commit` once (cached)."""
    cache_key = (
        str(Path(base_repo_dir).resolve()),
        str(base_commit or ""),
        str(instance_id or ""),
        tuple(matched_tests),
    )
    with _BASE_L2_CACHE_LOCK:
        cached_rc = _BASE_L2_CACHE.get(cache_key)
    if cached_rc is not None:
        return cached_rc

    with tempfile.TemporaryDirectory(prefix="agent_v2_clean_l2_") as clean_tmp:
        clean_repo = Path(clean_tmp) / "repo"
        _prepare_isolated_git_clone(Path(base_repo_dir), clean_repo, base_commit)
        base_res = run_pytest(
            clean_repo,
            test_files=matched_tests,
            timeout_seconds=timeout_seconds,
        )
        rc = int(base_res["pytest_returncode"])

    with _BASE_L2_CACHE_LOCK:
        _BASE_L2_CACHE[cache_key] = rc
    return rc


def _build_search_context_snippet(
    work_repo: Path,
    raw_output: str,
    error_detail: str,
    context: Sequence[dict[str, Any]] | None = None,
    *,
    base_existing_files: Sequence[str] = (),
    window: int = 12,
    max_snippet_lines: int = 45,
) -> str:
    """Extract numbered target-file lines around a failed/ambiguous SEARCH block (or valid paths)."""
    st = _load_st_namespace()
    known = {e["file"] for e in context} if context else None
    edits: list[tuple[str, str, str]] = []
    try:
        edits = list(st["st_parse_edits"](raw_output, known))
    except Exception:
        try:
            edits = list(st["st_parse_edits"](raw_output, None))
        except Exception:
            edits = []

    m_path = re.search(r"SEARCH found \d+ times in (\S+)", error_detail)
    if not m_path:
        m_path = re.search(r"^(\S+) does not exist on base commit", error_detail)
    err_path = m_path.group(1) if m_path else (edits[0][0] if edits else "")
    if not err_path:
        return ""

    file_text: str | None = None
    target_file = work_repo / err_path
    if target_file.is_file():
        file_text = target_file.read_bytes().decode("utf-8", errors="replace")
    elif context:
        for entry in context:
            if entry.get("file") == err_path and isinstance(entry.get("base"), str):
                file_text = entry["base"]
                break

    if not file_text:
        valid_paths = _extract_valid_context_paths(work_repo, context, base_existing_files)
        msg = f"Target file `{err_path}` does not exist in the repository on base_commit."
        if valid_paths:
            formatted_paths = ", ".join(f"`{p}`" for p in valid_paths)
            msg += (
                f"\nValid repository file paths in this task context: {formatted_paths}\n"
                "Use one of these exact file paths on the line immediately above `<<<<<<< SEARCH`."
            )
        return msg

    file_lines = file_text.splitlines()
    if not file_lines:
        return f"Target file `{err_path}` is empty on base_commit."

    failing_search = ""
    for p, search, _ in edits:
        if p == err_path and len(st["st_find"](file_text, search)) != 1:
            failing_search = search
            break
    if not failing_search and edits:
        failing_search = edits[0][1]

    spans: list[tuple[int, int]] = []
    if failing_search:
        exact_hits = st["st_find"](file_text, failing_search)
        if exact_hits:
            search_line_count = max(1, len(failing_search.splitlines()))
            for offset in exact_hits[:3]:
                start_ln = file_text.count("\n", 0, offset) + 1
                spans.append((
                    max(1, start_ln - window),
                    min(len(file_lines), start_ln + search_line_count + window - 1),
                ))
        else:
            search_lines = [ln.strip() for ln in failing_search.splitlines() if ln.strip()]
            anchor = search_lines[0] if search_lines else ""
            best_idx = 0
            best_score = -1.0
            for idx, raw_ln in enumerate(file_lines):
                cand = raw_ln.strip()
                if not cand or not anchor:
                    continue
                score = difflib.SequenceMatcher(None, anchor, cand).ratio()
                if anchor in cand or cand in anchor:
                    score += 0.25
                if score > best_score:
                    best_score = score
                    best_idx = idx
            center = best_idx + 1
            spans.append((max(1, center - window), min(len(file_lines), center + window)))

    if not spans:
        spans.append((1, min(len(file_lines), max_snippet_lines)))

    rendered: list[str] = [f"Exact base_commit lines from `{err_path}` (with 1-based line numbers):"]
    budget = max_snippet_lines
    for lo, hi in spans:
        if budget <= 0:
            break
        if len(rendered) > 1:
            rendered.append("  ...")
        for ln_no in range(lo, hi + 1):
            if budget <= 0:
                break
            rendered.append(f"{ln_no:4d} | {file_lines[ln_no - 1]}")
            budget -= 1
    return "\n".join(rendered)


def truncate_lines(text: str, max_lines: int = 80) -> str:
    """Truncate diagnostic text to at most `max_lines` lines."""
    lines = (text or "").splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    half_head = max(1, (max_lines * 3) // 5)
    half_tail = max(1, max_lines - half_head - 1)
    omitted = len(lines) - half_head - half_tail
    return "\n".join([
        *lines[:half_head],
        f"... [{omitted} lines truncated] ...",
        *lines[-half_tail:],
    ])


def format_repair_feedback(precheck: dict[str, Any]) -> str:
    """Build compact multi-turn repair user prompt (error_subtype + <=80 error lines + guidance)."""
    subtype = str(precheck.get("error_subtype") or "unknown_error")
    err_lines = truncate_lines(str(precheck.get("error_detail") or ""), max_lines=80)
    parts = [
        f"Pre-check failed (`error_subtype={subtype}`). Your previous edit was NOT applied.",
    ]
    if subtype == "truncated":
        parts.append(
            "Your previous response exceeded the output token limit (`max_tokens`) because the "
            "`<thought>` reasoning chain was too long and got truncated before completing the patch. "
            "Drastically compress your `<thought>` reasoning process and output the complete "
            "`SEARCH/REPLACE` patch as concisely and directly as possible."
        )
    if err_lines.strip():
        parts.append(f"Error details:\n```\n{err_lines}\n```")
    snippet = str(precheck.get("context_snippet") or "").strip()
    if snippet:
        parts.append(snippet)
    parts.append(
        "Provide a complete, corrected set of SEARCH/REPLACE edits against the ORIGINAL base_commit "
        "files shown in the first message. Copy exact lines and indentation for every SEARCH block."
    )
    return "\n\n".join(parts)


def run_l1_l2_precheck(
    task_public: dict[str, Any],
    raw_output: str,
    *,
    base_repo_dir: str | Path,
    finish_reason: str = "stop",
    import_timeout_seconds: float = 10.0,
    l2_timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Execute L1 deterministic ACI precheck + L2 zero-leakage existing-test regression."""
    assert_no_leakage(task_public)

    with tempfile.TemporaryDirectory(prefix="agent_v2_precheck_") as tmp_dir:
        work_repo = Path(tmp_dir) / "repo"
        _prepare_isolated_git_clone(
            Path(base_repo_dir),
            work_repo,
            task_public.get("base_commit"),
        )
        base_existing_files = _list_repo_files(work_repo)

        parsed = parse_to_patch(
            raw_output,
            repo_dir=work_repo,
            context=task_public.get("context"),
            finish_reason=finish_reason,
        )

        # L1.1a: Parse failure — first check if a misspelled non-existent file path was rejected by `known`
        if (
            parsed["early_stage"] == "parse_fail"
            and parsed["early_subtype"] == "syntax_parse_fail"
            and "has no file path" in str(parsed.get("parse_error") or "")
            and task_public.get("context")
        ):
            st = _load_st_namespace()
            try:
                loose_edits = list(st["st_parse_edits"](raw_output, None))
            except Exception:
                loose_edits = []
            missing_paths = [
                p for p, _, _ in loose_edits if not (work_repo / p).is_file()
            ]
            if missing_paths:
                bad_p = missing_paths[0]
                detail = f"{bad_p} does not exist on base commit (cannot match non-empty SEARCH)"
                snippet = _build_search_context_snippet(
                    work_repo,
                    raw_output,
                    detail,
                    task_public.get("context"),
                    base_existing_files=base_existing_files,
                )
                res_bad_path: dict[str, Any] = {
                    "parse_ok": True,
                    "apply_ok": False,
                    "syntax_import_ok": False,
                    "l1_passed": False,
                    "l2_status": "skipped",
                    "l2_matched_tests": [],
                    "l2_returncode": None,
                    "l2_output": "",
                    "error_subtype": "search_not_found",
                    "error_detail": detail,
                    "context_snippet": snippet,
                    "parsed_patch": "",
                    "dropped_files": list(parsed["dropped_files"]),
                    "changed_lines": 0,
                }
                res_bad_path["verifier_tuple"] = list(compute_verifier_tuple(res_bad_path))
                return res_bad_path

        # L1.1a: Parse failure (`truncated`, `syntax_parse_fail`, `empty_patch`, `protected_files_only`)
        if parsed["early_stage"] == "parse_fail":
            res: dict[str, Any] = {
                "parse_ok": False,
                "apply_ok": False,
                "syntax_import_ok": False,
                "l1_passed": False,
                "l2_status": "skipped",
                "l2_matched_tests": [],
                "l2_returncode": None,
                "l2_output": "",
                "error_subtype": str(parsed["early_subtype"] or "syntax_parse_fail"),
                "error_detail": str(parsed["parse_error"] or f"Parse failed: {parsed['early_subtype']}"),
                "context_snippet": "",
                "parsed_patch": "",
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": 0,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        # L1.1b: SEARCH resolution failure (`search_not_found` / `search_ambiguous`)
        if parsed["early_stage"] == "apply_fail":
            subtype = str(parsed["early_subtype"] or "search_not_found")
            detail = str(parsed["early_apply_stderr"] or "SEARCH block did not match uniquely")
            snippet = ""
            if subtype in ("search_not_found", "search_ambiguous"):
                snippet = _build_search_context_snippet(
                    work_repo,
                    raw_output,
                    detail,
                    task_public.get("context"),
                    base_existing_files=base_existing_files,
                )
            res = {
                "parse_ok": True,
                "apply_ok": False,
                "syntax_import_ok": False,
                "l1_passed": False,
                "l2_status": "skipped",
                "l2_matched_tests": [],
                "l2_returncode": None,
                "l2_output": "",
                "error_subtype": subtype,
                "error_detail": detail,
                "context_snippet": snippet,
                "parsed_patch": "",
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": 0,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        patch_text = str(parsed["parsed_patch"])
        changed_lines = count_patch_changed_lines(patch_text)

        # L1.2: `git apply --check` + `git apply`
        apply_res = check_and_apply_patch(work_repo, patch_text)
        if apply_res["git_apply_status"] != "applied":
            res = {
                "parse_ok": True,
                "apply_ok": False,
                "syntax_import_ok": False,
                "l1_passed": False,
                "l2_status": "skipped",
                "l2_matched_tests": [],
                "l2_returncode": None,
                "l2_output": "",
                "error_subtype": "git_apply_conflict",
                "error_detail": str(apply_res["git_apply_stderr"] or "git apply failed"),
                "context_snippet": "",
                "parsed_patch": patch_text,
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": changed_lines,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        # L1.3: Syntax (`ast.parse` / `py_compile`) + 10s subprocess import precheck
        modified_paths = [
            p for p in extract_patch_paths(patch_text) if not is_protected_path(p)
        ]
        modified_py = [p for p in modified_paths if p.endswith(".py")]
        syn_ok, syn_subtype, syn_err = _check_syntax_and_imports(
            work_repo,
            modified_py,
            timeout_seconds=import_timeout_seconds,
        )
        if not syn_ok:
            res = {
                "parse_ok": True,
                "apply_ok": True,
                "syntax_import_ok": False,
                "l1_passed": False,
                "l2_status": "skipped",
                "l2_matched_tests": [],
                "l2_returncode": None,
                "l2_output": "",
                "error_subtype": syn_subtype,
                "error_detail": syn_err,
                "context_snippet": "",
                "parsed_patch": patch_text,
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": changed_lines,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        # L2: Zero-leakage local regression on existing `base_commit` test files (<=3 files, 20s)
        matched_tests = discover_existing_tests(base_existing_files, modified_paths, max_files=3)
        if not matched_tests:
            res = {
                "parse_ok": True,
                "apply_ok": True,
                "syntax_import_ok": True,
                "l1_passed": True,
                "l2_status": "no_matching_tests",
                "l2_matched_tests": [],
                "l2_returncode": None,
                "l2_output": "",
                "error_subtype": "none",
                "error_detail": "",
                "context_snippet": "",
                "parsed_patch": patch_text,
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": changed_lines,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        py_res = run_pytest(
            work_repo,
            test_files=matched_tests,
            timeout_seconds=l2_timeout_seconds,
        )
        if py_res["pytest_returncode"] == 0:
            res = {
                "parse_ok": True,
                "apply_ok": True,
                "syntax_import_ok": True,
                "l1_passed": True,
                "l2_status": "passed",
                "l2_matched_tests": matched_tests,
                "l2_returncode": 0,
                "l2_output": str(py_res["pytest_stdout_stderr"]),
                "error_subtype": "none",
                "error_detail": "",
                "context_snippet": "",
                "parsed_patch": patch_text,
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": changed_lines,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        # Post-patch L2 failed -> lazy differential check on unpatched `base_commit`
        base_rc = _check_clean_base_l2_returncode(
            Path(base_repo_dir),
            task_public.get("base_commit"),
            str(task_public.get("instance_id") or ""),
            matched_tests,
            timeout_seconds=l2_timeout_seconds,
        )
        if base_rc != 0:
            res = {
                "parse_ok": True,
                "apply_ok": True,
                "syntax_import_ok": True,
                "l1_passed": True,
                "l2_status": "preexisting_base_failure",
                "l2_matched_tests": matched_tests,
                "l2_returncode": int(py_res["pytest_returncode"]),
                "base_l2_returncode": int(base_rc),
                "l2_output": str(py_res["pytest_stdout_stderr"]),
                "error_subtype": "none",
                "error_detail": "",
                "context_snippet": "",
                "parsed_patch": patch_text,
                "dropped_files": list(parsed["dropped_files"]),
                "changed_lines": changed_lines,
            }
            res["verifier_tuple"] = list(compute_verifier_tuple(res))
            return res

        res = {
            "parse_ok": True,
            "apply_ok": True,
            "syntax_import_ok": True,
            "l1_passed": True,
            "l2_status": "failed",
            "l2_matched_tests": matched_tests,
            "l2_returncode": int(py_res["pytest_returncode"]),
            "base_l2_returncode": 0,
            "l2_output": str(py_res["pytest_stdout_stderr"]),
            "error_subtype": str(py_res["error_subtype"] or "pytest_assert_fail"),
            "error_detail": str(py_res["pytest_stdout_stderr"]),
            "context_snippet": "",
            "parsed_patch": patch_text,
            "dropped_files": list(parsed["dropped_files"]),
            "changed_lines": changed_lines,
        }
        res["verifier_tuple"] = list(compute_verifier_tuple(res))
        return res


def run_agent(
    task_public: dict[str, Any],
    *,
    arm: str,
    client: OpenAIChatClient,
    model: str,
    base_repo_dir: str | Path,
    max_attempts: int | None = None,
    n_samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    seed: int | None = 42,
    import_timeout_seconds: float = 10.0,
    l2_timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Unified execution driver for `baseline`, `harness_v2_repair`, and `harness_v2_bon`."""
    assert_no_leakage(task_public)
    if arm not in MODE_DEFAULTS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {SUPPORTED_ARMS}")

    defaults = MODE_DEFAULTS[arm]
    eff_n = int(n_samples if n_samples is not None else defaults["n_samples"])
    eff_attempts = int(max_attempts if max_attempts is not None else defaults["max_attempts"])
    eff_temp = float(temperature if temperature is not None else defaults["temperature"])

    initial_prompt = build_initial_prompt(task_public)
    instance_id = str(task_public["instance_id"])

    # Mode 1: Single-shot baseline (no L1/L2 precheck or repair)
    if arm == "baseline":
        try:
            resp = client.chat_completions(
                model=model,
                messages=[{"role": "user", "content": initial_prompt}],
                temperature=eff_temp,
                max_tokens=max_tokens,
                n=1,
                seed=seed,
            )
        except Exception as exc:
            return {
                "instance_id": instance_id,
                "arm": arm,
                "model_id": model,
                "prompt": initial_prompt,
                "raw_output": "",
                "reasoning_content": "",
                "parsed_patch": "",
                "finish_reason": "error",
                "attempt_count": 1,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_seconds": 0.0,
                "request_error": str(exc),
                "repair_trace": [],
                "candidates": [],
            }

        ch = resp["choices"][0] if resp["choices"] else {
            "content": "",
            "reasoning_content": "",
            "finish_reason": "stop",
        }
        return {
            "instance_id": instance_id,
            "arm": arm,
            "model_id": model,
            "prompt": initial_prompt,
            "raw_output": ch["content"],
            "reasoning_content": ch["reasoning_content"],
            "parsed_patch": "",
            "finish_reason": ch["finish_reason"],
            "attempt_count": 1,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_seconds": resp["latency_seconds"],
            "request_error": "",
            "repair_trace": [
                {
                    "attempt": 1,
                    "content": ch["content"],
                    "reasoning_content": ch["reasoning_content"],
                    "finish_reason": ch["finish_reason"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "latency_seconds": resp["latency_seconds"],
                }
            ],
            "candidates": [],
        }

    # Mode 2: Multi-turn execution-guided self-repair (`harness_v2_repair`)
    if arm == "harness_v2_repair":
        messages: list[dict[str, str]] = [{"role": "user", "content": initial_prompt}]
        repair_trace: list[dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency = 0.0
        last_choice: dict[str, Any] | None = None
        best_candidate: dict[str, Any] | None = None

        for attempt_idx in range(1, max(1, eff_attempts) + 1):
            try:
                resp = client.chat_completions(
                    model=model,
                    messages=messages,
                    temperature=eff_temp,
                    max_tokens=max_tokens,
                    n=1,
                    seed=seed,
                )
            except Exception as exc:
                if last_choice is None:
                    return {
                        "instance_id": instance_id,
                        "arm": arm,
                        "model_id": model,
                        "prompt": initial_prompt,
                        "raw_output": "",
                        "reasoning_content": "",
                        "parsed_patch": "",
                        "finish_reason": "error",
                        "attempt_count": attempt_idx,
                        "selected_attempt": attempt_idx,
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "latency_seconds": round(total_latency, 4),
                        "request_error": str(exc),
                        "repair_trace": repair_trace,
                        "candidates": [],
                    }
                break

            total_prompt_tokens += int(resp["prompt_tokens"])
            total_completion_tokens += int(resp["completion_tokens"])
            total_latency += float(resp["latency_seconds"])

            ch = resp["choices"][0] if resp["choices"] else {
                "content": "",
                "reasoning_content": "",
                "finish_reason": "stop",
            }
            last_choice = ch

            precheck = run_l1_l2_precheck(
                task_public,
                ch["content"],
                base_repo_dir=base_repo_dir,
                finish_reason=ch["finish_reason"],
                import_timeout_seconds=import_timeout_seconds,
                l2_timeout_seconds=l2_timeout_seconds,
            )
            cur_v_tuple = compute_verifier_tuple(precheck)
            if best_candidate is None or cur_v_tuple > best_candidate["verifier_tuple"]:
                best_candidate = {
                    "attempt": attempt_idx,
                    "choice": ch,
                    "precheck": precheck,
                    "verifier_tuple": cur_v_tuple,
                }

            passed_gate = bool(
                precheck["l1_passed"] and precheck["l2_status"] in _L2_NON_FAIL_STATUSES
            )
            feedback = "" if passed_gate or attempt_idx >= eff_attempts else format_repair_feedback(precheck)

            repair_trace.append({
                "attempt": attempt_idx,
                "content": ch["content"],
                "reasoning_content": ch["reasoning_content"],
                "finish_reason": ch["finish_reason"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "latency_seconds": resp["latency_seconds"],
                "precheck": precheck,
                "verifier_tuple": list(cur_v_tuple),
                "feedback": feedback,
            })

            if passed_gate or attempt_idx >= eff_attempts:
                break

            # Gemma 4 multi-turn protocol: strip `reasoning_content` from historical assistant turns!
            messages.append({"role": "assistant", "content": ch["content"]})
            messages.append({"role": "user", "content": feedback})

        assert best_candidate is not None
        selected_attempt = int(best_candidate["attempt"])
        win_choice = best_candidate["choice"]
        win_precheck = best_candidate["precheck"]
        for step in repair_trace:
            step["selected_attempt"] = selected_attempt
            step["selected_for_submission"] = bool(step["attempt"] == selected_attempt)

        return {
            "instance_id": instance_id,
            "arm": arm,
            "model_id": model,
            "prompt": initial_prompt,
            "raw_output": win_choice["content"],
            "reasoning_content": win_choice["reasoning_content"],
            "parsed_patch": str(win_precheck["parsed_patch"]),
            "finish_reason": win_choice["finish_reason"],
            "attempt_count": len(repair_trace),
            "selected_attempt": selected_attempt,
            "selected_candidate_index": selected_attempt - 1,
            "selected_verifier_tuple": list(best_candidate["verifier_tuple"]),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "latency_seconds": round(total_latency, 4),
            "request_error": "",
            "repair_trace": repair_trace,
            "candidates": [],
        }

    # Mode 3: Best-of-N (`harness_v2_bon`) with deterministic Verifier ranking
    try:
        resp = client.sample_n(
            model=model,
            messages=[{"role": "user", "content": initial_prompt}],
            n=eff_n,
            temperature=eff_temp,
            max_tokens=max_tokens,
            seed=seed,
        )
    except Exception as exc:
        return {
            "instance_id": instance_id,
            "arm": arm,
            "model_id": model,
            "prompt": initial_prompt,
            "raw_output": "",
            "reasoning_content": "",
            "parsed_patch": "",
            "finish_reason": "error",
            "attempt_count": 1,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_seconds": 0.0,
            "request_error": str(exc),
            "repair_trace": [],
            "candidates": [],
        }

    candidates: list[dict[str, Any]] = []
    for idx, ch in enumerate(resp["choices"]):
        precheck = run_l1_l2_precheck(
            task_public,
            ch["content"],
            base_repo_dir=base_repo_dir,
            finish_reason=ch["finish_reason"],
            import_timeout_seconds=import_timeout_seconds,
            l2_timeout_seconds=l2_timeout_seconds,
        )
        v_tuple = compute_verifier_tuple(precheck)
        candidates.append({
            "candidate_index": idx,
            "raw_output": ch["content"],
            "reasoning_content": ch["reasoning_content"],
            "finish_reason": ch["finish_reason"],
            "parsed_patch": str(precheck["parsed_patch"]),
            "precheck": precheck,
            "verifier_tuple": list(v_tuple),
        })

    if not candidates:
        return {
            "instance_id": instance_id,
            "arm": arm,
            "model_id": model,
            "prompt": initial_prompt,
            "raw_output": "",
            "reasoning_content": "",
            "parsed_patch": "",
            "finish_reason": "stop",
            "attempt_count": 1,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_seconds": resp["latency_seconds"],
            "request_error": "",
            "repair_trace": [],
            "candidates": [],
        }

    # Rank descending by verifier_tuple; break ties deterministically by earliest candidate_index
    ranked = sorted(
        candidates,
        key=lambda c: (tuple(c["verifier_tuple"]), -int(c["candidate_index"])),
        reverse=True,
    )
    winner = ranked[0]

    return {
        "instance_id": instance_id,
        "arm": arm,
        "model_id": model,
        "prompt": initial_prompt,
        "raw_output": winner["raw_output"],
        "reasoning_content": winner["reasoning_content"],
        "parsed_patch": winner["parsed_patch"],
        "finish_reason": winner["finish_reason"],
        "attempt_count": len(candidates),
        "selected_candidate_index": int(winner["candidate_index"]),
        "selected_verifier_tuple": list(winner["verifier_tuple"]),
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "latency_seconds": resp["latency_seconds"],
        "request_error": "",
        "repair_trace": [],
        "candidates": candidates,
    }
