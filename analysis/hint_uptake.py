"""D24 hint uptake: did A27's final patch use the oracle localization hint, and did using it resolve the task?

For each of the 32 tasks and each arm (A18 without the hint, A27 with it), the final patch is compared with
the hint's entries (`d24_hints.json`: reference-fix source files and the innermost def/class containing each
changed region). Two levels:

- file uptake: the patch changes at least one hinted file;
- scope uptake: some changed region of a hinted file lies in a hinted scope (a patch editing more than
  20 scopes of one file is a module rewrite and counted apart). Scopes are computed exactly as
  the hint was (`scripts/oracle_hint.py`, loaded by path): changed base lines from the patch, innermost
  def/class on the base file. When a complete `read_file` result of the file (not truncated, lines 1..total)
  precedes any edit to it in either arm's trace (both arms start from the same base commit), scopes come from
  `ast`, as for the hint. Otherwise (most reads are truncated) the base lines seen before any edit, from both
  arms' reads and from the context and removed lines of both patches, are stitched by line number, and the
  innermost def/class is found by indentation, walking up from the changed line; a gap in the known lines
  makes that region "unknown". The indentation method is checked against `ast` on every complete read.

Also reported: the paired A18 -> A27 transitions between these categories with both arms' outcomes; whether
an in-scope patch edits every hinted scope; and, for A27's in-scope failures, the grading status and whether the
agent's own commands showed a SyntaxError before submission (`analysis/e4b_table_metrics.py` `trace_facts`); and,
for those that edit every hinted scope, how the graded tests failed: the test module did not import (pytest exit
code 2 or 4), only assertions failed (the exceptions on pytest's `E` lines are AssertionError or bare asserts), or
another exception was raised.

Usage (from the repository root):
    python3 -I analysis/hint_uptake.py runs/d24/bundle scripts/oracle_hint.py results/hint_uptake.json \\
        analysis/e4b_table_metrics.py
"""

import collections
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EDIT_TOOLS = ("edit_file", "write_file")
HEADER = re.compile(r"^(\s*)(?:async\s+def|def|class)\s+(\w+)")
REWRITE_SCOPES = 20  # a patch that edits more scopes than this in one file rewrites the module; not "uptake"
SKIP = ("#", ")", "]", "}", "@", '"""', "'''")  # comments, closing brackets, decorators, string delimiters


def load_hint_module(path: Path):
    """The hint cell (standard library only at import time), loaded by path."""
    spec = importlib.util.spec_from_file_location("oracle_hint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reads_before_edit(trace: Path) -> Tuple[Dict[str, str], Dict[str, Dict[int, str]]]:
    """({path: complete base text}, {path: {line number: base text}}) from read_file results made before the
    first edit of that path in one trace."""
    texts: Dict[str, str] = {}
    known: Dict[str, Dict[int, str]] = {}
    if not trace.is_file():
        return texts, known
    edited = set()
    for step in json.loads(trace.read_text())["steps"]:
        calls = step.get("tool_calls") or []
        for call in calls:
            path = (call.get("arguments") or {}).get("filepath")
            if call["function_name"] in EDIT_TOOLS and path:
                edited.add(path)
        if not calls or calls[0]["function_name"] != "read_file":
            continue
        path = (calls[0].get("arguments") or {}).get("filepath")
        try:
            body = json.loads((step.get("observation") or {}).get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not path or path in edited or body.get("status") != "ok" or "content" not in body:
            continue
        start = body.get("start_line") or 1
        for i, line in enumerate(body["content"].split("\n")[: (body.get("end_line") or 10**9) - start + 1]):
            known.setdefault(path, {})[start + i] = line
        if not body.get("is_truncated") and start == 1 and body.get("end_line") == body.get("total_lines"):
            texts.setdefault(path, body["content"])
    return texts, known


def patch_base_lines(patch: str) -> Dict[str, Dict[int, str]]:
    """{path: {base line: text}} from the context and removed lines of a unified diff."""
    out: Dict[str, Dict[int, str]] = {}
    path, old, in_hunk = None, 0, False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            path, in_hunk = None, False
        elif not in_hunk and line.startswith("--- "):
            src = line[4:].strip()
            path = None if src == "/dev/null" else (src[2:] if src.startswith("a/") else src)
        elif line.startswith("@@") and path:
            m = re.match(r"@@ -(\d+)", line)
            old, in_hunk = int(m.group(1)), True
        elif in_hunk and path and not line.startswith(("+", "\\")):
            out.setdefault(path, {})[old] = line[1:] if line[:1] in ("-", " ") else line
            old += 1
    return out


def _walk_up(known: Dict[int, str], line: int, level: int, names: List[str]) -> Optional[str]:
    """Collect enclosing def/class names above a line whose block indentation is `level`."""
    for i in range(line - 1, 0, -1):
        if i not in known:
            return None
        cur = known[i]
        stripped = cur.strip()
        if not stripped or stripped.startswith(SKIP):
            continue
        ind = len(cur) - len(cur.lstrip())
        if ind >= level:
            continue
        match = HEADER.match(cur)
        if match:
            names.insert(0, match.group(2))
        level = ind
        if ind == 0:
            break
    return ".".join(names) if names else "module level"


def _code_scope(known: Dict[int, str], line: int) -> Optional[str]:
    """Scope of a non-blank line: a def/class line (or its decorator) belongs to that def/class, as in `ast`."""
    text = known[line]
    if text.strip().startswith("@"):
        for j in range(line + 1, line + 50):
            if j not in known:
                return None
            if HEADER.match(known[j]):
                return _code_scope(known, j)
            if not known[j].strip().startswith("@") and known[j].strip():
                break
    match = HEADER.match(text)
    level = len(text) - len(text.lstrip())
    return _walk_up(known, line, level, [match.group(2)] if match else [])


def indent_scope(known: Dict[int, str], line: int) -> Optional[str]:
    """Innermost def/class containing a base line by indentation over known lines; None at a gap. A blank line
    takes the common enclosing scope of the nearest code lines above and below (so blank lines between two
    methods belong to the class, as `ast` end lines imply)."""
    if line not in known:
        return None
    if known[line].strip():
        return _code_scope(known, line)
    above = next((i for i in range(line - 1, 0, -1) if i not in known or known[i].strip()), None)
    below = next((i for i in range(line + 1, line + 200) if i not in known or known[i].strip()), None)
    scopes = [_code_scope(known, i) if i in known else None for i in (above, below) if i is not None]
    if not scopes or None in scopes:
        return None
    parts = [[] if sc == "module level" else sc.split(".") for sc in scopes]
    common = []
    for names in zip(*parts):
        if len(set(names)) > 1:
            break
        common.append(names[0])
    return ".".join(common) if common else "module level"


def patch_of(report: Path) -> str:
    """The agent's final patch from a per-task report."""
    return json.loads(report.read_text()).get("agent_patch") or "" if report.is_file() else ""


def uptake(hint, patch: str, entries: List[dict], bases: Dict[str, str],
           known: Dict[str, Dict[int, str]]) -> Dict[str, object]:
    """File and scope uptake of one patch against one task's hint entries."""
    hinted = {e["file"]: set(e["scopes"]) for e in entries}
    changed = {p: lines for p, (_new, lines) in hint.oracle_changed_lines(patch).items() if hint.oracle_is_source(p)}
    touched = sorted(set(changed) & set(hinted))
    scope: Optional[bool] = False if touched else None
    edited_scopes: Dict[str, List[str]] = {}
    methods: Dict[str, str] = {}
    for path in touched:
        names: List[Optional[str]]
        if path in bases:
            try:
                names, methods[path] = hint.oracle_enclosing(bases[path], changed[path]), "ast"
            except SyntaxError:
                names, methods[path] = [None], "ast failed"
        else:
            names = list(dict.fromkeys(indent_scope(known.get(path, {}), n) for n in changed[path]))
            methods[path] = "indent"
        edited_scopes[path] = names
        if len(names) > REWRITE_SCOPES:
            scope = "rewrite" if scope is not True else scope
        elif set(names) & hinted[path]:
            scope = True
        elif None in names and scope not in (True, "rewrite"):
            scope = None
    return {"source_files_changed": sorted(changed), "hinted_files_touched": touched, "file_uptake": bool(touched),
            "scope_uptake": scope, "edited_scopes": edited_scopes, "scope_method": methods}


def category(row: Dict[str, object]) -> str:
    """One label per arm and task: no hinted file, in a hinted scope, other scope, module rewrite, unknown."""
    if not row["file_uptake"]:
        return "no_hinted_file"
    return {True: "hinted_scope", False: "other_scope", None: "unknown", "rewrite": "module_rewrite"}[row["scope_uptake"]]


def covers_all(row: Dict[str, object], entries: List[dict]) -> bool:
    """The patch edits every hinted scope of every hinted file."""
    edited = row["edited_scopes"]
    return all(set(e["scopes"]) <= set(edited.get(e["file"], [])) for e in entries)


def main(argv: List[str]) -> int:
    """Write per-task uptake for both arms and the counts by resolution."""
    bundle, hint, out = Path(argv[1]), load_hint_module(Path(argv[2])), Path(argv[3])
    metrics = load_hint_module(Path(argv[4])) if len(argv) > 4 else None
    hints = json.loads((bundle / "d24_hints.json").read_text())
    tasks, report = sorted(hints), {"tasks": {}, "summary": {}}
    check = collections.Counter()
    for task in tasks:
        traces = [bundle / f"d24_{arm}_results/traces/trace_{task}.json" for arm in ("a27", "a18")]
        bases: Dict[str, str] = {}
        known: Dict[str, Dict[int, str]] = {}
        for trace in traces:
            texts, lines = reads_before_edit(trace)
            for path, text in texts.items():
                bases.setdefault(path, text)
            for path, mapping in lines.items():
                for n, text in mapping.items():
                    known.setdefault(path, {}).setdefault(n, text)
        for arm in ("a18", "a27"):
            for path, mapping in patch_base_lines(patch_of(bundle / f"d24_{arm}_report/{task}.json")).items():
                for n, text in mapping.items():
                    known.setdefault(path, {}).setdefault(n, text)
        for path, text in bases.items():  # validation: indentation vs ast on complete reads
            lines = {i + 1: t for i, t in enumerate(text.split("\n"))}
            try:
                exact = {n: hint.oracle_enclosing(text, [n])[0] for n in lines}
            except SyntaxError:
                continue
            for n in lines:
                check[("code" if lines[n].strip() else "blank", indent_scope(lines, n) == exact[n])] += 1
        row = {}
        for arm in ("a18", "a27"):
            rep = bundle / f"d24_{arm}_report/{task}.json"
            status = json.loads(rep.read_text())["status"] if rep.is_file() else None
            resolved = bool(json.loads(rep.read_text()).get("resolved")) if rep.is_file() else False
            row[arm] = {"resolved": resolved, "status": status,
                        **uptake(hint, patch_of(rep), hints[task]["entries"], bases, known)}
        row["hinted"] = hints[task]["entries"]
        report["tasks"][task] = row
    for arm in ("a18", "a27"):
        rows = [report["tasks"][t][arm] for t in tasks]
        cell = lambda f: {"runs": sum(1 for r in rows if f(r)), "resolved": sum(1 for r in rows if f(r) and r["resolved"])}
        report["summary"][arm] = {
            "runs": len(rows), "resolved": sum(r["resolved"] for r in rows),
            "file_uptake": cell(lambda r: r["file_uptake"]),
            "no_hinted_file": cell(lambda r: not r["file_uptake"]),
            "scope_uptake": cell(lambda r: r["scope_uptake"] is True),
            "hinted_file_other_scope": cell(lambda r: r["scope_uptake"] is False),
            "module_rewrite": cell(lambda r: r["scope_uptake"] == "rewrite"),
            "scope_unknown": cell(lambda r: r["file_uptake"] and r["scope_uptake"] is None),
            "both_arms_in_hinted_scope": sum(1 for t in tasks if report["tasks"][t]["a18"]["scope_uptake"] is True
                                             and report["tasks"][t]["a27"]["scope_uptake"] is True)}
    transitions: Dict[str, collections.Counter] = {}
    for t in tasks:
        row = report["tasks"][t]
        key = f"{category(row['a18'])} -> {category(row['a27'])}"
        outcome = ("P" if row["a18"]["resolved"] else "F") + ("P" if row["a27"]["resolved"] else "F")
        transitions.setdefault(key, collections.Counter())[outcome] += 1
    report["transitions_A18_to_A27"] = {k: dict(v) for k, v in sorted(transitions.items(), key=lambda kv: -sum(kv[1].values()))}
    for arm in ("a18", "a27"):
        inside = [t for t in tasks if report["tasks"][t][arm]["scope_uptake"] is True]
        full = [t for t in inside if covers_all(report["tasks"][t][arm], report["tasks"][t]["hinted"])]
        report["summary"][arm]["in_scope_covers_all_hinted_scopes"] = {
            "runs": len(full), "resolved": sum(report["tasks"][t][arm]["resolved"] for t in full),
            "partial_runs": len(inside) - len(full),
            "partial_resolved": sum(report["tasks"][t][arm]["resolved"] for t in inside if t not in full)}
    fails = [t for t in tasks if report["tasks"][t]["a27"]["scope_uptake"] is True and not report["tasks"][t]["a27"]["resolved"]]
    split: Dict[str, object] = {
        "runs": len(fails),
        "edits_every_hinted_scope": sum(covers_all(report["tasks"][t]["a27"], report["tasks"][t]["hinted"]) for t in fails),
        "status": dict(collections.Counter(report["tasks"][t]["a27"]["status"] for t in fails))}
    if metrics is not None:
        split["own_command_syntax_error"] = sum(
            metrics.trace_facts(bundle / f"d24_a27_results/traces/trace_{t}.json", set())[0] for t in fails)
    split["misses_another_hinted_scope"] = split["runs"] - split["edits_every_hinted_scope"]
    modes = collections.Counter()
    for t in fails:
        if not covers_all(report["tasks"][t]["a27"], report["tasks"][t]["hinted"]):
            continue
        rep = json.loads((bundle / f"d24_a27_report/{t}.json").read_text())
        output = rep.get("test_output") or ""
        raised = set(re.findall(r"^E\s+(\w+(?:Error|Exception))\b", output, re.M))
        asserted = bool(re.search(r"^E\s+assert\b", output, re.M))
        if rep.get("test_exit_code") in (2, 4):
            modes["test_module_did_not_import"] += 1
        elif raised <= {"AssertionError"} and (asserted or raised):
            modes["assertions_only"] += 1
        else:
            modes["other_exception"] += 1
    split["every_scope_failure_modes"] = dict(modes)
    report["a27_in_scope_failures"] = split
    report["indent_vs_ast_on_complete_reads"] = {f"{kind}_{'agree' if ok else 'differ'}": n
                                                 for (kind, ok), n in sorted(check.items())}
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("summary", "transitions_A18_to_A27", "a27_in_scope_failures",
                                              "indent_vs_ast_on_complete_reads")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
