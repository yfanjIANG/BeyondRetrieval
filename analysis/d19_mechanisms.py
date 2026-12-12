"""Mechanism counts for D19 (A18 / A20 / A23) from a downloaded dev-run bundle: what the edit rules, the
verify-after-edit rule and the fixer/reviewer loop actually did. These describe behaviour; they do not attribute
pass-count differences to any one rule (A20 changes several rules at once).

Per run, before the first successful submit_patch:
  failed_edits / reread_after_failed_edit   edit_file errors, and how many were followed by read_file on that path
                                            before the next edit_file on it (A20's re-read rule)
  overwrites                                successful write_file on an existing source file (A20's other edit rule)
  checks                                    run_command that is a test (pytest/unittest/tox/nox), a py_compile, or
                                            a python script/one-liner; "passed" = status ok
  checked_after_last_edit / last_check_ok   a check after the last successful source edit, and whether the last
                                            such check passed (the agent's own verdict, compared with the hidden
                                            tests; None when nothing was checked after the last edit)
  fixed_after_failed_check                  a failed check, then a source edit, then a passing check
For multi-agent arms (tool-call author other than swe_agent), also calls per author, reviewer verdict texts
(FAIL / DONE), fixer edits after a FAIL, and who submitted.

Usage: python3 -I analysis/d19_mechanisms.py runs/d19/bundle d19 [--json out.json]
The paper's outputs (from the repository root):
    python3 -I analysis/d19_mechanisms.py runs/d19/bundle d19 --json results/d19_mechanisms.json
    python3 -I analysis/d19_mechanisms.py runs/d18/bundle d18 --json results/d18_mechanisms.json
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

TEST_CMD = re.compile(r'\b(pytest|py\.test|unittest|tox|nox)\b')
COMPILE_CMD = re.compile(r'py_compile|compileall')
PY_CMD = re.compile(r'\bpython3?\b\s+(-c\b|\S+\.py\b|-)')
NON_SOURCE = re.compile(r'(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|'
                        r'(^|/)conftest\.py$')
NO_COUNT = {'submit_patch', 'get_status'}  # the harness does not count these against max_tool_calls


def is_source(path: str) -> bool:
    if path.startswith('/') and not path.startswith('/workspace/'):
        return False
    path = path.removeprefix('/workspace/')
    return path.endswith('.py') and '/' in path.strip('/') and not NON_SOURCE.search(path)


def norm(path: str) -> str:
    return str(path or '').removeprefix('/workspace/')


def obs_dict(step: Dict) -> Dict:
    obs = step.get('observation') or {}
    try:
        return json.loads(obs.get('content') or '{}') if isinstance(obs, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def is_check(command: str) -> bool:
    return bool(TEST_CMD.search(command) or COMPILE_CMD.search(command) or PY_CMD.search(command))


def run_facts(trace: Dict, new_files: set) -> Dict:
    calls, texts = [], []  # calls: (author, name, args, ok); texts: (author, message) of visible agent text
    for step in trace.get('steps', []):
        extra = step.get('extra') or {}
        if step.get('source') == 'agent' and not step.get('tool_calls') and extra.get('event_type') in ('text', 'final'):
            texts.append((extra.get('author'), (step.get('message') or '').strip(), len(calls)))
        o = obs_dict(step)
        for call in step.get('tool_calls') or []:
            author = (call.get('extra') or {}).get('author')
            calls.append((author, call.get('function_name'), call.get('arguments') or {}, o.get('status') == 'ok'))
    submits = [i for i, c in enumerate(calls) if c[1] == 'submit_patch' and c[3]]
    end = submits[0] if submits else len(calls)
    before = calls[:end]

    failed_edits = rereads = overwrites = 0
    for i, (_, name, args, ok) in enumerate(before):
        path = norm(args.get('filepath'))
        if name == 'edit_file' and not ok:
            failed_edits += 1
            for _, n2, a2, _ in before[i + 1:]:
                if norm(a2.get('filepath')) != path:
                    continue
                if n2 == 'read_file':
                    rereads += 1
                    break
                if n2 == 'edit_file':
                    break
        if name == 'write_file' and ok and is_source(args.get('filepath', '')) and path not in new_files:
            overwrites += 1

    edits = [i for i, (_, n, a, ok) in enumerate(before)
             if n in ('edit_file', 'write_file') and ok and is_source(a.get('filepath', ''))]
    checks = [(i, ok) for i, (_, n, a, ok) in enumerate(before) if n == 'run_command' and is_check(a.get('command', ''))]
    last_edit = edits[-1] if edits else None
    after = [(i, ok) for i, ok in checks if last_edit is not None and i > last_edit]
    fixed = any(not ok1 and any(i1 < e < i2 and ok2 for e in edits for i2, ok2 in checks)
                for i1, ok1 in checks)

    authors = Counter(a for a, n, _, _ in calls if n not in NO_COUNT)
    verdicts = [(a, m.split(None, 1)[0].rstrip(':').upper(), pos) for a, m, pos in texts
                if a not in (None, 'swe_agent') and re.match(r'^(FAIL|DONE)\b', m, re.I)]
    fail_positions = [pos for a, v, pos in verdicts if v == 'FAIL']
    fixer_edit_after_fail = any(i >= p and calls[i][0] != 'reviewer' for p in fail_positions for i in edits)
    return {
        'calls': sum(authors.values()), 'calls_by_author': dict(authors),
        'source_edits': len(edits), 'failed_edits': failed_edits, 'reread_after_failed_edit': rereads,
        'overwrites': overwrites, 'checks': len(checks), 'compile_checks': sum(
            1 for _, n, a, _ in before if n == 'run_command' and COMPILE_CMD.search(a.get('command', ''))),
        'checked_after_last_edit': bool(after), 'last_check_ok': after[-1][1] if after else None,
        'fixed_after_failed_check': fixed, 'submitted_by': calls[submits[0]][0] if submits else None,
        'reviewer_verdicts': [v for _, v, _ in verdicts], 'fixer_edit_after_fail': fixer_edit_after_fail,
    }


def arm_rows(bundle: Path, exp: str, arm: str, statuses: Dict[str, str]) -> List[Dict]:
    rows = []
    for task, status in statuses.items():
        trace_path = bundle / f'{exp}_{arm.lower()}_results' / 'traces' / f'trace_{task}.json'
        report_path = bundle / f'{exp}_{arm.lower()}_report' / f'{task}.json'
        if not trace_path.exists():
            continue
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        new_files = set(re.findall(r'^diff --git a/(\S+) b/\S+\nnew file mode', report.get('agent_patch') or '', re.M))
        rows.append({'task': task, 'passed': status == 'passed',
                     **run_facts(json.loads(trace_path.read_text()), new_files)})
    return rows


def summary(arm: str, rows: List[Dict]) -> Dict:
    n = len(rows)

    def count(key: str, value: Optional[bool] = True) -> int:
        return sum(1 for r in rows if r[key] == value)

    own_vs_hidden = Counter((r['last_check_ok'], r['passed']) for r in rows if r['last_check_ok'] is not None)
    out = {'arm': arm, 'runs': n, 'passed': count('passed'),
           'failed_edits': sum(r['failed_edits'] for r in rows),
           'reread_after_failed_edit': sum(r['reread_after_failed_edit'] for r in rows),
           'runs_with_overwrite': sum(1 for r in rows if r['overwrites']),
           'runs_with_compile_check': sum(1 for r in rows if r['compile_checks']),
           'checked_after_last_edit': count('checked_after_last_edit'),
           'fixed_after_failed_check': count('fixed_after_failed_check'),
           'own_check_vs_hidden': {f'own_{"ok" if k[0] else "fail"}/hidden_{"pass" if k[1] else "fail"}': v
                                   for k, v in sorted(own_vs_hidden.items())}}
    if any(set(r['calls_by_author']) - {'swe_agent'} for r in rows):
        out.update({
            'reviewer_ran': sum(1 for r in rows if r['calls_by_author'].get('reviewer')),
            'runs_with_fail_verdict': sum(1 for r in rows if 'FAIL' in r['reviewer_verdicts']),
            'fixer_edit_after_fail': count('fixer_edit_after_fail'),
            'submitted_by': dict(Counter(r['submitted_by'] for r in rows)),
            'mean_calls_by_author': {a: round(sum(r['calls_by_author'].get(a, 0) for r in rows) / n, 1)
                                     for a in sorted({a for r in rows for a in r['calls_by_author']})}})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path)
    parser.add_argument('exp')
    parser.add_argument('--json', type=Path, default=None, help='write per-run rows and summaries here')
    args = parser.parse_args()
    comparison = json.loads((args.bundle / f'{args.exp}_comparison.json').read_text())
    result = {}
    for arm in comparison['summaries']:
        statuses = {t['id']: t[arm] for t in comparison['per_task'] if arm in t}
        rows = arm_rows(args.bundle, args.exp, arm, statuses)
        result[arm] = {'summary': summary(arm, rows), 'rows': rows}
        print(json.dumps(result[arm]['summary'], ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
