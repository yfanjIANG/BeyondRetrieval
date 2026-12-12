"""Per-arm metrics for the paper's E4B table (Table 1) from one downloaded dev-run bundle.

Reads only files the dev notebook already writes: <exp>_comparison.json (per-task status), <exp>_timing.json (wall time,
projection), optional <exp>_edit.json (broken_code), <exp>_<arm>_report/*.json (patch, tool calls) and
<exp>_<arm>_results/traces/*.json (command output, write_file calls).

Usage: python3 -I analysis/e4b_table_metrics.py runs/d18/bundle d18 [--base A18]
The paper's table (from the repository root):
    python3 -I analysis/e4b_table_metrics.py runs/d19/bundle d19 --base A18 > results/d19_table_metrics.txt
"""
import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SYNTAX = re.compile(r'SyntaxError|IndentationError|unterminated string literal|unexpected character after line continuation')
NEW_FILE = re.compile(r'^diff --git a/(\S+) b/\S+\nnew file mode', re.M)
PATCH_FILE = re.compile(r'^diff --git a/(\S+) b/', re.M)
# Same source-file rule as runs/d18/failure_analysis/extract.py, plus: files outside the repository (/tmp) never count.
NON_SOURCE = re.compile(r'(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|'
                        r'(^|/)conftest\.py$')


def is_source(path: str) -> bool:
    if path.startswith('/') and not path.startswith('/workspace/'):
        return False
    path = path.removeprefix('/workspace/')
    return path.endswith('.py') and '/' in path.strip('/') and not NON_SOURCE.search(path)


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def sign_test(wins: int, losses: int) -> float:
    # Exact two-sided binomial test on discordant pairs.
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def trace_facts(trace_path: Path, new_files: set) -> Tuple[bool, List[str]]:
    # (own command output showed a SyntaxError, source files overwritten by a successful write_file)
    if not trace_path.exists():
        return False, []
    steps = json.loads(trace_path.read_text()).get('steps', [])
    syntax, overwrites = False, []
    for step in steps:
        if any(c.get('function_name') == 'submit_patch' for c in step.get('tool_calls') or []):
            break  # only what happened before the first submission, as in the D18 failure analysis
        obs = step.get('observation') or {}
        content = obs.get('content', '') if isinstance(obs, dict) else ''
        for call in step.get('tool_calls') or []:
            name, args = call.get('function_name'), call.get('arguments') or {}
            if name == 'run_command' and SYNTAX.search(content or ''):
                syntax = True
            path = str(args.get('filepath', ''))
            if name == 'write_file' and is_source(path) and '"status": "ok"' in (content or '') \
                    and path.removeprefix('/workspace/') not in new_files:
                overwrites.append(path)
    return syntax, overwrites


def arm_metrics(bundle: Path, exp: str, arm: str, statuses: Dict[str, str], broken: List[str],
                timing: Dict) -> Dict:
    report_dir = bundle / f'{exp}_{arm.lower()}_report'
    trace_dir = bundle / f'{exp}_{arm.lower()}_results' / 'traces'
    rows = []
    for task, status in statuses.items():
        report_path = report_dir / f'{task}.json'
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        patch = report.get('agent_patch') or ''
        new_files = set(NEW_FILE.findall(patch))
        syntax, overwrites = trace_facts(trace_dir / f'trace_{task}.json', new_files)
        rows.append({'task': task, 'passed': status == 'passed', 'calls': report.get('tool_calls'),
                     'empty': not PATCH_FILE.search(patch), 'syntax': syntax or task in broken,
                     'overwrite': bool(overwrites)})
    n = len(rows)
    k = sum(r['passed'] for r in rows)
    calls = [r['calls'] for r in rows if isinstance(r['calls'], (int, float))]
    lo, hi = wilson(k, n)
    return {'arm': arm, 'n': n, 'pass': k, 'ci': (round(lo, 3), round(hi, 3)),
            'calls': round(sum(calls) / len(calls), 1) if calls else None,
            'time_s': timing.get('mean_seconds'), 'proj_h': timing.get('projected_hours'),
            'syn_err': sum(r['syntax'] for r in rows), 'empty': sum(r['empty'] for r in rows),
            'overwrite': sum(r['overwrite'] for r in rows), 'broken_code': len(broken), 'rows': rows}


def load(path: Path) -> Optional[Dict]:
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path)
    parser.add_argument('exp')
    parser.add_argument('--base', default=None, help='arm the others are paired against')
    args = parser.parse_args()
    comparison = load(args.bundle / f'{args.exp}_comparison.json')
    timing = load(args.bundle / f'{args.exp}_timing.json') or {}
    edit = load(args.bundle / f'{args.exp}_edit.json') or {}
    arms = list(comparison['summaries'])
    results = {}
    for arm in arms:
        # Tasks a session limit stopped (status not_run_*) never ran, so they leave the denominator (D23: 32 of 44 ran).
        statuses = {t['id']: t[arm] for t in comparison['per_task'] if arm in t and not t[arm].startswith('not_run')}
        broken = (edit.get(arm) or {}).get('summary', {}).get('broken_code', [])
        results[arm] = arm_metrics(args.bundle, args.exp, arm, statuses, broken, timing.get(arm, {}))

    print('| Arm | Pass | 95% CI | Calls | Time (s) | Proj (h) | SynErr | Empty | Overwrite | Mech (O+E+broken) |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for m in results.values():
        mech = m['overwrite'] + m['empty'] + m['broken_code']
        print(f"| {m['arm']} | {m['pass']}/{m['n']} | {m['ci'][0]:.2f}–{m['ci'][1]:.2f} | {m['calls']} | {m['time_s']} | "
              f"{m['proj_h']} | {m['syn_err']} | {m['empty']} | {m['overwrite']} | {mech} |")
    base = args.base or arms[0]
    for arm, m in results.items():
        if arm == base or base not in results:
            continue
        b = {r['task']: r['passed'] for r in results[base]['rows']}
        wins = sum(1 for r in m['rows'] if r['passed'] and not b.get(r['task'], False))
        losses = sum(1 for r in m['rows'] if not r['passed'] and b.get(r['task'], False))
        print(f'\n{arm} vs {base}: win {wins}, loss {losses}, sign test p = {sign_test(wins, losses):.3f}; '
              f'clear gain (pre-registered) = {(losses == 0 and wins >= 6) or (losses <= 2 and wins >= 8)}')
    print('\nLaTeX rows (Table 1 columns: Pass, Public, Calls, Time, SynErr, Empty):')
    for m in results.values():
        print(f"{m['arm']} & {m['pass']} & \\tbd\\ [\\tbd] & {m['calls']} & {m['time_s']} & "
              f"{m['syn_err']}/{m['n']} & {m['empty']}/{m['n']} \\\\")


if __name__ == '__main__':
    main()
