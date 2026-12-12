"""Per-run evidence for the D14 failure analysis (A08 x T14): patch files against the reference source files,
pytest summary, key error lines, and for import or attribute errors whether the missing name is one the reference
patch creates and whether the problem statement mentions it.

Usage: python3 -I runs/d14/failure_analysis/extract.py data/public/tasks.jsonl runs/d14/bundle scripts/select_hard_taskset.py OUT.json
The bundle is untrusted data: it is only read as text, never imported or executed.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

MISSING_NAME = [
    re.compile(r"ImportError: cannot import name '(\w+)' from '([\w.]+)'"),
    re.compile(r"AttributeError: (?:module '[\w.]+'|type object '\w+'|'\w+' object) has no attribute '(\w+)'"),
    re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'"),
    re.compile(r"TypeError: [\w.]+\(\) got an unexpected keyword argument '(\w+)'"),
]


def load_selector(path):
    spec = importlib.util.spec_from_file_location('select_hard_taskset', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary_counts(output):
    for line in reversed((output or '').splitlines()):
        found = re.findall(r'(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)', line)
        if found and re.search(r'\bin [\d.]+s\b', line):
            return {w.rstrip('s') if w.startswith('error') else w: int(n) for n, w in found}
    return {}


def key_errors(output, limit=6):
    lines = [l.strip() for l in (output or '').splitlines()
             if re.match(r'\s*E\s{2,}\S', l) or re.match(r'(ERROR|FAILED) ', l.strip())
             or re.search(r'\b\w+(Error|Exception):', l)]
    seen, out = set(), []
    for line in lines:
        key = re.sub(r'\d+', 'N', line)[:160]
        if key not in seen:
            seen.add(key)
            out.append(line[:240])
        if len(out) >= limit:
            break
    return out


def missing_names(output):
    names = []
    for pattern in MISSING_NAME:
        for match in pattern.finditer(output or ''):
            names.append(match.group(1).split('.')[-1])
    return sorted(set(names))


def defined_in_patch(name, patch):
    added = '\n'.join(l[1:] for l in (patch or '').splitlines() if l.startswith('+') and not l.startswith('+++'))
    return bool(re.search(rf'^\s*(def|class|async def)\s+{re.escape(name)}\b|^\s*{re.escape(name)}\s*[:=]'
                          rf'|\b{re.escape(name)}\s*[:=]|\b{re.escape(name)}\b', added, re.M))


def patch_files(diff):
    return sorted(set(re.findall(r'^\+\+\+ b/(\S+)', diff or '', re.M)))


def main(tasks_path, bundle, selector_path, out_path):
    sel = load_selector(selector_path)
    tasks = {t['instance_id']: t for t in sel.load_public_tasks(tasks_path)}
    report = Path(bundle) / 'd14_a08_report'
    rows = []
    for task_id in sel.T14:
        data = json.loads((report / f'{task_id}.json').read_text())
        task = tasks[task_id]
        changed = sel.changed_lines(task['patch'])
        gold = sorted(f for f in changed if f.endswith('.py') and not sel.NON_SOURCE.search(f))
        files = patch_files(data.get('agent_patch'))
        source = [f for f in files if f.endswith('.py') and not sel.NON_SOURCE.search(f) and '/' in f]
        output = data.get('test_output') or ''
        names = missing_names(output)
        new_tests = sorted(set(re.findall(r'^\+\+\+ b/(\S+)', task['test_patch'], re.M))
                           & {m for m in re.findall(r'^--- a/(\S+)', task['test_patch'], re.M)} ^
                           set(re.findall(r'^\+\+\+ b/(\S+)', task['test_patch'], re.M)))
        statement = task['problem_statement']
        rows.append({
            'task': task_id, 'resolved': bool(data.get('resolved')), 'harness_status': data.get('status'),
            'error_message': data.get('error_message'), 'tool_calls': data.get('tool_calls'),
            'duration': round(data.get('duration_seconds') or 0, 1), 'test_exit_code': data.get('test_exit_code'),
            'files': files, 'source_files': source, 'gold_source': gold,
            'gold_lines': sum(changed[f] for f in gold), 'touched': sorted(set(gold) & set(source)),
            'missed': sorted(set(gold) - set(source)), 'extra_source': sorted(set(source) - set(gold)),
            'patch_lines': sum(sel.changed_lines(data.get('agent_patch') or '').values()),
            'counts': summary_counts(output), 'errors': key_errors(output),
            'missing_names': [{'name': n, 'in_reference_patch': defined_in_patch(n, task['patch']),
                               'in_statement': bool(re.search(rf'\b{re.escape(n)}\b', statement))} for n in names],
            'test_files_new_in_test_patch': new_tests,
            'statement_words': len(statement.split()),
        })
    Path(out_path).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['task']:14} res={r['resolved']!s:5} calls={r['tool_calls']} touched={len(r['touched'])}/{len(r['gold_source'])} "
              f"patch={r['patch_lines']}/{r['gold_lines']} counts={r['counts']} missing={r['missing_names']}")


if __name__ == '__main__':
    main(*sys.argv[1:5])
