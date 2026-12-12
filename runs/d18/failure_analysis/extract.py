"""Per-task facts for the D18 failure analysis (A18 = A08 on Gemma 4 E4B, OOD-45, 44 tasks).

Reads the downloaded bundle (traces, reports with patch and grader output) and the two log extracts (D18 and D13).
Per task: grading status, patch files and size, grader outcome (collection/import error, failing test count),
the tool-call sequence, the last run_command before the first submit_patch (text class and whether it failed),
whether a test-like command ran after the last source edit and how it ended, write_file overwrites of existing
source files, and, where D13's 31B run passed, whether E4B edited the same source files.
Usage:
    python3 -I runs/d18/failure_analysis/extract.py runs/d18/bundle runs/d18/version23_log_extract.txt \
        runs/d13/version19_log_extract.txt runs/d18/failure_analysis/runs.json
"""
import json
import re
import sys
from pathlib import Path

NON_SOURCE = re.compile(r'(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|'
                        r'(^|/)conftest\.py$')
TEST_CMD = re.compile(r'\b(pytest|py\.test|unittest|tox|nox)\b')
SEARCH_CMD = re.compile(r'^\s*(grep|rg|find|ls|cat|head|tail|sed -n|wc|tree|git (log|show|status|diff|grep))\b')
PY_CMD = re.compile(r'\bpython3?\b')


def load_extract(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#') or '|' not in line:
            continue
        head, files, code = [part.strip() for part in line.split('|')]
        fields = head.split()
        rows[fields[0]] = {'status': fields[1], 'calls': int(fields[2]), 'wall': float(fields[3]),
                           'files': [f.strip(" '") for f in files.strip('[]').split(',') if f.strip()], 'code': code}
    return rows


def parse_observation(step):
    obs = step.get('observation')
    content = obs.get('content') if isinstance(obs, dict) else obs
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return {'raw': content}
    return content if isinstance(content, dict) else {}


def calls_of(trace):
    out = []
    for step in trace.get('steps', []):
        for call in step.get('tool_calls') or []:
            if isinstance(call, dict):
                out.append((call.get('function_name') or call.get('name'), call.get('arguments') or {},
                            parse_observation(step)))
    return out


def is_source(path):
    return bool(path) and str(path).endswith('.py') and '/' in str(path).strip('/') and not NON_SOURCE.search(str(path))


def command_class(cmd):
    if TEST_CMD.search(cmd):
        return 'test'
    if SEARCH_CMD.search(cmd):
        return 'search'
    if PY_CMD.search(cmd):
        return 'python'
    return 'other'


def patch_files(patch):
    files, new = {}, set()
    current = None
    for line in (patch or '').split('\n'):
        if line.startswith('diff --git '):
            current = line.split(' b/', 1)[-1]
            files[current] = [0, 0]
        elif line.startswith('new file mode') and current:
            new.add(current)
        elif current and line.startswith('+') and not line.startswith('+++'):
            files[current][0] += 1
        elif current and line.startswith('-') and not line.startswith('---'):
            files[current][1] += 1
    return files, new


def grader(test_output):
    # The pytest summary is the last line naming passed/failed/error counts (short "-q" form or "=== ... ===" form).
    text = test_output or ''
    summary = [line.strip(' =') for line in text.split('\n')
               if re.search(r'\b\d+ (passed|failed|errors?)\b|no tests ran', line)]
    return {'import_or_collection_error': bool(re.search(r'ImportError|ModuleNotFoundError|error(s)? during collection|'
                                                         r'ERROR collecting|SyntaxError|IndentationError', text)),
            'summary': summary[-1][:160] if summary else None,
            'failed_tests': sum(int(n) for n in re.findall(r'(\d+) failed', summary[-1])) if summary else None}


def task_facts(task, report, trace, d18, d13):
    calls = calls_of(trace)
    names = [c[0] for c in calls]
    first_submit = names.index('submit_patch') if 'submit_patch' in names else len(calls)
    before = calls[:first_submit]
    edits = [i for i, (n, a, o) in enumerate(before) if n in ('edit_file', 'write_file') and is_source(a.get('filepath'))
             and o.get('status') == 'ok']
    last_edit = edits[-1] if edits else None
    commands = [(i, a.get('command', ''), o) for i, (n, a, o) in enumerate(before) if n == 'run_command']
    last_cmd = commands[-1] if commands else None
    tests_after_edit = [(i, c, o) for i, c, o in commands if last_edit is not None and i > last_edit
                        and command_class(c) == 'test']
    files, new = patch_files(report.get('agent_patch'))
    overwrites = [a.get('filepath') for n, a, o in before if n == 'write_file' and is_source(a.get('filepath'))
                  and o.get('status') == 'ok' and a.get('filepath') not in new]
    d13_source = [f for f in d13['files'] if is_source(f)] if d13 else []
    e4b_source = [f for f in files if is_source(f)]
    return {
        'task': task, 'status': d18['status'], 'calls': d18['calls'], 'wall': d18['wall'],
        'patch_files': {f: {'added': v[0], 'removed': v[1], 'new': f in new} for f, v in files.items()},
        'empty_patch': not files, 'grader': grader(report.get('test_output')),
        'source_edits_before_submit': len(edits), 'failed_edits': sum(1 for n, a, o in before
                                                                       if n == 'edit_file' and o.get('status') != 'ok'),
        'last_command': None if last_cmd is None else {
            'class': command_class(last_cmd[1]), 'failed': last_cmd[2].get('status') != 'ok',
            'exit_code': (last_cmd[2].get('details') or {}).get('exit_code', last_cmd[2].get('exit_code')),
            'after_last_edit': last_edit is not None and last_cmd[0] > last_edit,
            'immediately_before_submit': last_cmd[0] == first_submit - 1, 'text': last_cmd[1][:300]},
        'test_after_last_edit': bool(tests_after_edit),
        'last_test_after_edit_failed': bool(tests_after_edit) and tests_after_edit[-1][2].get('status') != 'ok',
        'source_overwrites': overwrites,
        'd13_status': d13['status'] if d13 else None, 'd13_source_files': d13_source,
        'same_files_as_d13': sorted(set(e4b_source) & set(d13_source)) if d13 else None,
    }


def main(bundle, d18_extract, d13_extract, out):
    bundle = Path(bundle)
    d18, d13 = load_extract(d18_extract), load_extract(d13_extract)
    rows = []
    for task in d18:
        report = json.loads((bundle / 'd18_a18_report' / f'{task}.json').read_text())
        trace = json.loads((bundle / 'd18_a18_results' / 'traces' / f'trace_{task}.json').read_text())
        rows.append(task_facts(task, report, trace, d18[task], d13.get(task)))
    Path(out).write_text(json.dumps(rows, indent=1))
    print(len(rows), 'tasks written to', out)


if __name__ == '__main__':
    main(*sys.argv[1:5])
