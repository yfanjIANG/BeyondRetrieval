# SWE-Gym grading without Docker (G10). Follows the SWE-Gym fork of the SWE-bench harness
# (github.com/SWE-Gym/SWE-Bench-Fork at 242429c): per-repository test command plus the test files of the test patch as
# directives, the repository's log parser, and FULL resolution = every FAIL_TO_PASS and every PASS_TO_PASS test passes
# (PASSED or XFAIL; a test missing from the log counts as failed, SKIPPED counts as neither). Deviations: the
# harness's per-repository install step is not rerun (the session is offline and the image already holds the
# installed environment), and model patches lose every change to a protected path (tests, test configuration, CI)
# before they are applied. The grader runs as root in a fresh clone of the task root, never in the agent's root.
import json
import re
import subprocess
import time
from pathlib import Path

SG_TEST_CMD = {
    'pydantic/pydantic': 'pytest -rA --tb=short -vv -o console_output_style=classic --no-header',
    'conan-io/conan': 'pytest -n0 -rA',
    'facebookresearch/hydra': 'pytest -rA --tb=long',
    'bokeh/bokeh': 'pytest -rA -n0',
}
SG_EVAL_PRE = {'conan-io/conan': ['export PYTHONPATH=${PYTHONPATH:-}:$(pwd)']}
SG_NON_TEST_EXTS = ('.json', '.png', 'csv', '.txt', '.md', '.jpg', '.jpeg', '.pkl', '.yml', '.yaml', '.toml')
SG_STATUSES = ('FAILED', 'PASSED', 'SKIPPED', 'ERROR', 'XFAIL')
SG_GRADE_TIMEOUT = 900


def sg_test_directives(test_patch: str) -> list:
    return [d for d in sg_patch_files(test_patch) if not any(d.endswith(ext) for ext in SG_NON_TEST_EXTS)]


def sg_test_command(task: dict) -> str:
    return ' '.join([SG_TEST_CMD[task['repo']], *sg_test_directives(task['test_patch'])])


def sg_parse_pytest(log: str) -> dict:
    """SWE-bench's parse_log_pytest: '-rA' summary lines 'STATUS test_id'."""
    status = {}
    for line in log.split('\n'):
        if any(line.startswith(s) for s in SG_STATUSES):
            if line.startswith('FAILED'):
                line = line.replace(' - ', ' ')
            parts = line.split()
            if len(parts) > 1:
                status[parts[1]] = parts[0]
    return status


def sg_parse_pytest_pydantic(log: str) -> dict:
    """SWE-Gym's parse_log_pytest_pydantic: also reads '-vv' lines that end with the status."""
    status = {}
    escapes = ''.join(chr(c) for c in range(1, 32))
    for line in log.split('\n'):
        line = re.sub(r'\[(\d+)m', '', line).translate(str.maketrans('', '', escapes))
        line = re.sub(r'FAILED\s*\[.*?\]', 'FAILED', line)
        if any(line.startswith(s) for s in SG_STATUSES):
            if line.startswith('FAILED'):
                line = line.replace(' - ', ' ')
            parts = line.split()
            if len(parts) > 1:
                status[parts[1]] = parts[0]
        elif any(line.endswith(s) for s in SG_STATUSES):
            parts = line.split()
            if len(parts) > 1:
                status[parts[0]] = parts[1]
    return status


SG_PARSERS = {'pydantic/pydantic': sg_parse_pytest_pydantic}


def sg_report(status: dict, task: dict) -> dict:
    def passed(t):
        return status.get(t) in ('PASSED', 'XFAIL')

    def failed(t):
        return t not in status or status[t] in ('FAILED', 'ERROR')

    f2p, p2p = task['FAIL_TO_PASS'], task['PASS_TO_PASS']
    report = {'f2p_success': [t for t in f2p if passed(t)], 'f2p_failure': [t for t in f2p if failed(t)],
              'p2p_success': [t for t in p2p if passed(t)], 'p2p_failure': [t for t in p2p if failed(t)]}
    def rate(ok, bad):  # upstream compute_fail_to_pass / compute_pass_to_pass: 1 when nothing is countable
        return 1.0 if not (ok or bad) else len(ok) / (len(ok) + len(bad))

    f2p_ok = rate(report['f2p_success'], report['f2p_failure'])
    p2p_ok = rate(report['p2p_success'], report['p2p_failure'])
    report['resolved'] = bool(f2p) and f2p_ok == 1 and p2p_ok == 1
    return report


def sg_filter_patch(diff: str) -> tuple:
    """(kept diff, dropped paths): the model diff without file sections on protected paths."""
    sections, current = [], []
    for line in (diff or '').splitlines(keepends=True):
        if line.startswith('diff --git ') and current:
            sections.append(''.join(current))
            current = []
        current.append(line)
    if current:
        sections.append(''.join(current))
    kept, dropped = [], []
    for section in sections:
        paths = sg_patch_files(section)
        if paths and any(sg_protected(p) for p in paths):
            dropped.extend(paths)
        else:
            kept.append(section)
    return ''.join(kept), dropped


def sg_git_apply(testbed: Path, patch: str, label: str) -> str:
    """'' when the patch applies to testbed (host git), else git's message."""
    if not (patch or '').strip():
        return ''
    patch_file = testbed.parent / f'.{label}.diff'
    patch_file.write_text(patch if patch.endswith('\n') else patch + '\n', encoding='utf-8')
    try:
        result = subprocess.run(['git', '-C', str(testbed), 'apply', '--binary', '--whitespace=nowarn',
                                 str(patch_file)], capture_output=True, text=True)
        return '' if result.returncode == 0 else (result.stderr or result.stdout).strip()[:1000]
    finally:
        patch_file.unlink(missing_ok=True)


def sg_reset_tests(testbed: Path, test_patch: str) -> None:
    """Test files of the test patch back to the base commit; files the base lacks are removed."""
    for path in sg_patch_files(test_patch):
        tracked = subprocess.run(['git', '-C', str(testbed), 'cat-file', '-e', f'HEAD:{path}'],
                                 capture_output=True).returncode == 0
        if tracked:
            subprocess.run(['git', '-C', str(testbed), 'checkout', 'HEAD', '--', path], capture_output=True,
                           check=True)
        elif (testbed / path).exists():
            (testbed / path).unlink()


def sg_grade(task: dict, patch: str, task_root: Path, work: Path, mode: str = 'chroot',
             timeout: int = SG_GRADE_TIMEOUT, label: str = 'model') -> dict:
    """Grade `patch` for `task` in a fresh clone of task_root under `work` (removed afterwards). Returns the report with
    'applied', 'apply_error', 'timed_out', 'seconds', 'exit_code', 'parsed' (statuses found) and 'log' (full)."""
    started = time.monotonic()
    clone = Path(work) / f'grade_{label}'
    row = {'mode': label, 'applied': False, 'apply_error': '', 'resolved': False, 'timed_out': False,
           'exit_code': None, 'parsed': 0, 'infra_error': ''}
    try:
        sg_clone_root(task_root, clone, owner=None)
        testbed = clone / 'testbed'
        row['apply_error'] = sg_git_apply(testbed, patch, label)
        if row['apply_error']:
            return row
        row['applied'] = True
        sg_reset_tests(testbed, task['test_patch'])
        error = sg_git_apply(testbed, task['test_patch'], 'test_patch')
        if error:
            row['infra_error'] = f'test patch did not apply: {error}'
            return row
        script = ' && '.join(SG_EVAL_PRE.get(task['repo'], []) + [sg_test_command(task)])
        box = SgSandbox(clone, mode=mode, user=None)
        result = box.run(script, timeout=timeout)
        box.kill_all()  # test processes left in the background
        log = result['stdout'] + '\n' + result['stderr']
        status = SG_PARSERS.get(task['repo'], sg_parse_pytest)(log)
        row.update(sg_report(status, task))
        row.update({'timed_out': result['timed_out'], 'exit_code': result['exit_code'], 'parsed': len(status),
                    'log': log})
        if result['timed_out']:
            row['resolved'] = False
        if result['exit_code'] in (125, 126, 127) and not status:
            row['infra_error'] = f"sandbox exit {result['exit_code']}: {result['stderr'][-300:]}"
        return row
    except Exception as error:  # any grader failure is an infrastructure error, never a model failure
        row['infra_error'] = f'grader: {error!r}'[:500]
        return row
    finally:
        row['seconds'] = round(time.monotonic() - started, 1)
        subprocess.run(['rm', '-rf', str(clone)], capture_output=True)


def sg_control_verdict(empty: dict, gold: dict) -> str:
    """'valid' when the empty patch fails and the reference patch passes; otherwise the first reason."""
    if empty.get('infra_error') or gold.get('infra_error'):
        return f"infra: {empty.get('infra_error') or gold.get('infra_error')}"[:300]
    if gold.get('timed_out') or empty.get('timed_out'):
        return 'control timed out'
    if not gold.get('resolved'):
        return 'reference patch does not pass'
    if empty.get('resolved'):
        return 'empty patch passes'
    return 'valid'


def sg_row_summary(row: dict) -> dict:
    """The grading row without the log, with failure lists cut to 20 names (for printing and JSON logs)."""
    out = {k: v for k, v in row.items() if k != 'log'}
    for key in ('f2p_failure', 'p2p_failure'):
        if key in out:
            out[key] = out[key][:20]
    for key in ('f2p_success', 'p2p_success'):
        if key in out:
            out[key] = len(out[key])
    return out


def sg_save_log(row: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(row.get('log', ''), encoding='utf-8')
    path.with_suffix('.json').write_text(json.dumps(sg_row_summary(row), indent=1), encoding='utf-8')
