"""Synthetic-trace tests for analysis/d19_mechanisms.py (the A23 path has no real trace yet)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
from d19_mechanisms import run_facts, summary  # noqa: E402


def call(author, name, ok=True, **args):
    return {'source': 'agent', 'message': '', 'extra': {'event_type': 'thinking', 'author': author},
            'tool_calls': [{'function_name': name, 'arguments': args, 'extra': {'author': author}}],
            'observation': {'content': json.dumps({'status': 'ok' if ok else 'error'})}}


def text(author, message):
    return {'source': 'agent', 'message': message, 'extra': {'event_type': 'text', 'author': author}}


def test_single_agent_rules_and_checks():
    steps = [call('swe_agent', 'edit_file', ok=False, filepath='pkg/core.py'),
             call('swe_agent', 'read_file', filepath='pkg/core.py'),
             call('swe_agent', 'edit_file', filepath='pkg/core.py'),
             call('swe_agent', 'run_command', ok=False, command='pytest tests/test_core.py -x -q'),
             call('swe_agent', 'edit_file', filepath='pkg/core.py'),
             call('swe_agent', 'run_command', command='python3 -m py_compile pkg/core.py && pytest tests/test_core.py'),
             call('swe_agent', 'write_file', filepath='/tmp/repro.py'),  # outside the repo: not an overwrite
             call('swe_agent', 'write_file', filepath='pkg/util.py'),  # existing file: overwrite
             call('swe_agent', 'submit_patch'),
             call('swe_agent', 'edit_file', filepath='pkg/core.py')]  # after submit: ignored
    f = run_facts({'steps': steps}, new_files=set())
    assert (f['failed_edits'], f['reread_after_failed_edit'], f['overwrites']) == (1, 1, 1)
    assert f['checks'] == 2 and f['compile_checks'] == 1
    assert f['fixed_after_failed_check'] and f['checked_after_last_edit'] is False  # write_file came last
    assert f['submitted_by'] == 'swe_agent' and f['calls'] == 9  # submit_patch is not counted


def test_new_file_is_not_an_overwrite():
    f = run_facts({'steps': [call('swe_agent', 'write_file', filepath='pkg/new.py')]}, new_files={'pkg/new.py'})
    assert f['overwrites'] == 0


def test_fixer_reviewer_roles_and_verdicts():
    steps = [call('fixer', 'edit_file', filepath='pkg/core.py'),
             text('fixer', 'CHANGED: pkg/core.py'),
             call('reviewer', 'run_command', ok=False, command='pytest tests/test_core.py -x -q'),
             text('reviewer', 'FAIL: pytest tests/test_core.py; AssertionError; return None'),
             call('fixer', 'edit_file', filepath='pkg/core.py'),
             call('reviewer', 'run_command', command='pytest tests/test_core.py -x -q'),
             call('reviewer', 'submit_patch'),
             text('reviewer', 'DONE')]
    f = run_facts({'steps': steps}, new_files=set())
    assert f['calls_by_author'] == {'fixer': 2, 'reviewer': 2}
    assert f['reviewer_verdicts'] == ['FAIL', 'DONE']  # verdict texts are listed wherever they appear
    assert f['fixer_edit_after_fail'] and f['fixed_after_failed_check'] and f['last_check_ok'] is True
    assert f['submitted_by'] == 'reviewer'
    s = summary('A23', [{'task': 't', 'passed': True, **f}])
    assert s['reviewer_ran'] == 1 and s['runs_with_fail_verdict'] == 1 and s['submitted_by'] == {'reviewer': 1}
    assert s['own_check_vs_hidden'] == {'own_ok/hidden_pass': 1}
