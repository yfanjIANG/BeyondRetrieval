"""Offline run of the D35 GPU cell (posttraining/cells/d35_probe.py) with vLLM, the sandbox, the rollout and the grader
replaced: retries and the saved first attempt, neutral run directories, rows for every planned task, logs that rebuild
the table, the first-message check, the input check and the regrade deadline."""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'posttraining' / 'swegym'))
from load import SG_ORDER, sg_namespace  # noqa: E402


def frozen_tasks(n):
    return [{'instance_id': f't{i}', 'repo': 'r', 'hint_path': f'pkg/m{i}.py', 'problem_statement': f'issue {i}',
             'patch': 'gold', 'test_patch': '', 'layers': []} for i in range(n)]


def cell(tmp_path, monkeypatch, tasks, selected, leak=False):
    """The G10 and D35 cells loaded as in the D35 notebook, with fakes recorded in ns['_seen']."""
    fake = types.ModuleType('transformers')
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda p: types.SimpleNamespace(
        encode=lambda text, add_special_tokens=False: list(text), decode=lambda ids: ''.join(ids)))
    monkeypatch.setitem(sys.modules, 'transformers', fake)
    ns = sg_namespace(SG_ORDER + ('d35_lib.py',))
    ns.update({'json': json, 'time': time, 'shutil': shutil, 'subprocess': subprocess, 'Path': Path,
               'threading': threading, 'WORKING_DIR': tmp_path / 'work', 'RUN_MODE': 'off', 'SESSION_WATCHDOG': None,
               'SESSION_DEADLINE': time.monotonic() + 3600, 'MODEL_NAME': 'm',
               'G10_TASKS': {'candidates': tasks, 'quota': {'r': len(tasks)}}})
    for name, source in (('g10_probe.py', "PROBE_STAGE = 'D35'\n" + (ROOT / 'posttraining/cells/g10_probe.py')
                          .read_text()), ('d35_probe.py', (ROOT / 'posttraining/cells/d35_probe.py').read_text())):
        exec(compile(source, name, 'exec'), ns)
    seen = {'clones': [], 'rollouts': [], 'grades': [], 'server': 0}

    class Server:
        def __init__(self, *args, **kwargs):
            seen['server'] += 1
            self.server, self.base_model = object(), 'm'

        def start(self):
            return self

        def stop(self):
            pass

    def rollout(issue, box, client, limits, seed, policy, truncate, hint=None):
        seen['rollouts'].append((issue, hint, seed))
        first = sum(1 for r in seen['rollouts'] if r == (issue, hint, seed)) == 1
        sent_hint = 'pkg/m0.py' if leak and issue == 'issue 0' and hint is None and seed % 10 == 0 else hint
        message = ns['sg_user_message'](issue, sent_hint)
        stop = 'infra_error' if issue == 'issue 1' and hint is None and seed % 10 == 2 and first else 'model_stop'
        diff = f'diff --git a/{hint} b/{hint}\n--- a/{hint}\n+++ b/{hint}\n@@ -1 +1 @@\n-x\n+y\n' if hint else ''
        return {'stop': stop, 'infra_error': 'vllm went away' if stop == 'infra_error' else '', 'turns': [],
                'tool_calls': 1, 'new_tokens': 5, 'seed': seed, 'hint': hint, 'wall_seconds': 1.0, 'diff': diff,
                'diff_full': diff, 'user_sha256': hashlib.sha256(message.encode()).hexdigest()}

    def grade(task, patch, root, work, mode='chroot', timeout=900, label='model'):
        seen['grades'].append((task['instance_id'], label, Path(work).name))
        row = {'mode': label, 'resolved': label == 'gold' or (label == 'model' and bool(patch)), 'infra_error': '',
               'timed_out': False, 'seconds': 1}
        if label == 'model' and Path(work).name == 't2_B1':
            row.update(resolved=False, infra_error='grader: boom')
        return row

    def build(ts, layers, env, out):
        out['_errors'] = {}
        out.update({t['instance_id']: {'root': Path('/x'), 'user': (1, 1, '/home/n'), 'git': {}} for t in ts})
        out['_seconds'] = 0.1

    env = {'selected': selected, 'tasks': [{'instance_id': t['instance_id'], 'verdict': 'valid' if
                                            t['instance_id'] in selected else 'reference patch does not pass'}
                                           for t in tasks]}
    ns.update({'RlServer': Server, 'rl_model_path': lambda m: m, 'sg_probe_host': lambda p: {},
               'g10p_inputs': lambda: (Path('/nonexistent'), env), 'g10p_build_roots': build,
               'g10p_gate': lambda r: {'ok': True}, 'sg_clone_root': lambda src, dst, owner=None:
               seen['clones'].append(Path(dst)), 'sg_kill_root': lambda r: 0, 'SgSandbox': lambda *a, **k: None,
               'sg_rollout': rollout, 'sg_grade': grade, 'G10P_MIN_FREE_GIB': 0,
               'G10P_SCRATCH': tmp_path / 'scratch', '_seen': seen})
    return ns


def table():
    spec = importlib.util.spec_from_file_location('d35_table', ROOT / 'posttraining' / 'swegym' / 'd35_table.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cell_retries_keeps_evidence_and_logs_enough_to_rebuild_the_table(tmp_path, monkeypatch, capsys):
    ns = cell(tmp_path, monkeypatch, frozen_tasks(4), selected=['t0', 't1', 't2'])
    result = ns['d35_run']()
    log = capsys.readouterr().out
    out = tmp_path / 'work' / 'd35_out' / 'trajectories'

    assert result['retried'] == {'t1#A2': 'rerun', 't2#B1': 'regrade'}
    assert sum(1 for r in ns['_seen']['rollouts'] if r == ('issue 1', None, 351_012)) == 2  # same input and seed
    assert json.loads((out / 't1' / 'A2_attempt0.json').read_text())['stop'] == 'infra_error'
    rerun = json.loads((out / 't1' / 'A2.json').read_text())
    assert (rerun['stop'], rerun['rerun'], rerun['verified']) == ('model_stop', True, True)
    regraded = json.loads((out / 't2' / 'B1.json').read_text())
    assert regraded['regraded'] and regraded['first_grade']['infra_error'] and regraded['reward'] == 1

    clones = [p.name for p in ns['_seen']['clones']]
    assert len(clones) == 25 and len(set(clones)) == 25  # 24 runs and the rerun, each in its own root
    assert all(re.fullmatch(r'[0-9a-f]{12}', name) for name in clones)  # the arm is not in the host path

    rows = result['rows']
    assert [r['instance_id'] for r in rows] == ['t0', 't1', 't2', 't3']
    assert [r['complete'] for r in rows] == [True, True, True, False]
    assert rows[3]['control_offline'].startswith('not selected in D35-ENV') and rows[3]['verified'] == 0
    assert [(r['a_pass'], r['b_pass'], r['b_ref_modified']) for r in rows[:3]] == [(0, 4, 4)] * 3
    assert result['prompt_check'] == {'checked': 24, 'mismatches': []}
    assert result['decision']['primary']['decision'] == 'insufficient'  # 3 complete tasks < 24

    starts = [json.loads(line.split('D35_START ', 1)[1]) for line in log.splitlines() if 'D35_START ' in line]
    assert sorted(starts[0]['run_order']) == ['t0', 't1', 't2'] and len(starts[0]['tasks']) == 4
    assert sum('D35_CONTROL ' in line for line in log.splitlines()) == 4
    rebuilt = table().rows_from_log(log)
    assert rebuilt == rows == table().logged_rows(log)


def test_a_hint_in_an_arm_a_message_voids_the_run(tmp_path, monkeypatch, capsys):
    ns = cell(tmp_path, monkeypatch, frozen_tasks(3), selected=['t0', 't1', 't2'], leak=True)
    result = ns['d35_run']()
    log = capsys.readouterr().out
    assert result['prompt_check']['mismatches'] == ['t0 A#0'] and result['invalid']
    assert result['decision']['primary']['decision'] == 'invalid'
    assert table().report(table().rows_from_log(log))['primary']['decision'] == 'invalid'


def test_an_environment_output_from_another_experiment_stops_before_vllm(tmp_path, monkeypatch):
    ns = cell(tmp_path, monkeypatch, frozen_tasks(3), selected=['pydantic__pydantic-6111'])
    with pytest.raises(AssertionError, match='D35-ENV'):
        ns['d35_run']()
    assert ns['_seen']['server'] == 0


def test_a_regrade_is_skipped_when_a_full_grading_no_longer_fits(tmp_path, monkeypatch):
    ns = cell(tmp_path, monkeypatch, frozen_tasks(1), selected=['t0'])
    ns['SESSION_DEADLINE'] = time.monotonic() + ns['G10P_GRADE_TIMEOUT']
    traj = {'arm': 'B', 'sample': 1, 'verified': False, 'reward': 0}
    assert ns['d35_regrade'](frozen_tasks(1)[0], traj, {'root': Path('/x')})['regrade_skipped']
    assert ns['_seen']['grades'] == [] and traj['verified'] is False
