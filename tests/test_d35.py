"""Offline tests for posttraining/swegym/d35_lib.py (D35: file hint vs no hint): reference-file diagnostics, job order,
the prompt integrity check, the per-task rows, and the pre-registered paired decision rule."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining' / 'swegym'))
from load import SG_ORDER, sg_namespace  # noqa: E402

NS = sg_namespace(SG_ORDER + ('d35_lib.py',))
REF = 'src/pkg/mod.py'


def tool(name, **args):
    return {'function': {'name': name, 'arguments': json.dumps(args)}}


def traj(calls=(), changed=()):
    patch = ''.join(f'diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-x\n+y\n' for p in changed)
    return {'turns': [{'tool_calls': list(calls)}], 'diff': patch}


def read(command, path=REF):
    return NS['d35_ref_touch'](traj([tool('run_command', command=command)]), path)['ref_read']


def test_ref_touch_separates_modified_from_read():
    t = traj([tool('read_file', filepath='/testbed/src/pkg/mod.py')])
    assert NS['d35_ref_touch'](t, REF) == {'ref_modified': False, 'ref_read': True, 'files_changed': 0}
    t = traj([tool('edit_file', filepath='src/pkg/mod.py', old_string='a', new_string='b')], changed=[REF])
    assert NS['d35_ref_touch'](t, REF) == {'ref_modified': True, 'ref_read': True, 'files_changed': 1}
    t = traj([tool('run_command', command='grep -n Model pkg/mod.py')], changed=['src/pkg/other.py'])
    assert NS['d35_ref_touch'](t, REF) == {'ref_modified': False, 'ref_read': True, 'files_changed': 1}
    t = traj([tool('run_command', command='git grep -n mod_helper'), tool('read_file', filepath='src/pkg/model.py')])
    assert NS['d35_ref_touch'](t, REF)['ref_read'] is False
    bad = {'turns': [{'tool_calls': [{'function': {'name': 'read_file', 'arguments': 'not json'}}]}], 'diff': ''}
    assert NS['d35_ref_touch'](bad, REF)['ref_read'] is False


def test_file_name_alone_counts_as_a_read_only_without_another_directory_before_it():
    ref = 'hydra/_internal/utils.py'
    assert read('cd hydra/_internal && cat utils.py', ref) and read('sed -n 1,40p ./utils.py', ref)
    assert not read('cat hydra/core/utils.py', ref)
    assert not read('cat tests/test_utils.py', ref) and not read('python -m my-utils.py', ref)


def test_jobs_keep_the_eight_runs_of_a_task_together_with_both_arms_side_by_side():
    tasks = [{'instance_id': 'x'}, {'instance_id': 'y'}]
    jobs = NS['d35_jobs'](tasks, 2)
    assert [(t['instance_id'], arm, k) for t, arm, k in jobs] == [
        ('x', 'A', 0), ('x', 'B', 0), ('x', 'A', 1), ('x', 'B', 1),
        ('y', 'A', 0), ('y', 'B', 0), ('y', 'A', 1), ('y', 'B', 1)]


def test_seeded_job_order_mixes_repositories_and_is_reproducible():
    tasks = [{'instance_id': f'{repo}-{i}'} for repo in 'abcd' for i in range(8)]
    order = [t['instance_id'] for t, arm, k in NS['d35_jobs'](tasks, 4, seed=351_000)][::8]
    assert order == [t['instance_id'] for t, arm, k in NS['d35_jobs'](tasks, 4, seed=351_000)][::8]
    assert sorted(order) == sorted(t['instance_id'] for t in tasks) and order != [t['instance_id'] for t in tasks]
    assert {i[0] for i in order[:8]} == set('abcd')  # the first quarter already covers every repository
    assert [t['instance_id'] for t in tasks] == [f'{repo}-{i}' for repo in 'abcd' for i in range(8)]  # input untouched


def test_prompt_check_flags_a_hint_reaching_arm_a():
    issue = {'x': 'it breaks'}
    hint = {'x': 'src/pkg/mod.py'}
    sha = NS['d35_user_sha']
    ok = [{'instance_id': 'x', 'arm': 'A', 'user_sha256': sha('it breaks', None)},
          {'instance_id': 'x', 'arm': 'B', 'user_sha256': sha('it breaks', 'src/pkg/mod.py')},
          {'instance_id': 'x', 'arm': 'A', 'user_sha256': None, 'stop': 'deadline_skip'}]
    assert NS['d35_prompt_check'](ok, issue, hint) == {'checked': 2, 'mismatches': []}
    leaked = ok[:1] + [{'instance_id': 'x', 'arm': 'A', 'sample': 1, 'user_sha256': sha('it breaks', 'src/pkg/mod.py')}]
    assert NS['d35_prompt_check'](leaked, issue, hint)['mismatches'] == ['x A#1']
    assert [NS['d35_prompt_ok'](t, 'it breaks', 'src/pkg/mod.py') for t in leaked] == [True, False]
    assert NS['d35_prompt_ok']({'arm': 'B', 'user_sha256': sha('it breaks', None)}, 'it breaks', 'src/pkg/mod.py') is False


def task(a, b, a_ref=0, complete=True, mismatches=0):
    return {'instance_id': 't', 'a_pass': a, 'b_pass': b, 'a_rewards': [1] * a + [0] * (4 - a),
            'b_rewards': [1] * b + [0] * (4 - b), 'a_ref_modified': a_ref, 'complete': complete,
            'prompt_mismatches': mismatches}


def test_decision_go_requires_five_b_only_tasks_and_a_sign_test():
    rows = [task(0, 2)] * 5 + [task(0, 0)] * 25
    out = NS['d35_decide'](rows)
    assert (out['b_only'], out['a_only'], out['decision']) == (5, 0, 'go')
    assert abs(out['sign_p'] - 1 / 32) < 1e-12 and out['b_only_a_never_modified'] == 5
    assert NS['d35_decide']([task(0, 1)] * 6 + [task(1, 0)] + [task(0, 0)] * 23)['decision'] == 'undecided'  # p=0.0625


def test_decision_reports_the_single_run_success_rate_of_each_arm():
    out = NS['d35_decide']([task(1, 2)] * 2 + [task(0, 0)] * 23 + [task(4, 4, complete=False)])
    assert out['a_runs'] == 100 and out['a_run_rate'] == 2 / 100 and out['b_run_rate'] == 4 / 100


def test_decision_marks_go_without_localization_when_a_already_edited_the_file():
    out = NS['d35_decide']([task(0, 1, a_ref=3)] * 4 + [task(0, 1)] * 2 + [task(0, 0)] * 24)
    assert out['decision'] == 'go_not_localization' and out['b_only_a_never_modified'] == 2


def test_decision_not_suitable_when_b_solves_two_or_fewer():
    assert NS['d35_decide']([task(0, 1)] * 2 + [task(0, 0)] * 28)['decision'] == 'not_suitable'
    assert NS['d35_decide']([task(1, 1)] * 2 + [task(0, 0)] * 28)['decision'] == 'not_suitable'


def test_too_few_complete_tasks_is_insufficient_never_not_suitable():
    assert NS['d35_decide']([])['decision'] == 'insufficient'
    assert NS['d35_decide']([task(0, 4, complete=False)] * 30)['decision'] == 'insufficient'
    rows = [task(0, 0)] * 23 + [task(0, 0, complete=False)] * 7
    assert NS['d35_decide'](rows)['decision'] == 'insufficient'
    enough = [task(0, 0)] * 24 + [task(0, 0, complete=False)] * 6
    assert NS['d35_decide'](enough)['decision'] == 'not_suitable'  # 24 complete tasks are enough


def test_a_wrong_first_message_voids_the_decision():
    rows = [task(0, 2)] * 6 + [task(0, 0)] * 23 + [task(0, 0, complete=False, mismatches=1)]
    out = NS['d35_decide'](rows)
    assert out['decision'] == 'invalid' and out['prompt_mismatches'] == 1 and out['b_only'] == 6


def test_incomplete_tasks_leave_the_table_and_the_robust_rule_needs_two_passes():
    rows = [task(0, 1)] * 5 + [task(0, 4, complete=False)] + [task(0, 0)] * 24
    out = NS['d35_decide'](rows)
    assert out['tasks'] == 29 and out['excluded_incomplete'] == 1 and out['b_only'] == 5
    assert NS['d35_decide'](rows, min_pass=2)['b_only'] == 0


def run_rec(arm, k, reward=0, verified=True, ref=False, empty=False, stop='model_stop', grade=None, prompt_ok=True):
    return {'instance_id': 'x', 'arm': arm, 'sample': k, 'reward': reward, 'verified': verified, 'ref_modified': ref,
            'ref_read': ref, 'empty': empty, 'stop': stop, 'grade': grade or {}, 'prompt_ok': prompt_ok}


def test_row_counts_passes_and_reference_edits_per_arm():
    t = {'instance_id': 'x', 'repo': 'r', 'hint_path': REF}
    runs = [run_rec('A', 0, ref=True), run_rec('A', 1, empty=True), run_rec('B', 0, reward=1, ref=True),
            run_rec('B', 1)]
    row = NS['d35_row'](t, runs, {'verdict': 'valid'}, samples=2)
    assert (row['a_pass'], row['b_pass'], row['a_ref_modified'], row['a_empty'], row['complete']) == (0, 1, 1, 1, True)
    assert row['a_rewards'] == [0, 0] and row['b_rewards'] == [1, 0] and row['prompt_mismatches'] == 0
    assert NS['d35_row'](t, runs[:3], {'verdict': 'valid'}, samples=2)['complete'] is False
    assert NS['d35_row'](t, runs, {'verdict': 'reference patch does not pass'}, samples=2)['complete'] is False
    assert NS['d35_row'](t, runs, {}, samples=2)['control_offline'] is None
    runs[1] = run_rec('A', 1, verified=False, stop='infra_error')
    assert NS['d35_row'](t, runs, {'verdict': 'valid'}, samples=2)['complete'] is False
    runs[1] = run_rec('A', 1, prompt_ok=False)
    assert NS['d35_row'](t, runs, {'verdict': 'valid'}, samples=2)['prompt_mismatches'] == 1


def test_rows_cover_every_planned_task_and_keep_the_last_record_of_a_run():
    tasks = [{'instance_id': 'x', 'repo': 'r', 'hint_path': REF}, {'instance_id': 'y', 'repo': 'r', 'hint_path': REF}]
    first = dict(run_rec('A', 0, verified=False, stop='infra_error'), id='x#A0')
    runs = [first] + [dict(run_rec(a, 0, reward=int(a == 'B')), id=f'x#{a}0') for a in 'AB']
    rows = NS['d35_rows'](tasks, runs, {'x': {'verdict': 'valid'}}, samples=1)
    assert [r['instance_id'] for r in rows] == ['x', 'y']
    assert (rows[0]['complete'], rows[0]['b_pass'], rows[0]['verified']) == (True, 1, 2)
    assert (rows[1]['complete'], rows[1]['verified'], rows[1]['a_rewards']) == (False, 0, [])


def test_retry_kind_reruns_rollout_failures_and_regrades_grader_failures_only():
    kind = NS['d35_retry_kind']
    assert kind(run_rec('A', 0, verified=False, stop='infra_error')) == 'rerun'
    assert kind(run_rec('A', 0, verified=False, grade={'infra_error': 'grader: boom'})) == 'regrade'
    assert kind(run_rec('A', 0, verified=False, stop='deadline_skip')) is None
    assert kind(run_rec('A', 0, verified=False, grade={'timed_out': True})) is None
    assert kind(run_rec('A', 0)) is None


def load_table():
    import importlib.util
    spec = importlib.util.spec_from_file_location('d35_table', Path(__file__).resolve().parents[1] / 'posttraining'
                                                  / 'swegym' / 'd35_table.py')
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    return table


def log_lines(results, controls=None, skip=()):
    """A D35 log: D35_START, then a D35_TRAJ per run (results: task -> (A rewards, B rewards)), D35_CONTROL per task."""
    tasks = [{'instance_id': iid, 'repo': 'r', 'hint_path': REF} for iid in results]
    lines = ['600.0s 80 D35_START ' + json.dumps({'tasks': tasks, 'samples': 4, 'host': {}})]
    for iid, (a, b) in results.items():
        for k in range(4):
            for arm, rewards in (('A', a), ('B', b)):
                if (iid, arm, k) in skip:
                    continue
                rec = dict(run_rec(arm, k, reward=rewards[k]), id=f'{iid}#{arm}{k}', task=iid, files_changed=1)
                lines.append(f'900.0s 85 D35_TRAJ {json.dumps(rec)}')
    for iid in results:
        verdict = (controls or {}).get(iid, 'valid')
        lines.append(f'950.0s 86 D35_CONTROL {json.dumps({"task": iid, "verdict": verdict})}')
    return '\n'.join(lines)


def test_table_rebuilds_rows_from_run_lines_and_applies_both_rules():
    results = {f't{i}': ([0] * 4, [1, 1, 0, 0]) for i in range(5)}
    results.update({'u': ([0] * 4, [1, 0, 0, 0])}, **{f'n{i}': ([0] * 4, [0] * 4) for i in range(18)})
    table = load_table()
    rows = table.rows_from_log(log_lines(results) + '\n1300.0s 99 D35_RESULT {"session_node_hours": 1.1}')
    assert len(rows) == 24 and rows[0]['instance_id'] == 't0' and all(r['complete'] for r in rows)
    report = table.report(rows)
    assert report['primary']['decision'] == 'go' and report['primary']['b_only'] == 6
    assert report['robust']['b_only'] == 5
    md = table.markdown(rows)
    assert '| u | 0000 | 1000 |' in md and 'decision: go' in md and 'single-run rate A 0.000, B' in md


def test_table_uses_the_logged_rows_when_the_log_has_no_run_lines():
    table = load_table()
    full = log_lines({f't{i}': ([0] * 4, [1, 0, 0, 0]) for i in range(24)})
    rows = table.rows_from_log(full)
    logged = '\n'.join(f'3800.0s 300 D35_ROW {json.dumps(r)}' for r in rows)
    header = '# every D35_* line except the D35_TRAJ lines; use the D35_ROW lines\n'
    extract = header + '\n'.join(line for line in full.splitlines() if 'D35_TRAJ' not in line) + '\n' + logged
    assert table.table_rows(full + '\n' + logged) == (rows, 'rebuilt from D35_TRAJ / D35_CONTROL')
    assert table.table_rows(extract) == (rows, 'logged D35_ROW lines (no D35_TRAJ lines in this log)')
    assert table.report(table.table_rows(extract)[0])['primary']['decision'] == 'go'


def test_table_after_a_watchdog_stop_marks_unfinished_tasks_incomplete():
    results = {f't{i}': ([0] * 4, [1, 0, 0, 0]) for i in range(30)}
    table = load_table()
    text = log_lines(results, skip={(f't{i}', 'B', 3) for i in range(24, 30)})
    rows = table.rows_from_log(text)
    assert len(rows) == 30 and sum(r['complete'] for r in rows) == 24
    assert table.report(rows)['primary']['decision'] == 'go'
    text = log_lines(results, skip={(f't{i}', 'B', 3) for i in range(23, 30)})
    assert table.report(table.rows_from_log(text))['primary']['decision'] == 'insufficient'
    no_controls = '\n'.join(line for line in log_lines(results).splitlines() if 'D35_CONTROL' not in line)
    assert table.report(table.rows_from_log(no_controls))['primary']['decision'] == 'insufficient'
