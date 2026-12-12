"""Offline tests for posttraining/swegym/g10_table.py (the G10 report)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining' / 'swegym'))
import g10_table  # noqa: E402


def row(iid, rewards, verified, control='valid', mixed=None, timeouts=0, stops=None):
    return {'instance_id': iid, 'repo': 'r', 'rewards': rewards, 'successes': sum(rewards),
            'distinct_success_patches': sum(rewards), 'distinct_patches': 4, 'empty_patches': 0,
            'mixed': (len(set(rewards)) > 1 and verified == len(rewards)) if mixed is None else mixed,
            'max_prompt_tokens': 1, 'max_turn_output': 1, 'max_traj_new_tokens': 1, 'wall_mean': 1.0,
            'wall_max': 1.0, 'grade_max': 1.0, 'grade_timeouts': timeouts, 'stops': stops or {'model_stop': 4},
            'verified': verified, 'control_offline': control}


def test_effective_groups_need_mixed_verified_and_valid_control():
    result = {'session_node_hours': 2.0, 'sampling_node_hours': 1.0,
              'rows': [row('a', [1, 0, 0, 0], 4), row('b', [1, 0, 0, 0], 4, control='reference patch does not pass'),
                       row('c', [1, 0, 0, 0], 3, timeouts=1), row('d', [0, 0, 0, 0], 4)]}
    t = g10_table.totals(result)
    assert (t['runs'], t['verified'], t['successes'], t['effective_groups']) == (16, 15, 3, 1)
    assert t['effective_groups_per_node_hour'] == 0.5
    assert t['verified_per_sampling_hour'] == 15.0 and t['hours_for_300_evals'] == 24.0


def test_anomalies_name_unverified_runs_and_invalid_controls():
    r = row('x', [0, 0, 0, 0], 2, control=None, timeouts=1, stops={'infra_error': 2, 'model_stop': 2})
    assert g10_table.anomalies(r) == 'unverified 2; grade timeout 1; control: not rerun; infra_error 2'
    assert g10_table.anomalies(row('y', [1, 0, 1, 0], 4)) == '-'


def test_from_log_reads_rows_and_node_hours():
    import json
    rows = [row('a', [1, 0, 0, 0], 4), row('b', [0, 0, 0, 0], 4)]
    text = '\n'.join([f'801.2s\t90\tG10_ROW {json.dumps(r)}' for r in rows]
                     + ['900.0s\t95\tG10_TRAJ {"id": "a#0"}',
                        '950.1s\t99\tG10_RESULT {"stop": null, "sampling_node_hours": 0.5, "session_node_hours": 1.2}'])
    result = g10_table.from_log(text)
    assert [r['instance_id'] for r in result['rows']] == ['a', 'b']
    assert (result['sampling_node_hours'], result['session_node_hours']) == (0.5, 1.2)


def test_markdown_has_one_line_per_task():
    text = g10_table.markdown({'rows': [row('a', [1, 0, 0, 0], 4)], 'session_node_hours': 0})
    assert text.count('\n| a |') == 1 and '- effective_groups: 1' in text
