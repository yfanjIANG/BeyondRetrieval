"""G10 report: the per-task table and totals from the GPU session's g10_out/g10_result.json.

Usage: python posttraining/swegym/g10_table.py runs/g10/bundle/g10_out/g10_result.json
       python posttraining/swegym/g10_table.py runs/g10/version52_log_extract.txt  (G10_ROW / G10_RESULT lines)

Totals follow EXPERIMENTS.md (G10 and the v2 frozen clauses): verified trajectories exclude infrastructure errors,
deadline skips and grading timeouts; an effective group is a task whose four runs are all verified, whose offline
control is valid, and whose rewards are mixed. Throughput is checked against clause 7 (300 evaluations in 8 node
hours need 37.5 graded trajectories per hour, before a 20% margin).
"""
import json
import sys
from pathlib import Path

CLAUSE7_EVALS = 300
CLAUSE7_HOURS = 8.0
MARGIN = 0.2
COLUMNS = ('task', 'rewards', 'succ', 'distinct succ', 'distinct', 'empty', 'mixed', 'max in', 'max turn out',
           'max traj out', 'wall mean/max s', 'grade max s', 'anomalies')


def anomalies(row: dict) -> str:
    """Environment anomalies of one task: unverified runs, grading timeouts, an invalid control, stop reasons."""
    notes = []
    if row['verified'] < len(row['rewards']):
        notes.append(f"unverified {len(row['rewards']) - row['verified']}")
    if row['grade_timeouts']:
        notes.append(f"grade timeout {row['grade_timeouts']}")
    if row.get('control_offline') not in ('valid', None):
        notes.append(f"control: {row['control_offline']}")
    if row.get('control_offline') is None:
        notes.append('control: not rerun')
    for stop in ('infra_error', 'deadline_skip', 'context_limit'):
        if row['stops'].get(stop):
            notes.append(f"{stop} {row['stops'][stop]}")
    return '; '.join(notes) or '-'


def table_rows(result: dict) -> list:
    out = []
    for row in result.get('rows', []):
        out.append((row['instance_id'], ''.join(str(r) for r in row['rewards']), row['successes'],
                    row['distinct_success_patches'], row['distinct_patches'], row['empty_patches'],
                    'yes' if row['mixed'] else 'no', row['max_prompt_tokens'], row['max_turn_output'],
                    row['max_traj_new_tokens'], f"{row['wall_mean']}/{row['wall_max']}", row['grade_max'],
                    anomalies(row)))
    return out


def totals(result: dict) -> dict:
    rows = result.get('rows', [])
    runs = sum(len(r['rewards']) for r in rows)
    verified = sum(r['verified'] for r in rows)
    effective = sum(bool(r['mixed']) and r.get('control_offline') == 'valid' for r in rows)
    hours = result.get('session_node_hours') or 0.0
    sampling = result.get('sampling_node_hours') or 0.0
    rate = verified / sampling if sampling else 0.0
    need = CLAUSE7_EVALS / CLAUSE7_HOURS * (1 + MARGIN)
    return {'tasks': len(rows), 'runs': runs, 'verified': verified, 'successes': sum(r['successes'] for r in rows),
            'tasks_with_success': sum(r['successes'] > 0 for r in rows), 'effective_groups': effective,
            'session_node_hours': hours, 'sampling_node_hours': sampling,
            'effective_groups_per_node_hour': round(effective / hours, 2) if hours else None,
            'verified_per_sampling_hour': round(rate, 1),
            'clause7_needed_per_hour': need,
            'hours_for_300_evals': round(CLAUSE7_EVALS / rate * (1 + MARGIN), 2) if rate else None}


def markdown(result: dict) -> str:
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in table_rows(result)]
    lines.append('')
    lines += [f'- {k}: {v}' for k, v in totals(result).items()]
    return '\n'.join(lines)


def from_log(text: str) -> dict:
    """A result dict rebuilt from a run log: every 'G10_ROW {json}' line is a row; the last 'G10_RESULT {json}' line
    gives the node-hours. Lines may carry the viewer's time and line-number prefix."""
    result = {'rows': []}
    for line in text.splitlines():
        for tag in ('G10_ROW ', 'G10_RESULT '):
            at = line.find(tag)
            if at < 0:
                continue
            payload = json.loads(line[at + len(tag):].strip())
            if tag == 'G10_ROW ':
                result['rows'].append(payload)
            else:
                result.update({k: payload.get(k) for k in ('sampling_node_hours', 'session_node_hours', 'stop')})
    return result


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2])
        return 2
    text = Path(argv[1]).read_text(encoding='utf-8')
    result = json.loads(text) if text.lstrip().startswith('{') else from_log(text)
    print(markdown(result))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
