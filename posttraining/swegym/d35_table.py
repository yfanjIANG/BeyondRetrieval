"""D35 report: the paired per-task table and the pre-registered decision from a D35 run log (EXPERIMENTS.md, D35).

Usage: python posttraining/swegym/d35_table.py runs/d35/<version>_log_extract.txt

Rebuilds the rows from the run log alone, so it also works after a watchdog stop that left no D35_ROW lines: the
planned tasks from D35_START, the last D35_TRAJ line of every run (a rerun or regrade logs the same id again) and the
offline control verdicts from D35_CONTROL. A task with a missing run or control is incomplete. Then applies d35_decide
twice: primary (a task is solved by an arm when at least 1 of its 4 runs passes) and robustness (at least 2 of 4).
If the log has D35_ROW lines, they must equal the rebuilt rows. A log without D35_TRAJ lines (an extract) uses its
D35_ROW lines as they were logged.
"""
import json
import sys
from pathlib import Path

_ns = {}
exec(compile((Path(__file__).resolve().parent / 'd35_lib.py').read_text(encoding='utf-8'), 'd35_lib.py', 'exec'), _ns)
d35_decide, d35_rows = _ns['d35_decide'], _ns['d35_rows']
COLUMNS = ('task', 'A runs', 'B runs', 'A edited ref', 'A read ref', 'B edited ref', 'empty A/B', 'control', 'in table')


def tagged(text: str, tag: str) -> list:
    """The JSON payloads of the log lines `<time> <n> TAG {...}`; other mentions of the tag (comments) are skipped."""
    out = []
    for line in text.splitlines():
        at = line.find(tag + ' {')
        if at >= 0:
            out.append(json.loads(line[at + len(tag) + 1:].strip()))
    return out


def rows_from_log(text: str) -> list:
    starts = tagged(text, 'D35_START')
    if not starts:
        return []
    start = starts[-1]
    runs = [dict(r, instance_id=r['task']) for r in tagged(text, 'D35_TRAJ')]
    controls = {c['task']: c for c in tagged(text, 'D35_CONTROL')}
    return d35_rows(start['tasks'], runs, controls, start['samples'])


def logged_rows(text: str) -> list:
    return tagged(text, 'D35_ROW')


def table_rows(text: str) -> tuple:
    """(rows, source): rebuilt from the run lines when the log has them, else the D35_ROW lines the cell logged (an
    extract such as runs/d35/version56_log_extract.txt keeps the rows but not the 208 run lines)."""
    if tagged(text, 'D35_TRAJ'):
        return rows_from_log(text), 'rebuilt from D35_TRAJ / D35_CONTROL'
    return logged_rows(text), 'logged D35_ROW lines (no D35_TRAJ lines in this log)'


def report(rows: list) -> dict:
    return {'primary': d35_decide(rows), 'robust': d35_decide(rows, min_pass=2)}


def markdown(rows: list) -> str:
    def runs(values):
        return ''.join(str(v) for v in values)

    def rate(value):
        return 'n/a' if value is None else f'{value:.3f}'

    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    for r in rows:
        lines.append(f"| {r['instance_id']} | {runs(r['a_rewards'])} | {runs(r['b_rewards'])} | {r['a_ref_modified']} | "
                     f"{r['a_ref_read']} | {r['b_ref_modified']} | {r['a_empty']}/{r['b_empty']} | "
                     f"{r['control_offline']} | {'yes' if r['complete'] else 'no'} |")
    for name, out in report(rows).items():
        lines += ['', f"**{name}** (solved = at least {out['min_pass']} of 4): tasks {out['tasks']} "
                      f"(excluded incomplete {out['excluded_incomplete']}); both {out['both']}, only A {out['a_only']}, "
                      f"only B {out['b_only']}, neither {out['neither']}; sign test p = {out['sign_p']:.4f}; "
                      f"B-only tasks where A never edited the reference file: {out['b_only_a_never_modified']}; "
                      f"single-run rate A {rate(out['a_run_rate'])}, B {rate(out['b_run_rate'])}; "
                      f"wrong first messages {out['prompt_mismatches']}; decision: {out['decision']}"]
    return '\n'.join(lines)


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2])
        return 2
    text = Path(argv[1]).read_text(encoding='utf-8')
    rows, source = table_rows(text)
    logged = logged_rows(text)
    if logged and logged != rows:
        print('WARNING: the D35_ROW lines differ from the rows rebuilt from D35_TRAJ / D35_CONTROL.')
    print(f'Rows: {source}.\n')
    print(markdown(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
