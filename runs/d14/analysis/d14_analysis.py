"""D14 analysis: A08 on T14 (20 hard public tasks), one run per task.

Reads the Kaggle log extract of Version 21 and the public task file (reference patch files and sizes, statement
length). Compares the files each run changed with the reference patch's source files, splits outcomes by statement
length and repository, states the power of later paired comparisons, and draws two figures.
Usage:
    uv run --with scipy --with matplotlib python -I runs/d14/analysis/d14_analysis.py \
        runs/d14/version21_log_extract.txt data/public/tasks.jsonl scripts/select_hard_taskset.py runs/d14/analysis
"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

CALL_CAP, TIME_CAP, SHORT_WORDS = 28, 480.0, 15
D13_A08 = (37, 44)  # D13: A08 on the 44 OOD-45 tasks, for the difficulty contrast


def load_selector(path):
    spec = importlib.util.spec_from_file_location('select_hard_taskset', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_extract(path):
    runs = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#') or ' | ' not in line:
            continue
        head, files, _ = line.split(' | ')
        task, status, calls, wall, *_ = head.split()
        runs[task] = {'status': status, 'passed': status == 'passed', 'calls': int(calls), 'wall': float(wall),
                      'files': json.loads(files.replace("'", '"'))}
    return runs


def wilson(k, n, z=1.959964):
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)


def outcome_class(run, gold):
    source = [f for f in run['files'] if f in gold or (f.endswith('.py') and '/' in f)]
    if run['passed']:
        return 'passed'
    if not source:
        return 'no source change'
    if run['status'] in ('collection_error', 'setup_error'):
        return 'tests cannot be collected or set up'
    if run['status'] == 'not_verified':
        return 'not graded (time cap or hanging test)'
    return 'tests fail'


def coverage_class(touched, gold):
    if touched == len(gold):
        return 'all reference files'
    return 'some reference files' if touched else 'no reference file'


def main(extract, tasks_path, selector_path, out):
    out = Path(out)
    sel = load_selector(selector_path)
    tasks = {t['instance_id']: t for t in sel.load_public_tasks(tasks_path)}
    runs = read_extract(extract)
    assert list(runs) == sel.T14
    per_task = {}
    for task_id, run in runs.items():
        changed = sel.changed_lines(tasks[task_id]['patch'])
        gold = {f for f in changed if f.endswith('.py') and not sel.NON_SOURCE.search(f)}
        touched = len(gold & set(run['files']))
        per_task[task_id] = {
            **run, 'repo': task_id.split('_')[0], 'gold_files': len(gold), 'gold_lines': sum(changed[f] for f in gold),
            'touched': touched, 'coverage': coverage_class(touched, gold), 'outcome': outcome_class(run, gold),
            'words': len(tasks[task_id]['problem_statement'].split()),
        }
    rows = list(per_task.values())
    k, n = sum(r['passed'] for r in rows), len(rows)
    short = [r for r in rows if r['words'] <= SHORT_WORDS]
    long_ = [r for r in rows if r['words'] > SHORT_WORDS]
    fastapi = [r for r in rows if r['repo'] == 'fastapi']
    rich = [r for r in rows if r['repo'] == 'rich']
    multi = [r for r in rows if r['gold_files'] > 1]
    count = lambda xs, key: {v: sum(r[key] == v for r in xs) for v in sorted({r[key] for r in xs})}
    sign = []
    for losses in range(k + 1):
        need = next((w for w in range(n - k + 1) if w + losses and stats.binomtest(w, w + losses, 0.5).pvalue < 0.05), None)
        sign.append({'losses': losses, 'wins_needed': need})
    report = {
        'overall': {'resolved': k, 'tasks': n, 'wilson_95': wilson(k, n)},
        'by_repo': {'fastapi': [sum(r['passed'] for r in fastapi), len(fastapi)],
                    'rich': [sum(r['passed'] for r in rich), len(rich)],
                    'fisher_p': round(stats.fisher_exact([[sum(r['passed'] for r in fastapi), len(fastapi) - sum(r['passed'] for r in fastapi)],
                                                          [sum(r['passed'] for r in rich), len(rich) - sum(r['passed'] for r in rich)]]).pvalue, 3)},
        'by_statement': {f'le{SHORT_WORDS}_words': [sum(r['passed'] for r in short), len(short)],
                         f'gt{SHORT_WORDS}_words': [sum(r['passed'] for r in long_), len(long_)],
                         'fisher_p': round(stats.fisher_exact([[sum(r['passed'] for r in short), len(short) - sum(r['passed'] for r in short)],
                                                               [sum(r['passed'] for r in long_), len(long_) - sum(r['passed'] for r in long_)]]).pvalue, 3)},
        'outcomes': count(rows, 'outcome'),
        'multi_file_coverage': count(multi, 'coverage'),
        'multi_file_tasks': len(multi),
        'caps': {'call_cap_runs': sum(r['calls'] >= CALL_CAP for r in rows),
                 'over_time_cap': sum(r['wall'] > TIME_CAP for r in rows),
                 'mean_wall': round(statistics.mean(r['wall'] for r in rows), 1),
                 'median_wall': statistics.median(r['wall'] for r in rows)},
        'difficulty_vs_d13': {'d13_a08': list(D13_A08), 'd14_a08': [k, n],
                              'fisher_p': stats.fisher_exact([[D13_A08[0], D13_A08[1] - D13_A08[0]], [k, n - k]]).pvalue},
        'paired_sign_test': sign,
        'per_task': per_task,
    }
    (out / 'd14_summary.json').write_text(json.dumps(report, indent=1))
    figures(out, rows)
    print(json.dumps({key: value for key, value in report.items() if key != 'per_task'}, indent=1))


def figures(out, rows):
    fig_dir = out / 'figures'
    fig_dir.mkdir(exist_ok=True)
    colours = {'passed': '#2f855a', 'tests fail': '#c53030', 'tests cannot be collected or set up': '#dd6b20',
               'not graded (time cap or hanging test)': '#805ad5', 'no source change': '#718096'}
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for outcome, colour in colours.items():
        pts = [r for r in rows if r['outcome'] == outcome]
        ax.scatter([max(r['words'], 1) for r in pts], [r['touched'] / r['gold_files'] for r in pts], s=[30 + 12 * r['gold_files'] for r in pts],
                   color=colour, alpha=0.8, label=f'{outcome} ({len(pts)})', edgecolor='white', linewidth=0.5)
    ax.axvline(SHORT_WORDS, color='#888', ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_xlabel('problem statement length, words (log scale)')
    ax.set_ylabel('share of reference source files the run changed')
    ax.set_ylim(-0.08, 1.08)
    ax.set_title('D14: A08 on T14 (20 hard public tasks), one run each; marker size = reference source files', fontsize=9)
    ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-01-outcome-by-statement-and-coverage.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for outcome, colour in colours.items():
        pts = [r for r in rows if r['outcome'] == outcome]
        ax.scatter([r['calls'] for r in pts], [r['wall'] for r in pts], color=colour, label=outcome, alpha=0.85)
    ax.axvline(CALL_CAP, color='#888', ls=':', lw=1)
    ax.axhline(TIME_CAP, color='#888', ls=':', lw=1)
    ax.set_xlabel('tool calls (cap 28)')
    ax.set_ylabel('wall time, s (agent cap 480 s)')
    ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-02-calls-and-time.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:5])
