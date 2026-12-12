"""Statistics and figures for the D18 failure analysis (input: extract.py's runs.json, plus the two log extracts).

Units: one run per task (44 OOD-45 tasks, one run each for E4B in D18 and 31B in D13). Paired by task.
Failure classes (first match wins): empty patch; module destroyed by a write_file overwrite (collection ImportError);
collection error; 31B (D13) also failed the task; wrong behaviour in a source file that 31B's passing patch changed;
wrong behaviour in other files only.
Usage:
    uv run --with scipy --with matplotlib python -I runs/d18/failure_analysis/analysis.py \
        runs/d18/failure_analysis/runs.json runs/d13/version19_log_extract.txt runs/d18/failure_analysis
"""
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

CLASSES = ['empty patch', 'module overwritten', 'collection error', '31B also failed',
           'wrong behaviour, same file as 31B', 'wrong behaviour, other file']


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(p, 3), round(centre - half, 3), round(centre + half, 3)]


def load_d13(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#') or '|' not in line:
            continue
        fields = line.split('|')[0].split()
        rows[fields[0]] = {'status': fields[1], 'calls': int(fields[2]), 'wall': float(fields[3])}
    return rows


def failure_class(r):
    if r['empty_patch']:
        return CLASSES[0]
    if r['source_overwrites'] and r['grader']['import_or_collection_error']:
        return CLASSES[1]
    if r['status'] == 'collection_error':
        return CLASSES[2]
    if r['d13_status'] != 'passed':
        return CLASSES[3]
    if r['same_files_as_d13']:
        return CLASSES[4]
    return CLASSES[5]


def main(runs_path, d13_path, out):
    out = Path(out)
    rows = json.loads(Path(runs_path).read_text())
    d13 = load_d13(d13_path)
    passed = [r for r in rows if r['status'] == 'passed']
    failed = [r for r in rows if r['status'] != 'passed']
    for r in failed:
        r['class'] = failure_class(r)
    p13 = {t for t, v in d13.items() if v['status'] == 'passed'}
    p18 = {r['task'] for r in passed}
    b, c = len(p18 - p13), len(p13 - p18)
    calls = [(r['calls'], d13[r['task']]['calls']) for r in rows]
    walls = [(r['wall'], d13[r['task']]['wall']) for r in rows]
    near = [r for r in failed if (r['grader']['failed_tests'] or 0) and r['grader']['failed_tests'] <= 2]
    local_env = sum(1 for r in rows if r['last_test_after_edit_failed'])
    report = {
        'tasks': len(rows),
        'e4b_passed_ci': wilson(len(passed), len(rows)), 'd13_31b_passed_ci': wilson(len(p13), len(rows)),
        'paired': {'both': len(p13 & p18), 'e4b_only': sorted(p18 - p13), 'only_31b': c,
                   'exact_mcnemar_p': stats.binomtest(b, b + c, 0.5).pvalue},
        'failure_classes': {k: sorted(r['task'] for r in failed if r['class'] == k) for k in CLASSES},
        'near_misses_le_2_hidden_failures': len(near),
        'calls_median_e4b_31b': [statistics.median(x for x, _ in calls), statistics.median(y for _, y in calls)],
        'calls_wilcoxon_p': stats.wilcoxon([x for x, _ in calls], [y for _, y in calls]).pvalue,
        'wall_median_e4b_31b': [statistics.median(x for x, _ in walls), statistics.median(y for _, y in walls)],
        'wall_wilcoxon_p': stats.wilcoxon([x for x, _ in walls], [y for _, y in walls]).pvalue,
        'failed_calls_median': statistics.median(r['calls'] for r in failed),
        'runs_with_failing_local_test_after_last_edit': {'passed': sum(r['last_test_after_edit_failed'] for r in passed),
                                                         'failed': sum(r['last_test_after_edit_failed'] for r in failed),
                                                         'total': local_env},
        'source_overwrites': sorted(r['task'] for r in rows if r['source_overwrites']),
        'parser_or_edit_failures_in_empty_patches': {r['task']: r['failed_edits'] for r in failed if r['empty_patch']},
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=1))
    figures(out, failed, rows, d13)
    print(json.dumps(report, indent=1))


def figures(out, failed, rows, d13):
    fig_dir = out / 'figures'
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    counts = [sum(r['class'] == k for r in failed) for k in CLASSES]
    ax.barh(range(len(CLASSES)), counts, color=['#a0aec0', '#c53030', '#dd6b20', '#718096', '#2b6cb0', '#38a169'])
    for i, n in enumerate(counts):
        ax.text(n + 0.2, i, str(n), va='center', fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('E4B failures (26 of 44 OOD-45 tasks)')
    ax.set_title('First match wins; "same file" = a source file that 31B (D13) changed in its passing patch', fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-01-failure-classes.png', dpi=160)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    for ax, key, label in ((a, 'calls', 'tool calls per run'), (b, 'wall', 'seconds per run (agent + grading)')):
        for j, (name, colour) in enumerate((('E4B (D18)', '#2b6cb0'), ('31B (D13)', '#dd6b20'))):
            for k, outcome in enumerate(('passed', 'failed')):
                vals = [(r[key] if j == 0 else d13[r['task']][key]) for r in rows
                        if ((r['status'] == 'passed') if j == 0 else (d13[r['task']]['status'] == 'passed'))
                        == (outcome == 'passed')]
                x = j * 2.5 + k
                ax.scatter([x + (i % 7 - 3) * 0.04 for i in range(len(vals))], vals, s=9, color=colour,
                           alpha=0.8 if outcome == 'passed' else 0.4)
                ax.hlines(statistics.median(vals), x - 0.3, x + 0.3, color='black', lw=1)
        ax.set_xticks([0, 1, 2.5, 3.5], ['E4B\npassed', 'E4B\nfailed', '31B\npassed', '31B\nfailed'], fontsize=8)
        ax.set_ylabel(label)
    a.axhline(28, color='#c53030', ls=':', lw=0.8)
    a.text(3.9, 28.3, 'cap 28', fontsize=7, color='#c53030', ha='right')
    a.set_title('Black bars: medians. Same 44 tasks, one run each', fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-02-calls-and-time.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:4])
