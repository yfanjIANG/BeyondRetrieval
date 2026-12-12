"""D20 analysis: run-to-run noise of A18 (Gemma 4 E4B) on the 44 OOD-45 tasks.

Inputs are the Kaggle log extracts of D18 (Version 23) and D20 (Version 25), two runs of the identical
configuration, plus D13 (Version 19, A08 on 31B) as the per-task reference. Unit: one run per task per version.
Reports the concordance table, exact McNemar, the implied noise of a single run, the false-positive rate and
power of the pre-registered D19 rule by simulation, behavioural stability (calls, time, files), and three figures.
Usage:
    uv run --with scipy --with matplotlib python -I runs/d20/analysis/d20_analysis.py \
        runs/d18/version23_log_extract.txt runs/d20/version25_log_extract.txt \
        runs/d13/version19_log_extract.txt runs/d20/analysis
"""
import json
import math
from collections import Counter
import random
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

SIMS, SEED = 20000, 0
NOT_GRADED = {'not_verified', 'collection_error', 'setup_error'}


def read_extract(path):
    runs = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#') or ' | ' not in line:
            continue
        head, files, code = line.split(' | ')
        task, status, calls, wall, first, parse, _ = head.split()
        runs[task] = {'status': status, 'passed': status == 'passed', 'calls': int(calls), 'wall': float(wall),
                      'first_edit': None if first == 'None' else int(first), 'parser_errors': int(parse),
                      'files': json.loads(files.replace("'", '"')), 'code': code}
    return runs


def repo_of(task):
    return re.sub(r'_\d+$', '', task)


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)


def rule_fires(wins, losses):
    """Pre-registered D19 main rule: no regression and >= 6 wins, or <= 2 regressions and >= 8 wins."""
    return (losses == 0 and wins >= 6) or (losses <= 2 and wins >= 8)


def beta_fit(ks):
    """Method-of-moments beta-binomial fit (n = 2) to per-task pass counts; returns alpha, beta, rho."""
    xs = [k / 2 for k in ks]
    mu, var = statistics.mean(xs), statistics.pvariance(xs)
    rho = 2 * var / (mu * (1 - mu)) - 1
    rho = min(max(rho, 1e-3), 0.999)
    total = 1 / rho - 1
    return mu * total, (1 - mu) * total, rho


def simulate(ks, alpha, beta, scenario, rng):
    """One simulated D19 pair under the per-task posterior Beta(alpha + k, beta + 2 - k)."""
    ps = [rng.betavariate(alpha + k, beta + 2 - k) for k in ks]
    kind, size = scenario
    if kind == 'fixed':  # the treatment arm turns `size` of the twice-failed tasks into reliable passes
        idx = [i for i, k in enumerate(ks) if k == 0]
        chosen = set(rng.sample(idx, size))
        qs = [0.9 if i in chosen else p for i, p in enumerate(ps)]
    elif kind == 'diffuse':  # logit shift calibrated so the expected gain over all tasks is `size`
        lo, hi = 0.0, 10.0
        for _ in range(40):
            mid = (lo + hi) / 2
            gain = sum(1 / (1 + math.exp(-(math.log(p / (1 - p)) + mid))) - p for p in ps)
            lo, hi = (mid, hi) if gain < size else (lo, mid)
        qs = [1 / (1 + math.exp(-(math.log(p / (1 - p)) + hi))) for p in ps]
    else:
        qs = ps
    a = [rng.random() < p for p in ps]
    b = [rng.random() < q for q in qs]
    wins = sum(1 for x, y in zip(a, b) if y and not x)
    losses = sum(1 for x, y in zip(a, b) if x and not y)
    return wins, losses, sum(b) - sum(a)


def main(d18_path, d20_path, d13_path, out):
    out = Path(out)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    d18, d20, d13 = read_extract(d18_path), read_extract(d20_path), read_extract(d13_path)
    tasks = sorted(d18, key=lambda t: (repo_of(t), t))
    assert set(d18) == set(d20) == set(d13) and len(tasks) == 44
    summary = {'tasks': len(tasks), 'sims': SIMS, 'seed': SEED}

    # 1. Passes and concordance.
    both = [t for t in tasks if d18[t]['passed'] and d20[t]['passed']]
    only18 = [t for t in tasks if d18[t]['passed'] and not d20[t]['passed']]
    only20 = [t for t in tasks if d20[t]['passed'] and not d18[t]['passed']]
    neither = [t for t in tasks if not d18[t]['passed'] and not d20[t]['passed']]
    n18, n20, nd = len(both) + len(only18), len(both) + len(only20), len(only18) + len(only20)
    mcnemar = stats.binomtest(len(only18), nd, 0.5).pvalue
    po = (len(both) + len(neither)) / 44
    pe = (n18 * n20 + (44 - n18) * (44 - n20)) / 44 ** 2
    summary['passes'] = {'D18': [n18, 44, *wilson(n18, 44)], 'D20': [n20, 44, *wilson(n20, 44)]}
    summary['concordance'] = {'both': both, 'D18_only': only18, 'D20_only': only20, 'neither': len(neither),
                              'discordant': [nd, 44, *wilson(nd, 44)], 'mcnemar_exact_p': round(mcnemar, 3),
                              'cohen_kappa': round((po - pe) / (1 - pe), 3)}
    # Model-free noise: E[discordant] = 2 * sum p(1-p); a single run's pass count has variance sum p(1-p).
    var_run = nd / 2
    summary['noise'] = {'single_run_sd_tasks': round(math.sqrt(var_run), 2),
                        'two_run_difference_sd_tasks': round(math.sqrt(2 * var_run), 2),
                        'observed_difference': n18 - n20}

    # 2. Per-task pass counts (0/1/2), beta-binomial fit, and the D19 rule by simulation.
    ks = [int(d18[t]['passed']) + int(d20[t]['passed']) for t in tasks]
    alpha, beta, rho = beta_fit(ks)
    summary['beta_binomial'] = {'alpha': round(alpha, 3), 'beta': round(beta, 3), 'rho': round(rho, 3),
                                'counts_0_1_2': [ks.count(0), ks.count(1), ks.count(2)]}
    rng = random.Random(SEED)
    scenarios = [('null', 0)] + [('fixed', m) for m in (1, 2, 3, 4, 5, 6, 8, 10)] + \
                [('diffuse', d) for d in (1, 2, 3, 4, 5, 6, 8)]
    rule = {}
    for sc in scenarios:
        fires, diffs, wins_l, loss_l = 0, [], [], []
        for _ in range(SIMS):
            w, l, diff = simulate(ks, alpha, beta, sc, rng)
            fires += rule_fires(w, l)
            diffs.append(diff)
            wins_l.append(w)
            loss_l.append(l)
        key = f'{sc[0]}_{sc[1]}'
        sign = sum(1 for w, l in zip(wins_l, loss_l) if w + l > 0 and stats.binomtest(w, w + l, 0.5, alternative='greater').pvalue < 0.05)
        rule[key] = {'rule_fires': round(fires / SIMS, 3), 'mean_gain': round(statistics.mean(diffs), 2),
                     'sign_test_fires': round(sign / SIMS, 3),
                     'net_gain_ge': {k: round(sum(d >= k for d in diffs) / SIMS, 3) for k in (3, 4, 5, 6, 7, 8)},
                     'sd_gain': round(statistics.pstdev(diffs), 2), 'mean_wins': round(statistics.mean(wins_l), 2),
                     'mean_losses': round(statistics.mean(loss_l), 2),
                     'p_abs_gain_ge_3': round(sum(abs(d) >= 3 for d in diffs) / SIMS, 3)}
    summary['d19_rule'] = rule

    # 3. Behavioural stability between the two runs.
    calls18, calls20 = [d18[t]['calls'] for t in tasks], [d20[t]['calls'] for t in tasks]
    wall18, wall20 = [d18[t]['wall'] for t in tasks], [d20[t]['wall'] for t in tasks]
    agree = {'same files': [], 'overlapping': [], 'disjoint': [], 'one empty': []}
    for t in tasks:
        a, b = set(d18[t]['files']), set(d20[t]['files'])
        kind = 'one empty' if not a or not b else 'same files' if a == b else 'overlapping' if a & b else 'disjoint'
        agree[kind].append(t)
    disc = set(only18) | set(only20)
    summary['behaviour'] = {
        'calls': {'D18_median': statistics.median(calls18), 'D20_median': statistics.median(calls20),
                  'wilcoxon_p': round(stats.wilcoxon(calls18, calls20).pvalue, 3),
                  'spearman_r': round(stats.spearmanr(calls18, calls20).correlation, 3)},
        'wall_seconds': {'D18_mean': round(statistics.mean(wall18), 1), 'D20_mean': round(statistics.mean(wall20), 1),
                         'wilcoxon_p': round(stats.wilcoxon(wall18, wall20).pvalue, 3),
                         'spearman_r': round(stats.spearmanr(wall18, wall20).correlation, 3)},
        'file_agreement': {k: [len(v), sum(t in disc for t in v)] for k, v in agree.items()},
    }
    summary['behaviour']['status_counts'] = {'D18': dict(sorted(Counter(r['status'] for r in d18.values()).items())),
                                             'D20': dict(sorted(Counter(r['status'] for r in d20.values()).items()))}
    summary['behaviour']['file_agreement_tasks'] = {k: v for k, v in agree.items() if k != 'same files'}

    # 4. Three-way view with the 31B reference and per-repo swings.
    three = {'31B pass': {0: [], 1: [], 2: []}, '31B fail': {0: [], 1: [], 2: []}}
    for t, k in zip(tasks, ks):
        three['31B pass' if d13[t]['passed'] else '31B fail'][k].append(t)
    summary['vs_31B'] = {g: {str(k): len(v) for k, v in d.items()} for g, d in three.items()}
    summary['vs_31B']['E4B_unstable_tasks_by_31B'] = {g: d[1] for g, d in three.items()}
    repos = sorted(set(map(repo_of, tasks)))
    by_repo = {r: [sum(d18[t]['passed'] for t in tasks if repo_of(t) == r),
                   sum(d20[t]['passed'] for t in tasks if repo_of(t) == r),
                   sum(1 for t in tasks if repo_of(t) == r)] for r in repos}
    summary['by_repo_D18_D20_n'] = by_repo

    # Figures.
    fig, ax = plt.subplots(figsize=(6.5, 11))
    cols = [('31B (D13)', d13), ('E4B (D18)', d18), ('E4B (D20)', d20)]
    grid = [[0.5 if runs[t]['status'] in NOT_GRADED else float(runs[t]['passed']) for _, runs in cols] for t in tasks]
    ax.imshow(grid, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(3)), ax.set_xticklabels([c for c, _ in cols])
    ax.set_yticks(range(44)), ax.set_yticklabels([t + (' *' if t in disc else '') for t in tasks], fontsize=7)
    for i, t in enumerate(tasks):
        if t in disc:
            ax.get_yticklabels()[i].set_fontweight('bold')
    ax.set_title('Per-task outcome: green pass, red fail, yellow not graded\n* = E4B result differs between D18 and D20', fontsize=9)
    fig.tight_layout(), fig.savefig(out / 'figures' / 'figure-01-task-outcomes.png', dpi=150), plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, kind, label in ((axes[0], 'fixed', 'tasks turned into reliable passes'),
                            (axes[1], 'diffuse', 'expected gain over all tasks')):
        xs = [0] + [s for k, s in scenarios if k == kind]
        keys = ['null_0'] + [f'{kind}_{s}' for k, s in scenarios if k == kind]
        for field, label2, marker in (('rule_fires', 'pre-registered rule', 'o'), ('sign_test_fires', 'one-sided sign test p<0.05', 's')):
            ax.plot(xs, [rule[k][field] for k in keys], marker=marker, label=label2)
        ax.plot(xs, [rule[k]['net_gain_ge'][6] for k in keys], marker='^', label='net gain >= 6 tasks')
        ax.axhline(0.05, color='grey', ls='--', lw=0.8), ax.axhline(0.8, color='green', ls=':', lw=0.8)
        ax.legend(fontsize=7, loc='upper left')
        ax.set_xlabel(f'Treatment effect: {label}'), ax.set_ylim(0, 1), ax.grid(alpha=0.3)
    axes[0].set_ylabel('P(rule fires)')
    fig.suptitle('P(decision rule fires) under the D18/D20 noise model (x = 0 is no true effect; dashed 0.05, dotted 0.8)', fontsize=9)
    fig.tight_layout(), fig.savefig(out / 'figures' / 'figure-02-d19-rule-power.png', dpi=150), plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, a, b, label in ((axes[0], calls18, calls20, 'tool calls'), (axes[1], wall18, wall20, 'wall seconds')):
        colours = ['tab:red' if t in disc else 'tab:blue' for t in tasks]
        ax.scatter(a, b, c=colours, s=22, alpha=0.8)
        lim = max(max(a), max(b)) * 1.05
        ax.plot([0, lim], [0, lim], color='grey', lw=0.8), ax.set_xlabel(f'D18 {label}'), ax.set_ylabel(f'D20 {label}')
        ax.grid(alpha=0.3)
    fig.suptitle('Same task, two runs of A18 (red: pass/fail differs between runs)', fontsize=9)
    fig.tight_layout(), fig.savefig(out / 'figures' / 'figure-03-calls-time-stability.png', dpi=150), plt.close(fig)

    (out / 'd20_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:5])
