"""Statistics and figures for the offline code-graph tool check on T14 (input: extract.py's symbols.json).

Units: a gold symbol is a class, function or method that the reference patch touches and that exists at the base
commit. Symbols of one task are not independent; task-level counts are reported next to symbol-level ones.
Comparisons:
- reach: does one call starting from a gold symbol name another package-source file of the same patch?
  get_code_neighbors vs one `git grep -lw <name>` (paired, exact McNemar), and search_similar_code top 10;
- similarity: other gold symbols in the top 10 vs 10 random nodes (hypergeometric permutation, seed fixed), and
  the rank of the nearest other gold symbol vs the expected minimum rank of random draws;
- D14: for A08 runs that edited only some reference files, would one call from an edited file name a missed one?
Usage:
    uv run --with scipy --with matplotlib --with numpy python -I runs/graph_tools/analysis.py \
        runs/graph_tools/symbols.json runs/graph_tools runs/d14/failure_analysis/runs.json
"""
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

SEED, DRAWS, TOP_K = 20261020, 200_000, 10
KIND_ORDER = ['class', 'function', 'async function', 'method', 'async method']


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(k / n, 3), round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def coverage(tasks):
    out = {}
    for repo in sorted({t['repo'] for t in tasks}):
        graphs = [t['graph'] for t in tasks if t['repo'] == repo]
        out[repo] = {'graphs': len(graphs), 'nodes_median': statistics.median(g['nodes'] for g in graphs),
                     'test_node_share_median': round(statistics.median(g['test_nodes'] / g['nodes'] for g in graphs), 3)}
        for kind in KIND_ORDER:
            pairs = [g['coverage'].get(kind, [0, 0]) for g in graphs]
            k, n = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
            shares = [p[0] / p[1] for p in pairs if p[1]]
            out[repo][kind] = {'present': k, 'total': n, 'share_ci': wilson(k, n),
                               'per_graph_range': [round(min(shares), 3), round(max(shares), 3)] if shares else None}
        edge = {key: sum(g['edge_check'][key] for g in graphs)
                for key in ('containment', 'other', 'forward', 'reverse_only', 'neither')}
        out[repo]['package_edges'] = {**edge, 'forward_ci': wilson(edge['forward'], edge['other']),
                                      'neither_ci': wilson(edge['neither'], edge['other'])}
    return out


def gold_counts(tasks):
    syms = [s for t in tasks for s in t['symbols']]
    base = [s for s in syms if s['at_base']]
    by_kind = {}
    for s in base:
        by_kind.setdefault(s['kind'], [0, 0])
        by_kind[s['kind']][0] += s['in_graph']
        by_kind[s['kind']][1] += 1
    missing_tasks = [t['task'] for t in tasks if any(s['at_base'] and not s['in_graph'] for s in t['symbols'])]
    return {'touched': len(syms), 'module_level': sum(s['id'] == '<module>' for s in syms),
            'new_in_patch': sum(s['id'] != '<module>' and not s['at_base'] for s in syms),
            'at_base': len(base), 'in_graph_ci': wilson(sum(s['in_graph'] for s in base), len(base)),
            'by_kind': {k: {'in_graph': v[0], 'total': v[1]} for k, v in by_kind.items()},
            'tasks': len(tasks), 'tasks_with_a_missing_gold_symbol': missing_tasks,
            'tasks_with_no_gold_symbol_in_graph': [t['task'] for t in tasks if not any(s['in_graph']
                                                                                       for s in t['symbols'])],
            'missing': [s['id'] for s in base if not s['in_graph']]}


def is_dunder(ident):
    last = ident.split('.')[-1]
    return last.startswith('__') and last.endswith('__')


def resolution(tasks):
    # For a symbol in the graph the full id resolves to itself by construction (it is the node id); only the short
    # forms are evidence. Bare names are split by dunder methods, which share names across classes.
    out = {}
    groups = {'in_graph': lambda s: s['in_graph'], 'in_graph_dunder': lambda s: s['in_graph'] and is_dunder(s['id']),
              'in_graph_plain': lambda s: s['in_graph'] and not is_dunder(s['id']), 'absent': lambda s: not s['in_graph']}
    for group, keep in groups.items():
        syms = [s for t in tasks for s in t['symbols'] if s['at_base'] and keep(s)]
        for form in ('full', 'class_method', 'bare'):
            rows = [s for s in syms if form in s['resolve']]
            exact = sum(s['resolve'][form] == s['id'] for s in rows)
            none = sum(s['resolve'][form] is None for s in rows)
            out[f'{group}:{form}'] = {
                'n': len(rows), 'own_node': exact, 'other_node': len(rows) - exact - none, 'none': none,
                'examples_other': [[s['id'], s['resolve'][form]] for s in rows
                                   if s['resolve'][form] not in (None, s['id'])][:6]}
    return out


def absent_calls(tasks):
    """What get_code_neighbors / search_similar_code / get_code_subgraph return for gold symbols missing from the graph."""
    rows = [{'task': t['task'], 'id': s['id'], **s['absent_calls']} for t in tasks for s in t['symbols']
            if s['at_base'] and not s['in_graph']]
    subs = [{'task': t['task'], **t['subgraph_with_absent']} for t in tasks if t.get('subgraph_with_absent')]
    return {'symbols': rows, 'subgraph_requests_with_absent_symbols': subs}


def reach(tasks):
    rows = []
    for t in tasks:
        existing = {f for f, ok in t['files'].items() if ok}
        for s in t['symbols']:
            if s['in_graph'] and existing - {s['file']}:
                last = s['id'].split('.')[-1]
                rows.append({'task': t['task'], 'others': len(existing - {s['file']}),
                             'dunder': last.startswith('__') and last.endswith('__'),
                             'neighbors': len(s['neighbors']['other_gold_files']),
                             'grep': len(s['grep']['other_gold_files']),
                             'similar': len(s['similar']['other_gold_files']),
                             'neighbor_count': s['neighbors']['count'], 'truncated': s['neighbors']['truncated'],
                             'neighbor_tests': s['neighbors']['tests'], 'grep_files': s['grep']['files']})
    n = len(rows)
    both = sum(r['neighbors'] > 0 and r['grep'] > 0 for r in rows)
    only_graph = sum(r['neighbors'] > 0 and r['grep'] == 0 for r in rows)
    only_grep = sum(r['neighbors'] == 0 and r['grep'] > 0 for r in rows)
    mcnemar = stats.binomtest(only_graph, only_graph + only_grep, 0.5).pvalue if only_graph + only_grep else None
    # Sensitivity: for a dunder method the grep baseline searches the class name, but the graph is queried with the
    # method id, so the two are not symmetric; repeat the paired comparison without dunder methods.
    plain = [r for r in rows if not r['dunder']]
    p_only_graph = sum(r['neighbors'] > 0 and r['grep'] == 0 for r in plain)
    p_only_grep = sum(r['neighbors'] == 0 and r['grep'] > 0 for r in plain)
    sensitivity = {'symbols': len(plain), 'neighbors_reach_ci': wilson(sum(r['neighbors'] > 0 for r in plain),
                                                                      len(plain)),
                   'grep_reach_ci': wilson(sum(r['grep'] > 0 for r in plain), len(plain)),
                   'neighbors_only': p_only_graph, 'grep_only': p_only_grep,
                   'exact_mcnemar_p': round(stats.binomtest(p_only_graph, p_only_graph + p_only_grep, 0.5).pvalue, 4)
                   if p_only_graph + p_only_grep else None}
    task_ids = sorted({r['task'] for r in rows})
    per_task = {key: sum(any(r[key] > 0 for r in rows if r['task'] == tid) for tid in task_ids)
                for key in ('neighbors', 'grep', 'similar')}
    return {'symbols': n, 'tasks': len(task_ids),
            **{f'{key}_reach_ci': wilson(sum(r[key] > 0 for r in rows), n) for key in ('neighbors', 'grep', 'similar')},
            'paired_neighbors_vs_grep': {'both': both, 'neighbors_only': only_graph, 'grep_only': only_grep,
                                         'neither': n - both - only_graph - only_grep,
                                         'exact_mcnemar_p': None if mcnemar is None else round(mcnemar, 4),
                                         'difference_neighbors_minus_grep': round((only_graph - only_grep) / n, 3)},
            'without_dunder_methods': sensitivity,
            'grep_or_neighbors_reach_ci': wilson(sum(r['grep'] > 0 or r['neighbors'] > 0 for r in rows), n),
            'grep_or_any_graph_tool_reach_ci': wilson(sum(r['grep'] > 0 or r['neighbors'] > 0 or r['similar'] > 0
                                                          for r in rows), n),
            'tasks_reached_by_any_symbol': per_task,
            'mean_share_of_other_files_reached': {key: round(statistics.mean(r[key] / r['others'] for r in rows), 3)
                                                  for key in ('neighbors', 'grep', 'similar')},
            'neighbor_count_median': statistics.median(r['neighbor_count'] for r in rows),
            'neighbor_count_zero': sum(r['neighbor_count'] == 0 for r in rows),
            'neighbors_truncated': sum(bool(r['truncated']) or r['neighbor_count'] >= 50 for r in rows),
            'neighbor_test_share': round(sum(r['neighbor_tests'] for r in rows)
                                         / max(1, sum(r['neighbor_count'] for r in rows)), 3),
            'grep_files_median': statistics.median(r['grep_files'] for r in rows)}, rows


def similarity(tasks):
    rows = []
    for t in tasks:
        file_of = {s['id']: s['file'] for s in t['symbols']}
        for s in t['symbols']:
            ranks = s.get('similar', {}).get('other_gold_ranks') or {}
            ranks = {k: v for k, v in ranks.items() if v is not None}
            if s['in_graph'] and ranks:
                m, n_cand = len(ranks), s['similar']['n_candidates']
                m_cross = sum(file_of[g] != s['file'] for g in ranks)
                hit_ids = s['similar']['other_gold_symbols']
                # Under random ranking, P(nearest of m gold ranks has percentile < 1/(m+1)) = 1 - C(n-k, m) / C(n, m)
                # with k = ranks r in 1..n with r/n < 1/(m+1).
                k = math.ceil(n_cand / (m + 1)) - 1
                rows.append({'task': t['task'], 'm': m, 'n': n_cand, 'hits': len(hit_ids),
                             'cross_file_hits': sum(file_of[h] != s['file'] for h in hit_ids),
                             'expected_cross': TOP_K * m_cross / n_cand, 'expected_same': TOP_K * (m - m_cross) / n_cand,
                             'null_better': 1 - math.comb(n_cand - k, m) / math.comb(n_cand, m),
                             'expected': TOP_K * m / n_cand, 'best_pct': min(ranks.values()) / n_cand,
                             'random_best_pct': 1 / (m + 1), 'tests': s['similar']['tests'],
                             'same_file': s['similar']['same_file'], 'top': len(s['similar']['top10'])})
    rng = np.random.default_rng(SEED)
    null = sum(rng.hypergeometric(r['m'], r['n'] - r['m'], TOP_K, size=DRAWS) for r in rows)
    observed = sum(r['hits'] for r in rows)
    better = sum(r['best_pct'] < r['random_best_pct'] for r in rows)
    # Exact one-sided tail of the Poisson-binomial count of queries that beat 1/(m+1), each with its own null rate.
    dist = [1.0]
    for r in rows:
        q = r['null_better']
        dist = [(dist[i] if i < len(dist) else 0) * (1 - q) + (dist[i - 1] * q if i else 0) for i in range(len(dist) + 1)]
    cross = sum(r['cross_file_hits'] for r in rows)
    return {'queries': len(rows), 'tasks': len({r['task'] for r in rows}),
            'top10_hits_observed': observed, 'top10_hits_expected_random': round(sum(r['expected'] for r in rows), 3),
            'top10_hits_same_file': observed - cross,
            'top10_hits_same_file_expected_random': round(sum(r['expected_same'] for r in rows), 3),
            'top10_hits_in_another_file': cross,
            'top10_hits_in_another_file_expected_random': round(sum(r['expected_cross'] for r in rows), 3),
            'tasks_with_a_cross_file_hit': sorted({r['task'] for r in rows if r['cross_file_hits']}),
            'permutation_p_one_sided_upper_bound': max(float((null >= observed).mean()), 1 / DRAWS),
            'queries_with_a_hit_ci': wilson(sum(r['hits'] > 0 for r in rows), len(rows)),
            'nearest_gold_rank_pct_median': round(statistics.median(r['best_pct'] for r in rows), 4),
            'random_expected_rank_pct_median': round(statistics.median(r['random_best_pct'] for r in rows), 4),
            'nearest_better_than_random': better,
            'nearest_better_expected_random': round(sum(r['null_better'] for r in rows), 2),
            'nearest_better_exact_p': float(sum(dist[better:])),
            'top10_test_share': round(sum(r['tests'] for r in rows) / max(1, sum(r['top'] for r in rows)), 3),
            'top10_same_file_share': round(sum(r['same_file'] for r in rows) / max(1, sum(r['top'] for r in rows)),
                                           3)}, rows


def subgraphs(tasks):
    out = []
    for t in tasks:
        if not t['subgraph']:
            continue
        nodes = [s['id'] for s in t['symbols'] if s['in_graph']]
        parent = {n: n for n in nodes}

        def find(x, parent=parent):
            while parent[x] != x:
                x = parent[x]
            return x
        for e in t['subgraph']['edges']:
            if e['from'] in parent and e['to'] in parent:
                parent[find(e['from'])] = find(e['to'])
        out.append({'task': t['task'], 'nodes': len(nodes), 'edges': t['subgraph']['edge_count'],
                    'components': len({find(n) for n in nodes})})
    return {'tasks': len(out), 'tasks_with_no_edge': sum(o['edges'] == 0 for o in out),
            'tasks_fully_connected': sum(o['components'] == 1 for o in out), 'rows': out}


def d14_missed(tasks, d14_runs):
    """D14 (A08) runs that edited some but not all reference source files: from the gold symbols of the files the
    run did edit, does one get_code_neighbors / grep / search_similar_code call name a file the run missed?"""
    by_task, rows = {t['task']: t for t in tasks}, []
    for run in d14_runs:
        touched, missed = set(run['touched']), set(run['missed'])
        if not touched or not missed:
            continue
        syms = [s for s in by_task[run['task']]['symbols'] if s['in_graph'] and s['file'] in touched]
        found = {key: sorted(missed & {f for s in syms for f in s[sub]['other_gold_files']})
                 for key, sub in (('neighbors', 'neighbors'), ('grep', 'grep'), ('similar', 'similar'))}
        rows.append({'task': run['task'], 'resolved': run['resolved'], 'missed': sorted(missed),
                     'queried_symbols': len(syms), **found})
    count = {key: sum(bool(r[key]) for r in rows) for key in ('neighbors', 'grep', 'similar')}
    return {'runs': len(rows), 'runs_where_a_missed_file_is_named': count,
            'any_graph_tool': sum(bool(r['neighbors'] or r['similar']) for r in rows),
            'graph_tool_but_not_grep': sum(bool((r['neighbors'] or r['similar']) and not r['grep']) for r in rows),
            'rows': rows}


def latency(tasks):
    # The first get_graph call per base commit; the OS file cache was warm (files read before), so this is a lower bound.
    loads = [t['load_s'] for t in tasks]
    out = {'first_load_s_median': statistics.median(loads), 'first_load_s_max': max(loads)}
    for key in ('neighbors_s', 'similar_s'):
        calls = [s[key] for t in tasks for s in t['symbols'] if key in s]
        out[f'{key[:-2]}_call_ms_median'] = round(1000 * statistics.median(calls), 2)
        out[f'{key[:-2]}_call_ms_max'] = round(1000 * max(calls), 2)
    return out


def figures(out, cov, reach_rows, sim_rows):
    fig_dir = out / 'figures'
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    width = 0.38
    for i, (repo, colour) in enumerate(zip(sorted(cov), ('#2b6cb0', '#dd6b20'))):
        xs, ys, lo, hi, labels = [], [], [], [], []
        for j, kind in enumerate(KIND_ORDER):
            c = cov[repo][kind]
            if not c['total']:
                continue
            xs.append(j + (i - 0.5) * width)
            ys.append(c['share_ci'][0])
            lo.append(c['share_ci'][0] - c['share_ci'][1])
            hi.append(c['share_ci'][2] - c['share_ci'][0])
            labels.append(f"{c['present']}/{c['total']}")
        ax.bar(xs, ys, width, color=colour, label=f'{repo} ({cov[repo]["graphs"]} commits pooled)',
               yerr=[lo, hi], capsize=2)
        for x, y, lab in zip(xs, ys, labels):
            ax.text(x, y + 0.03, lab, ha='center', fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(KIND_ORDER)), KIND_ORDER)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel('share of package-source defs\nthat are graph nodes')
    ax.set_title('Error bars: Wilson 95% CI on pooled counts (commits of one repo share most code)', fontsize=8)
    ax.legend(fontsize=7.5, loc='center')
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-01-node-coverage-by-kind.png', dpi=160)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    n = len(reach_rows)
    for j, (key, label) in enumerate((('neighbors', 'get_code_neighbors'), ('grep', 'git grep -lw name'),
                                      ('similar', 'search_similar_code k=10'))):
        k = sum(r[key] > 0 for r in reach_rows)
        p, lo_, hi_ = wilson(k, n)
        a.bar(j, p, color=('#2b6cb0', '#718096', '#38a169')[j], yerr=[[p - lo_], [hi_ - p]], capsize=3)
        a.text(j, p + 0.04, f'{k}/{n}', ha='center', fontsize=8)
        a.text(j, -0.12, label, ha='center', fontsize=7.5, transform=a.get_xaxis_transform())
    a.set_xticks([])
    a.set_ylim(0, 1)
    a.set_ylabel('gold symbols whose one call names\nanother source file of the same patch')
    a.set_title('(a) reach of other patch files; Wilson 95% CI', fontsize=8.5)
    obs = [r['best_pct'] for r in sim_rows]
    exp = [r['random_best_pct'] for r in sim_rows]
    b.scatter(exp, obs, s=14, color='#38a169', alpha=0.8)
    b.plot([0.08, 0.7], [0.08, 0.7], color='#888', ls=':', lw=1)
    b.axhline(TOP_K / statistics.median(r['n'] for r in sim_rows), color='#c53030', lw=0.8, ls='--')
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xlim(0.08, 0.7)
    b.set_xlabel('random expectation 1/(m+1), m = other gold symbols')
    b.set_ylabel('observed rank percentile of nearest\nother gold symbol')
    b.set_title('(b) similarity rank; below dotted = better than random,\nbelow dashed = inside top 10', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / 'figure-02-reach-and-similarity.png', dpi=160)
    plt.close(fig)


def main(symbols_path, out, d14_runs_path):
    out = Path(out)
    tasks = json.loads(Path(symbols_path).read_text())
    d14_runs = json.loads(Path(d14_runs_path).read_text())
    reach_summary, reach_rows = reach(tasks)
    sim_summary, sim_rows = similarity(tasks)
    report = {'tasks': len(tasks), 'patch_context_mismatches': sum(t['patch_context_mismatches'] for t in tasks),
              'coverage': coverage(tasks), 'gold': gold_counts(tasks), 'resolution': resolution(tasks),
              'absent_calls': absent_calls(tasks),
              'reach': reach_summary, 'similarity': sim_summary, 'subgraph': subgraphs(tasks),
              'd14_missed_files': d14_missed(tasks, d14_runs), 'latency': latency(tasks)}
    (out / 'summary.json').write_text(json.dumps(report, indent=1))
    figures(out, report['coverage'], reach_rows, sim_rows)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
