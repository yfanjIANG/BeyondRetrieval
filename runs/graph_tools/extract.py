"""Offline check of the code-graph tools (get_code_neighbors, search_similar_code, get_code_subgraph) on T14.

For each of the 20 T14 tasks, the reference patch's package-source changes are mapped to the classes, functions and
methods they touch: removed lines by the base file's ast scopes, added lines by the patched file's. A function nested
in a function counts as its enclosing top-level function or method; module-level lines count as '<module>'. Each
touched symbol that exists at the base commit is then queried with swegemma 0.2.11's own tool functions on the
competition graph/embedding files, through a stand-in context (repo + base_commit; max_stdout_chars 5000, the default
HarnessLimits; budget checks off). Baseline for reaching other files: one `git grep -lw` for the symbol's name.
Also recorded per graph: which package-source defs at the base commit are graph nodes, by kind, and whether each
non-containment 'calls' edge between package nodes names the callee in the caller's text.
Usage:
    python -I runs/graph_tools/extract.py <repo_root> runs/graph_tools/symbols.json
"""
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from swegemma import graph as sg
from swegemma.tools import graph as tools

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / 'scripts'))
from select_hard_taskset import NON_SOURCE, T14, load_public_tasks  # noqa: E402

GRAPH_DIR, EMB_DIR = str(ROOT / 'data' / 'graphs'), str(ROOT / 'data' / 'embeddings')
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
KINDS = {ast.ClassDef: 'class', ast.FunctionDef: 'function', ast.AsyncFunctionDef: 'async function'}


class StubContext:
    """The attributes swegemma.tools.graph reads from a tool context."""

    def __init__(self, repo, base_commit):
        self.repo, self.task = repo, {'repo': repo, 'base_commit': base_commit}
        self.graph_dir, self.embeddings_dir, self.max_stdout_chars = GRAPH_DIR, EMB_DIR, 5000

    def check_budget(self, count_tool_call=True):
        return None


def git(repo_dir, *args, check=True):
    run = subprocess.run(['git', '-C', str(repo_dir), *args], capture_output=True, text=True, check=False)
    if check and run.returncode:
        raise RuntimeError(run.stderr)
    return run.stdout if run.returncode == 0 else None


def module_name(path):
    return path[:-3].replace('/', '.').removesuffix('.__init__')


def is_source(path):
    return path.endswith('.py') and not NON_SOURCE.search(path)


def lines_of(text):
    # split('\n'), not splitlines(): ast numbers lines by newline only, so a form feed must not split a line.
    rows = text.split('\n')
    return rows[:-1] if rows and rows[-1] == '' else rows


def file_hunks(patch):
    """{path: [(old_start, old_count, body)]}; path is the new path, or the old one for a deleted file."""
    files, rows, current, old_path, i = {}, patch.split('\n'), None, None, 0
    while i < len(rows):
        row, match = rows[i], HUNK.match(rows[i])
        if match and current is not None:
            old_start, old_n, _, new_n = (int(g) if g is not None else 1 for g in match.groups())
            body, old_left, new_left, i = [], old_n, new_n, i + 1
            while (old_left > 0 or new_left > 0) and i < len(rows):
                line = rows[i]
                if not line.startswith('\\'):
                    body.append(line)
                    old_left -= line[:1] != '+'
                    new_left -= line[:1] != '-'
                i += 1
            files[current].append((old_start, old_n, body))
            continue
        if row.startswith('--- '):
            old_path = row[4:].split('\t')[0].strip().removeprefix('a/')
        elif row.startswith('+++ '):
            new_path = row[4:].split('\t')[0].strip().removeprefix('b/')
            current = old_path if new_path == '/dev/null' else new_path
            files.setdefault(current, [])
        i += 1
    return files


def apply(old_text, hunks):
    """(patched text, removed old line numbers, added new line numbers, context mismatches); blank lines are not
    counted as removed or added, so whitespace between methods does not mark the enclosing class as touched."""
    old, new, removed, added, i, mismatches = lines_of(old_text), [], set(), set(), 0, 0
    for old_start, old_n, body in hunks:
        stop = old_start - 1 if old_n else old_start
        new.extend(old[i:stop])
        i = stop
        for line in body:
            tag, text = line[:1], line[1:]
            if tag == '+':
                new.append(text)
                if text.strip():
                    added.add(len(new))
                continue
            mismatches += i >= len(old) or old[i] != text
            if tag == '-':
                if text.strip():
                    removed.add(i + 1)
            else:
                new.append(old[i] if i < len(old) else text)
            i += 1
    new.extend(old[i:])
    return '\n'.join(new) + '\n', removed, added, mismatches


def scopes(source, module):
    """[(id, kind, first_line, last_line)] for classes, and for functions not nested in a function."""
    out = []

    def visit(node, prefix, in_class):
        for child in ast.iter_child_nodes(node):
            kind = KINDS.get(type(child))
            if kind is None:
                visit(child, prefix, in_class)
                continue
            if in_class and kind != 'class':
                kind = kind.replace('function', 'method')
            start = min([d.lineno for d in child.decorator_list] + [child.lineno])
            out.append((f'{prefix}.{child.name}', kind, start, child.end_lineno))
            if kind == 'class':
                visit(child, f'{prefix}.{child.name}', True)

    visit(ast.parse(source), module, False)
    return out


def touched(scope_list, line_numbers):
    """{id or '<module>': kind} for the innermost scope of each line."""
    hit = {}
    for ln in line_numbers:
        inner = [s for s in scope_list if s[2] <= ln <= s[3]]
        best = max(inner, key=lambda s: s[2]) if inner else ('<module>', 'module')
        hit[best[0]] = best[1]
    return hit


def gold_symbols(repo_dir, commit, patch):
    symbols, files, mismatches = [], {}, 0
    for path, hunks in file_hunks(patch).items():
        if not is_source(path):
            continue
        old_text = git(repo_dir, 'show', f'{commit}:{path}', check=False)
        new_text, removed, added, bad = apply(old_text or '', hunks)
        mismatches += bad
        mod = module_name(path)
        old_scopes = scopes(old_text, mod) if old_text else []
        base_ids = {s[0] for s in old_scopes}
        hit = {**touched(scopes(new_text, mod), added), **touched(old_scopes, removed)}
        files[path] = old_text is not None
        for ident, kind in sorted(hit.items()):
            symbols.append({'id': ident, 'file': path, 'kind': kind,
                            'at_base': ident != '<module>' and ident in base_ids})
    return symbols, files, mismatches


def bare_name(ident):
    parts = ident.split('.')
    return parts[-2] if parts[-1].startswith('__') and parts[-1].endswith('__') else parts[-1]


def grep_files(repo_dir, commit, name):
    out = git(repo_dir, 'grep', '-l', '-w', '-F', name, commit, '--', '*.py', check=False) or ''
    return sorted({row.split(':', 1)[1] for row in out.splitlines() if is_source(row.split(':', 1)[1])})


def resolve(form, graph):
    return form if graph.has_node(form) else sg.resolve_node_name(form, graph)


def edge_check(graph, node_file):
    """Package-to-package 'calls' edges u -> v: containment (v's id under u's), else whether u's text names v
    (forward), only v's text names u (reverse: callee -> caller, method -> class, base -> subclass), or neither."""
    counts = {'containment': 0, 'other': 0, 'forward': 0, 'reverse_only': 0, 'neither': 0}

    def names(a, b):
        return bool(re.search(rf'\b{re.escape(b.split(".")[-1])}\b', graph.nodes[a].get('text') or ''))
    # Unique (u, v) pairs without self-loops: a multigraph repeats parallel edges, and a self-loop names itself.
    for u, v in sorted({(u, v) for u, v in graph.edges() if u != v}):
        if not (node_file(u) and node_file(v) and is_source(node_file(u)) and is_source(node_file(v))):
            continue
        if v.startswith(f'{u}.'):
            counts['containment'] += 1
            continue
        counts['other'] += 1
        counts['forward' if names(u, v) else 'reverse_only' if names(v, u) else 'neither'] += 1
    return counts


def coverage(repo_dir, commit, py_files, graph):
    by_kind, absent = {}, {}
    for path in py_files:
        if not is_source(path):
            continue
        for ident, kind, _, _ in {s[0]: s for s in scopes(git(repo_dir, 'show', f'{commit}:{path}'),
                                                          module_name(path))}.values():
            present = graph.has_node(ident)
            by_kind.setdefault(kind, [0, 0])
            by_kind[kind][0] += present
            by_kind[kind][1] += 1
            if not present:
                absent.setdefault(kind, []).append(ident)
    return by_kind, {k: v[:8] for k, v in absent.items()}


def query_symbol(ctx, graph, sym, gold, node_file, names_rank):
    ident = sym['id']
    others = [g for g in gold if g['id'] != ident and g['at_base']]
    other_files = {g['file'] for g in gold if g['file'] != sym['file']}
    forms = {'full': ident, 'bare': ident.split('.')[-1]}
    if sym['kind'].endswith('method'):
        forms['class_method'] = '.'.join(ident.split('.')[-2:])
    sym['resolve'] = {name: resolve(form, graph) for name, form in forms.items()}
    if not sym['in_graph']:
        # What the tools return for a symbol that is not a node (async functions): status and the first names.
        absent = {}
        for name, form in forms.items():
            nb = json.loads(tools.get_code_neighbors(ctx, form))
            sim = json.loads(tools.search_similar_code(ctx, form, 10))
            absent[name] = {'neighbors_status': nb.get('status'), 'neighbors': len(nb.get('neighbors', [])),
                            'similar_status': sim.get('status'),
                            'similar_top3': [r['node_name'] for r in sim.get('results', [])][:3]}
        sym['absent_calls'] = absent
        return
    t0 = time.perf_counter()
    nb = json.loads(tools.get_code_neighbors(ctx, ident))
    sym['neighbors_s'] = round(time.perf_counter() - t0, 6)
    nb_ids = [n.split(';', 1)[-1] for n in nb.get('neighbors', [])]
    nb_files = sorted({node_file(n) for n in nb_ids if node_file(n)})
    sym['neighbors'] = {'count': len(nb_ids), 'truncated': nb.get('is_truncated'), 'files': nb_files,
                        'tests': sum(n.startswith('tests.') for n in nb_ids),
                        'other_gold_files': sorted(other_files & set(nb_files)),
                        'other_gold_symbols': sorted({g['id'] for g in others} & set(nb_ids)),
                        'full_degree': graph.in_degree(ident) + graph.out_degree(ident)}
    grep = [f for f in grep_files(ctx.repo_dir, ctx.task['base_commit'], bare_name(ident)) if f != sym['file']]
    sym['grep'] = {'name': bare_name(ident), 'files': len(grep), 'other_gold_files': sorted(other_files & set(grep))}
    t0 = time.perf_counter()
    sim = json.loads(tools.search_similar_code(ctx, ident, 10))
    sym['similar_s'] = round(time.perf_counter() - t0, 6)
    top = [r['node_name'] for r in sim.get('results', [])]
    rank = names_rank(ident)
    sym['similar'] = {'top10': top, 'tests': sum(n.startswith('tests.') for n in top),
                      'same_file': sum(node_file(n) == sym['file'] for n in top),
                      'other_gold_symbols': sorted({g['id'] for g in others} & set(top)),
                      'other_gold_files': sorted(other_files & {node_file(n) for n in top}),
                      'other_gold_ranks': {g['id']: rank.get(g['id']) for g in others if g['in_graph']},
                      'n_candidates': len(rank)}


def main(out_path):
    tasks = {t['instance_id']: t for t in load_public_tasks(ROOT / 'data' / 'public' / 'tasks.jsonl')}
    report = []
    for task_id in T14:
        task = tasks[task_id]
        repo_dir, commit = ROOT / 'data' / 'repos' / task['repo'].split('/')[-1], task['base_commit']
        ctx = StubContext(task['repo'], commit)
        ctx.repo_dir = repo_dir
        t0 = time.perf_counter()
        graph = sg.get_graph(task['repo'], graph_dir=GRAPH_DIR, embeddings_dir=EMB_DIR, base_commit=commit,
                             use_local_storage=True)
        load_s = round(time.perf_counter() - t0, 2)
        py_files = [p for p in git(repo_dir, 'ls-tree', '-r', '--name-only', commit).splitlines() if p.endswith('.py')]
        modules = {module_name(p): p for p in py_files}

        def node_file(node_id, modules=modules):
            parts = node_id.split('.')
            return next((modules[m] for k in range(len(parts) - 1, 0, -1) if (m := '.'.join(parts[:k])) in modules),
                        None)

        def names_rank(ident, task=task, commit=commit, graph=graph):
            ranked = sg.get_similar_nodes(ident, repo_name=task['repo'], k=graph.number_of_nodes(),
                                          use_memoization=False, graph_dir=GRAPH_DIR, embeddings_dir=EMB_DIR,
                                          base_commit=commit, use_local_storage=True)
            return {r['node_name']: i + 1 for i, r in enumerate(ranked)}

        gold, files, mismatches = gold_symbols(repo_dir, commit, task['patch'])
        for sym in gold:
            sym['in_graph'] = sym['at_base'] and graph.has_node(sym['id'])
        for sym in gold:
            if sym['at_base']:
                query_symbol(ctx, graph, sym, gold, node_file, names_rank)
        in_graph = [g['id'] for g in gold if g['in_graph']]
        sub = json.loads(tools.get_code_subgraph(ctx, in_graph)) if len(in_graph) >= 2 else None
        at_base = [g['id'] for g in gold if g['at_base']]
        sub_all = json.loads(tools.get_code_subgraph(ctx, at_base)) if len(at_base) > len(in_graph) else None
        by_kind, absent = coverage(repo_dir, commit, py_files, graph)
        report.append({
            'task': task_id, 'repo': task['repo'], 'base_commit': commit, 'load_s': load_s,
            'patch_context_mismatches': mismatches, 'files': files, 'symbols': gold,
            'subgraph': None if sub is None else {'nodes': sub.get('node_count'), 'edges': sub.get('edges'),
                                                  'edge_count': sub.get('edge_count')},
            'subgraph_with_absent': None if sub_all is None else {
                'requested': len(at_base), 'status': sub_all.get('status'), 'nodes': sub_all.get('node_count')},
            'graph': {'nodes': graph.number_of_nodes(), 'edges': graph.number_of_edges(),
                      'test_nodes': sum(str(n).startswith('tests.') for n in graph.nodes()),
                      'edge_check': edge_check(graph, node_file), 'coverage': by_kind, 'absent_examples': absent}})
        print(task_id, 'load', load_s, 's;', len(gold), 'symbols,', len(in_graph), 'in graph', flush=True)
    Path(out_path).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(sys.argv[2])
