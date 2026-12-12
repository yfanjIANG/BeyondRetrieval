# D24 oracle localization hint (diagnostic, not usable at test time). For each task, the hint names the source
# files the reference fix changes and, for each changed region, the innermost def / async def / class on the base
# commit that contains it ("module level" if none). No line numbers, no diff text, no test names. Base files come
# from the same snapshot reconstruction swegemma uses to build the agent's workspace.
import ast
import re

ORACLE_NON_SOURCE = re.compile(
    r'(^|/)(tests?|testing|docs?|examples?|scripts?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
ORACLE_HINT_HEADER = 'Localization hint (from the reference fix): the fix changes these locations.'


def oracle_is_source(path):
    # Same rule as the D18 failure analysis and analysis/localization_agreement.py.
    return path.endswith('.py') and '/' in path.strip('/') and not ORACLE_NON_SOURCE.search(path)


def oracle_changed_lines(patch):
    # {path: (is_new_file, [base line numbers])} for files the patch modifies. A removed or replaced line counts as
    # itself; a pure insertion counts as the base line just above it (line 1 at the top of a file). An empty line
    # inside a hunk is a context line whose trailing space was stripped.
    files, path, new_file, old_line, in_hunk = {}, None, False, 0, False
    for line in patch.splitlines():
        if line.startswith('diff --git '):
            path, new_file, in_hunk = None, False, False
        elif not in_hunk and line.startswith('new file mode'):
            new_file = True
        elif not in_hunk and line.startswith('+++ '):
            target = line[4:].strip()
            path = None if target == '/dev/null' else (target[2:] if target.startswith('b/') else target)
            if path is not None:
                files.setdefault(path, (new_file, []))
        elif line.startswith('@@') and path is not None:
            m = re.match(r'@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@', line)
            old_line, in_hunk = (int(m.group(1)) if m else 0), True
        elif not in_hunk or line.startswith('\\'):
            continue
        elif line.startswith('-'):
            files[path][1].append(old_line)
            old_line += 1
        elif line.startswith('+'):
            files[path][1].append(max(old_line - 1, 1))
        else:
            old_line += 1
    return {p: (new, list(dict.fromkeys(lines))) for p, (new, lines) in files.items()}


def oracle_scopes(source):
    # [(qualified name, first line, last line)] of every def / async def / class; decorators belong to their def.
    scopes = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f'{prefix}.{child.name}' if prefix else child.name
                first = min([child.lineno] + [d.lineno for d in child.decorator_list])
                scopes.append((name, first, child.end_lineno))
                visit(child, name)
            else:
                visit(child, prefix)

    visit(ast.parse(source), '')
    return scopes


def oracle_enclosing(source, lines):
    # Innermost scope names for the given base lines, in order of first appearance; 'module level' when a line
    # lies outside every def and class.
    scopes = oracle_scopes(source)
    names = []
    for n in lines:
        inside = [s for s in scopes if s[1] <= n <= s[2]]
        name = min(inside, key=lambda s: s[2] - s[1])[0] if inside else 'module level'
        if name not in names:
            names.append(name)
    return names


def oracle_hint(patch, read_base):
    # (hint text, structured entries). read_base(path) returns the base-commit text of a file, or None.
    entries = []
    for path, (new_file, lines) in oracle_changed_lines(patch).items():
        if not oracle_is_source(path):
            continue
        base = None if new_file else read_base(path)
        if new_file or base is None:
            entries.append({'file': path, 'scopes': ['new file'] if new_file else ['file not found on base commit']})
            continue
        try:
            scopes = oracle_enclosing(base, lines)
        except SyntaxError:
            scopes = ['(could not parse)']
        entries.append({'file': path, 'scopes': scopes})
    if not entries:
        return '', entries
    body = '\n'.join(f"- `{e['file']}`: " + ', '.join(s if ' ' in s else f'`{s}`' for s in e['scopes'])
                     for e in entries)
    return f'{ORACLE_HINT_HEADER}\n{body}', entries


def compute_oracle_hints(tasks, snapshots_dir):
    # {instance_id: {'hint', 'entries', 'seconds'}}: rebuilds each task's workspace exactly as swegemma does
    # (base snapshot + per-task patch, or a standalone archive) in a temporary directory and reads the changed files.
    import shutil
    import tempfile
    import time
    from pathlib import Path
    from swegemma.deduplication import reconstruct_snapshot, resolve_task_snapshot_paths
    hints = {}
    for task in tasks:
        start = time.time()
        snapshot, base_snapshot, patch_path = resolve_task_snapshot_paths(snapshots_dir, task.instance_id, task.repo)
        workdir = Path(tempfile.mkdtemp(prefix='oracle_hint_'))
        try:
            assert reconstruct_snapshot(base_snapshot or snapshot, patch_path, workdir), (
                f'could not rebuild the workspace of {task.instance_id}')

            def read_base(path, root=workdir):
                direct = root / path
                if direct.is_file():
                    return direct.read_text(encoding='utf-8', errors='replace')
                nested = [p for p in root.glob(f'*/{path}') if p.is_file()]
                return nested[0].read_text(encoding='utf-8', errors='replace') if len(nested) == 1 else None

            text, entries = oracle_hint(task.patch or '', read_base)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        hints[task.instance_id] = {'hint': text, 'entries': entries, 'seconds': round(time.time() - start, 1)}
    return hints
