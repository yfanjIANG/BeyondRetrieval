"""Tests for posttraining/cells/st_task.py (single-turn patch generation for the GRPO line)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELLS = {'oracle_hint.py': ROOT / 'scripts', 'st_task.py': ROOT / 'posttraining' / 'cells'}


def load_cells():
    # The notebook inlines oracle_hint.py above st_task.py in one namespace; do the same.
    ns = {}
    for name in ('oracle_hint.py', 'st_task.py'):
        exec(compile((CELLS[name] / name).read_text(), name, 'exec'), ns)
    return ns


st = load_cells()

BASE = '''import os

LIMIT = 3


def helper(x):
    return x + 1


def other(y):
    return y
'''

# No "diff --git" lines, like the public tasks; an empty context line; a new file without a /dev/null header.
PATCH = '''--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -2,3 +2,3 @@ import os

-LIMIT = 3
+LIMIT = 4

@@ -10,2 +10,2 @@ def helper(x):
 def other(y):
-    return y
+    return y * 2
--- a/pkg/new.py
+++ b/pkg/new.py
@@ -0,0 +1,2 @@
+def f():
+    return 1
--- a/docs/index.md
+++ b/docs/index.md
@@ -1 +1 @@
-old
+new
'''


def read_base(path):
    return {'pkg/mod.py': BASE, 'docs/index.md': 'old\n'}.get(path)


def test_parse_patch_reads_hunks_by_count_without_git_headers():
    files = st['st_parse_patch'](PATCH)
    assert list(files) == ['pkg/mod.py', 'pkg/new.py', 'docs/index.md']
    assert [(h[0], h[1], len(h[2])) for h in files['pkg/mod.py']] == [(2, 3, 4), (10, 2, 3)]
    assert files['pkg/mod.py'][0][2][0] == (' ', '', True)  # empty line inside a hunk is context
    assert st['st_changed_lines'](files['pkg/mod.py']) == [3, 11]
    insert = st['st_parse_patch']('--- a/a.py\n+++ b/a.py\n@@ -4,0 +5,1 @@\n+x\n')
    assert st['st_changed_lines'](insert['a.py']) == [4]  # a pure insertion counts as the line above
    for bad in ('--- a/x.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n',  # deletion
                '--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n-b\n+c\n',  # truncated hunk
                '--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-a\n+A\n-b\n+B\n'):  # more lines than the header counts
        with pytest.raises(ValueError):
            st['st_parse_patch'](bad)


def test_apply_patch_is_strict_and_handles_missing_final_newline():
    files = st['st_parse_patch'](PATCH)
    after = st['st_apply_patch'](BASE, files['pkg/mod.py'])
    assert 'LIMIT = 4' in after and after.endswith('    return y * 2\n')
    assert st['st_apply_patch'](None, files['pkg/new.py']) == 'def f():\n    return 1\n'
    with pytest.raises(ValueError):
        st['st_apply_patch'](BASE.replace('LIMIT = 3', 'LIMIT = 5'), files['pkg/mod.py'])
    noeol = st['st_parse_patch']('--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n\\ No newline at end of file\n+y\n')
    assert st['st_apply_patch']('x', noeol['a.py']) == 'y\n'


def test_context_shows_source_files_whole_or_as_excerpts():
    files = st['st_parse_patch'](PATCH)
    ctx = st['st_context'](files, read_base)
    assert [(e['file'], e['mode']) for e in ctx] == [('pkg/mod.py', 'full'), ('pkg/new.py', 'new')]
    long_base = 'import os\n\n' + ''.join(f'def f{i}():\n    return {i}\n\n' for i in range(200))
    hunk = st['st_parse_patch']('--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -300,1 +300,1 @@\n-    return 99\n+    return -1\n')
    (entry,) = st['st_context'](hunk, lambda p: long_base)
    assert entry['mode'] == 'excerpt'
    assert entry['chunks'] == ['import os\n\n', 'def f99():\n    return 99\n']  # header, then the hinted def


def test_prompt_has_issue_code_and_no_diff():
    files = st['st_parse_patch'](PATCH)
    prompt = st['st_prompt']('  LIMIT is wrong.  ', st['st_context'](files, read_base))
    assert '## Issue\n\nLIMIT is wrong.' in prompt
    assert '### pkg/mod.py\n```python\nimport os' in prompt and '(new file: create it with an empty SEARCH)' in prompt
    assert '@@' not in prompt and 'LIMIT = 4' not in prompt and 'docs/index.md' not in prompt
    assert '\n\npkg/mod.py\n<<<<<<< SEARCH\n' in prompt and 'path/to' not in prompt  # the example names a shown file
    ticks = [{'file': 'r.py', 'base': 'x', 'mode': 'full', 'ranges': [(1, 1)], 'chunks': ['doc = """```py\nx\n```"""\n']}]
    assert '\n````python\ndoc = """```py' in st['st_prompt']('i', ticks)  # fence longer than the code's backticks


def test_parse_edits_accepts_common_path_forms_and_rejects_bad_blocks():
    reply = ('Some reasoning here.\n\n**`pkg/mod.py`**:\n```python\n<<<<<<< SEARCH\nLIMIT = 3\n=======\nLIMIT = 4\n'
             '>>>>>>> REPLACE\n```\npkg/new.py\n<<<<<<< SEARCH\n=======\nx = 1\n>>>>>>> REPLACE\n')
    assert st['st_parse_edits'](reply) == [('pkg/mod.py', 'LIMIT = 3\n', 'LIMIT = 4\n'), ('pkg/new.py', '', 'x = 1\n')]
    block = '\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n'
    known = {'p/m.py'}
    for header in ('### p/m.py', '# File: p/m.py', 'In p/m.py:', './p/m.py', '### p/m.py (excerpt; omitted parts are not shown)',
                   'path/to/p/m.py'):  # G5: a copied placeholder prefix
        assert st['st_parse_edits'](header + block, known) == [('p/m.py', 'a\n', 'b\n')], header
    with pytest.raises(ValueError):  # a prefixed path matching two shown files names neither
        st['st_parse_edits']('x/p/m.py' + block, {'p/m.py', 'm.py'})
    for bad in ('no blocks at all', 'Fix it like this' + block, 'a.py\n<<<<<<< SEARCH\na\n=======\nb\n',
                'a.py' + block + '<<<<<<< SEARCH\nc\n=======\nd\n>>>>>>> REPLACE\n',  # second block without a path
                'p/m.py\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE```\np/m.py' + block):  # glued marker
        with pytest.raises(ValueError):
            st['st_parse_edits'](bad, known)


def test_apply_edits_requires_one_match_and_shown_files():
    ctx = [{'file': 'a.py', 'base': 'x = 1\nx = 1\nx = 1\ny = 2\n', 'mode': 'full', 'chunks': []},
           {'file': 'n.py', 'base': None, 'mode': 'new', 'chunks': []}]
    assert st['st_apply_edits']([('a.py', 'y = 2\n', 'y = 3\n'), ('n.py', '', 'z\n')], ctx) == {
        'a.py': 'x = 1\nx = 1\nx = 1\ny = 3\n', 'n.py': 'z\n'}
    for edits in ([('a.py', 'x = 1\nx = 1\n', 'q\n')],  # two overlapping matches
                  [('a.py', 'nope\n', 'q\n')], [('b.py', 'y = 2\n', 'q\n')], [('a.py', '', 'q\n')],
                  [('n.py', 'x\n', 'q\n')], [('../a.py', 'y = 2\n', 'q\n')]):
        with pytest.raises(ValueError):
            st['st_apply_edits'](edits, ctx)
    assert st['st_apply_edits']([('a.py', 'y = 2\n', 'y = 2\n')], ctx) == {}  # no-op edits change nothing
    # SEARCH matches whole lines: a copy inside a deeper-indented line does not count, and a mid-line match is none.
    nested = [{'file': 'f.py', 'base': 'def f(a):\n    if a:\n        return None\n    return None\n', 'mode': 'full'}]
    assert st['st_apply_edits']([('f.py', '    return None\n', '    return 0\n')], nested)['f.py'].endswith(
        '        return None\n    return 0\n')
    with pytest.raises(ValueError):
        st['st_apply_edits']([('f.py', 'if a:\n        return None\n', '    if a:\n        return 1\n')], nested)
    empty = [{'file': 'pkg/__init__.py', 'base': '', 'mode': 'full'}]
    assert st['st_apply_edits']([('pkg/__init__.py', '', 'x = 1\n')], empty) == {'pkg/__init__.py': 'x = 1\n'}


def test_reference_edits_widen_to_a_unique_search_and_round_trip():
    before = {'a.py': 'x = 1\nx = 1\nx = 1\ny = 2\nx = 1\n', 'n.py': None}
    after = {'a.py': 'x = 1\nx = 1\nx = 1\nnew\ny = 2\nx = 1\n', 'n.py': 'z\n'}
    edits = st['st_reference_edits'](before, after)
    assert ('n.py', '', 'z\n') in edits
    (path, search, replace), = [e for e in edits if e[0] == 'a.py']
    assert search and len(st['st_find'](before['a.py'], search)) == 1
    ctx = [{'file': p, 'base': t, 'mode': 'full' if t else 'new', 'chunks': [t] if t else []} for p, t in before.items()]
    parsed = st['st_parse_edits'](st['st_render_edits'](edits))
    assert st['st_apply_edits'](parsed, ctx) == after
    # Identical changes with nothing unique between them merge into one edit.
    twin_before, twin_after = {'t.py': 'k\nv\nk\nv\n'}, {'t.py': 'k\nV\nk\nV\n'}
    assert st['st_reference_edits'](twin_before, twin_after) == [('t.py', 'v\nk\nv\n', 'V\nk\nV\n')]


@pytest.mark.skipif(shutil.which('git') is None, reason='needs the git binary')
def test_patch_applies_with_git_and_parses_back(tmp_path):
    before = {'a.py': 'one\ntwo\nthree', 'b.py': 'keep\n' * 10 + 'old\n', 'c.py': None}
    after = {'a.py': 'one\n2\nthree\n', 'b.py': 'keep\n' * 10 + 'new\n', 'c.py': 'made\n'}
    patch = st['st_patch'](before, after)
    assert patch.startswith('diff --git a/a.py b/a.py\n') and '\\ No newline at end of file' in patch
    for path, text in before.items():
        if text is not None:
            (tmp_path / path).write_text(text)
    (tmp_path / 'fix.patch').write_text(patch)
    subprocess.run(['git', 'apply', 'fix.patch'], cwd=tmp_path, check=True, capture_output=True)
    assert {p: (tmp_path / p).read_text() for p in after} == after
    files = st['st_parse_patch'](patch)
    assert {p: st['st_apply_patch'](before[p], files[p]) for p in files} == after
    assert st['st_patch'](before, {'b.py': before['b.py']}) == ''


def test_roundtrip_end_to_end_and_outside_excerpt():
    result = st['st_roundtrip'](PATCH, read_base)
    assert result['ok'], result['reason']
    assert result['non_source'] == ['docs/index.md']
    assert 'docs/index.md' not in result['source_patch'] and '+LIMIT = 4' in result['source_patch']
    # A change whose unique SEARCH must reach above the shown def fails as "outside the shown code".
    base = 'import os\n\n\nx = 1\n\n\n' + 'def g():\n    x = 1\n    return x\n' + '\n' * 3
    patch = '--- a/pkg/g.py\n+++ b/pkg/g.py\n@@ -8,1 +8,1 @@\n-    x = 1\n+    x = 2\n'
    assert st['st_roundtrip'](patch, lambda p: base)['ok']
    saved = st['ST_FULL_LINES'], st['ST_HEADER_LINES']
    st['ST_FULL_LINES'], st['ST_HEADER_LINES'] = 3, 1
    try:
        dup = 'import os\n' + 'z = 0\n' * 3 + 'def g():\n    z = 0\n' + '\n' * 3
        patch = '--- a/pkg/g.py\n+++ b/pkg/g.py\n@@ -6,1 +6,1 @@\n-    z = 0\n+    z = 1\n'
        result = st['st_roundtrip'](patch, lambda p: dup)
        assert result['ok'], result['reason']  # "    z = 0" is unique despite the module-level "z = 0" lines
        dup2 = 'import os\n' + 'def h():\n    z = 0\n' + 'def g():\n    z = 0\n' + '\n' * 3
        patch = '--- a/pkg/g.py\n+++ b/pkg/g.py\n@@ -5,1 +5,1 @@\n-    z = 0\n+    z = 1\n'
        result = st['st_roundtrip'](patch, lambda p: dup2)
        assert result['ok'], result['reason']  # widening upward inside the shown def suffices
        assert result['edits'] == [('pkg/g.py', 'def g():\n    z = 0\n', 'def g():\n    z = 1\n')]
        dup3 = 'import os\n' + 'def h():\n    z = 0\n' * 2 + '\n' * 3  # two identical defs: unique only with a line below
        patch = '--- a/pkg/g.py\n+++ b/pkg/g.py\n@@ -5,1 +5,1 @@\n-    z = 0\n+    z = 1\n'
        result = st['st_roundtrip'](patch, lambda p: dup3)
        assert not result['ok'] and 'outside the shown code' in result['reason']
    finally:
        st['ST_FULL_LINES'], st['ST_HEADER_LINES'] = saved
