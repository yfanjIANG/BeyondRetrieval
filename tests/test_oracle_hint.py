"""Tests for scripts/oracle_hint.py (the D24 oracle localization hint)."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import oracle_hint as oh  # noqa: E402

BASE = '''import os

LIMIT = 3


class Reader:
    """Reads."""

    def __init__(self, path):
        self.path = path

    @property
    def size(self):
        return os.path.getsize(self.path)

    async def fetch(self):
        data = await load(self.path)
        return data


def helper(x):
    return x + 1
'''

PATCH = '''diff --git a/pkg/reader.py b/pkg/reader.py
index 1111111..2222222 100644
--- a/pkg/reader.py
+++ b/pkg/reader.py
@@ -2,3 +2,3 @@ import os

-LIMIT = 3
+LIMIT = 4

@@ -15,5 +15,6 @@ class Reader:

     async def fetch(self):
         data = await load(self.path)
+        data = data.strip()
         return data

@@ -21,2 +22,2 @@ async def fetch(self):
 def helper(x):
-    return x + 1
+    return x + 2
diff --git a/tests/test_reader.py b/tests/test_reader.py
index 3333333..4444444 100644
--- a/tests/test_reader.py
+++ b/tests/test_reader.py
@@ -1,1 +1,2 @@
 import pkg
+import pytest
diff --git a/pkg/new_mod.py b/pkg/new_mod.py
new file mode 100644
index 0000000..5555555
--- /dev/null
+++ b/pkg/new_mod.py
@@ -0,0 +1,2 @@
+def f():
+    return 1
'''


def test_changed_lines_track_base_numbers_and_insertions():
    lines = oh.oracle_changed_lines(PATCH)
    assert lines['pkg/reader.py'] == (False, [3, 17, 22])  # replaced line 3; insertion below 17; replaced 22
    assert lines['pkg/new_mod.py'][0] is True
    assert 'tests/test_reader.py' in lines


def test_enclosing_scopes_are_innermost_and_qualified():
    assert oh.oracle_enclosing(BASE, [3, 17, 22]) == ['module level', 'Reader.fetch', 'helper']
    assert oh.oracle_enclosing(BASE, [12, 14]) == ['Reader.size']  # decorator line belongs to its def
    assert oh.oracle_enclosing(BASE, [7]) == ['Reader']  # class body outside any method


def test_hint_lists_source_files_only_without_line_numbers_or_diff():
    text, entries = oh.oracle_hint(PATCH, lambda p: BASE if p == 'pkg/reader.py' else None)
    assert [e['file'] for e in entries] == ['pkg/reader.py', 'pkg/new_mod.py']
    assert text.splitlines() == [oh.ORACLE_HINT_HEADER,
                                 '- `pkg/reader.py`: module level, `Reader.fetch`, `helper`',
                                 '- `pkg/new_mod.py`: new file']
    assert 'test_reader' not in text and '@@' not in text and 'strip' not in text and '17' not in text


def test_missing_base_file_and_empty_patch():
    text, entries = oh.oracle_hint(PATCH, lambda p: None)
    assert entries[0]['scopes'] == ['file not found on base commit']
    assert oh.oracle_hint('', lambda p: BASE) == ('', [])


def test_compute_oracle_hints_rebuilds_the_workspace(tmp_path, monkeypatch):
    calls = []

    def resolve(snapshots_dir, instance_id, repo):
        return tmp_path / 'snap.tgz', tmp_path / 'base.tgz', tmp_path / 'task.patch'

    def reconstruct(base, patch_path, out):
        calls.append((base, patch_path))
        (Path(out) / 'repo' / 'pkg').mkdir(parents=True)  # nested root, as some archives have
        (Path(out) / 'repo' / 'pkg' / 'reader.py').write_text(BASE)
        return True

    dedup = types.SimpleNamespace(resolve_task_snapshot_paths=resolve, reconstruct_snapshot=reconstruct)
    monkeypatch.setitem(sys.modules, 'swegemma', types.ModuleType('swegemma'))
    monkeypatch.setitem(sys.modules, 'swegemma.deduplication', dedup)
    task = types.SimpleNamespace(instance_id='x_1', repo='o/x', patch=PATCH)
    hints = oh.compute_oracle_hints([task], tmp_path)
    assert calls == [(tmp_path / 'base.tgz', tmp_path / 'task.patch')]
    assert hints['x_1']['entries'][0]['scopes'] == ['module level', 'Reader.fetch', 'helper']
    assert not list(Path('/tmp').glob('oracle_hint_*x_1*'))
