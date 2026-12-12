"""Tests for scripts/task_index.py (public task loading and gold-file extraction)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from task_index import gold_files, load_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'data' / 'public' / 'tasks.jsonl'

MULTI_FILE_PATCH = """diff --git a/pkg/core.py b/pkg/core.py
index 1..2 100644
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -1 +1 @@
-a
+b
diff --git a/pkg/util.py b/pkg/util.py
index 1..2 100644
--- a/pkg/util.py
+++ b/pkg/util.py
@@ -1 +1 @@
-a
+b
"""

TEST_FILE_PATCH = """diff --git a/src/lib/models.py b/src/lib/models.py
--- a/src/lib/models.py
+++ b/src/lib/models.py
@@ -1 +1 @@
-a
+b
diff --git a/tests/test_models.py b/tests/test_models.py
--- a/tests/test_models.py
+++ b/tests/test_models.py
@@ -1 +1 @@
-a
+b
"""

NEW_FILE_PATCH = """diff --git a/docs_src/new_example.py b/docs_src/new_example.py
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/docs_src/new_example.py
@@ -0,0 +1 @@
+x = 1
"""


HEADERLESS_PATCH = """--- a/scripts/prepare_release.py
+++ b/scripts/prepare_release.py
@@ -0,0 +1,2 @@
+import re
+x = 1
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -1 +1 @@
-a
+b
"""


def test_gold_files_handles_patches_without_diff_git_headers():
    assert gold_files(HEADERLESS_PATCH) == ['scripts/prepare_release.py', 'pkg/core.py']


def test_gold_files_lists_every_source_file_in_order():
    assert gold_files(MULTI_FILE_PATCH) == ['pkg/core.py', 'pkg/util.py']


def test_gold_files_excludes_test_files_by_harness_rule():
    assert gold_files(TEST_FILE_PATCH) == ['src/lib/models.py']


def test_gold_files_includes_new_files():
    assert gold_files(NEW_FILE_PATCH) == ['docs_src/new_example.py']


@pytest.mark.skipif(not TASKS.exists(), reason='needs the competition task list in data/public/')
def test_load_tasks_reads_all_public_tasks_with_required_keys():
    tasks = load_tasks(TASKS)
    assert len(tasks) == 129
    required = {'instance_id', 'repo', 'base_commit', 'problem_statement', 'patch', 'test_patch'}
    assert all(required <= set(t) for t in tasks)
