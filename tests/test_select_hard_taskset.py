"""Tests for scripts/select_hard_taskset.py (T14, the hard public-task set)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import select_hard_taskset as sht  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'data' / 'public' / 'tasks.jsonl'
needs_tasks = pytest.mark.skipif(not TASKS.exists(), reason='needs the competition task list in data/public/')


def hunk(path, added, removed=0):
    body = ''.join(f'-old{i}\n' for i in range(removed)) + ''.join(f'+new{i}\n' for i in range(added))
    return f'--- a/{path}\n+++ b/{path}\n@@ -1,{removed + 1} +1,{added + 1} @@\n ctx\n{body}'


def task(instance_id, commit, patch):
    return {'instance_id': instance_id, 'repo': 'org/' + instance_id.split('_')[0], 'base_commit': commit,
            'patch': patch}


def test_changed_lines_follow_hunk_counts_for_new_and_deleted_files():
    patch = ('--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,3 +1,3 @@\n ctx\n-old\n+new\n ctx2\n'
             '--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1,2 @@\n+x = 1\n+y = 2\n'
             '--- a/pkg/gone.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n')
    assert sht.changed_lines(patch) == {'pkg/a.py': 2, 'pkg/new.py': 2, 'pkg/gone.py': 2}


def test_changed_lines_treat_dash_and_plus_content_inside_a_hunk_as_changes():
    # A removed line whose content is "-- x" reads "--- x"; an added "++ y" reads "+++ y". Inside a hunk they are
    # changes, not file headers; "\\ No newline" in the middle of a hunk is neither.
    patch = ('--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,3 +1,3 @@\n ctx\n--- x\n-old\n\\ No newline at end of file\n'
             '+++ y\n+new\n ctx2\n--- a/pkg/b.py\n+++ b/pkg/b.py\n@@ -5,1 +5,1 @@\n-p\n+q\n')
    assert sht.changed_lines(patch) == {'pkg/a.py': 4, 'pkg/b.py': 2}


def test_changed_lines_do_not_split_on_form_feeds():
    patch = '--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,2 +1,2 @@\n ctx\x0cmore\n-old\n+new\n'
    assert sht.changed_lines(patch) == {'pkg/a.py': 2}


def test_exclusion_lists_come_from_the_locked_selection_script():
    import select_taskset as locked
    assert sht.EXPOSED == locked.EXPOSED_BEFORE_T10 | set(locked.T10) | set(locked.T11) | set(locked.T12)


def test_changed_lines_read_hunks_without_a_line_count():
    patch = '--- a/pkg/a.py\t2026-01-01\n+++ b/pkg/a.py\t2026-01-01\n@@ -4 +4 @@\n-x\n+y\n'
    assert sht.changed_lines(patch) == {'pkg/a.py': 2}


def test_source_size_counts_package_python_files_only():
    files = {'fastapi/x.py': 5, 'rich/y.py': 1, 'tests/test_x.py': 9, 'docs_src/a/tutorial001.py': 7,
             'docs/en/x.md': 3, 'conftest.py': 2, 'scripts/gen.py': 4, 'examples/demo.py': 1, 'pkg/test_z.py': 2,
             'README.md': 8}
    assert sht.source_size(files) == (6, 2)


@pytest.mark.parametrize('lines,files,hard', [
    (41, 1, True), (40, 1, False), (7, 2, True), (300, 3, True), (301, 1, False), (622, 2, False), (0, 0, False),
])
def test_hard_rule_keeps_large_or_multi_file_patches_up_to_300_lines(lines, files, hard):
    assert sht.is_hard(lines, files) is hard


def test_select_excludes_run_tasks_and_their_commits_keeps_one_per_commit_and_alternates_repos():
    big, two_files, small = hunk('pkg/a.py', 41), hunk('pkg/a.py', 3) + hunk('pkg/b.py', 3), hunk('pkg/a.py', 5)
    tasks = [
        task('fastapi_5', 'c5', big), task('fastapi_1', 'c1', big), task('fastapi_2', 'c9', big),
        task('fastapi_3', 'c3', two_files), task('fastapi_4', 'c3', big), task('fastapi_6', 'c6', small),
        task('rich_1', 'r1', two_files), task('rich_2', 'r2', big), task('rich_9', 'c9', small),
    ]
    picked = sht.select(tasks, exposed={'rich_9'})
    # fastapi_2 shares commit c9 with the exposed rich_9; fastapi_4 shares c3 with fastapi_3; fastapi_6 is small.
    assert picked == ['fastapi_1', 'rich_1', 'fastapi_3', 'rich_2', 'fastapi_5']


@needs_tasks
def test_real_selection_is_the_recorded_list():
    tasks = sht.load_public_tasks(TASKS)
    picked = sht.select(tasks, sht.EXPOSED)
    assert picked == sht.HARD_CANDIDATES
    assert len(picked) == 24 and not set(picked) & sht.EXPOSED
    assert sum(t.startswith('fastapi_') for t in picked) == sum(t.startswith('rich_') for t in picked) == 12


def test_exposed_set_is_every_task_run_before():
    assert len(sht.EXPOSED) == 5 + 10 + 1 + 10 + 12 + 12
    assert {'fastapi_13786', 'fastapi_14099', 'rich_3061', 'requests_6757', 'fastapi_14077'} <= sht.EXPOSED


def test_t14_is_the_candidates_that_env04_found_valid():
    assert set(sht.ENV04_INVALID) == {'rich_3486', 'fastapi_14851', 'fastapi_15785', 'rich_4070'}
    assert sht.T14 == [t for t in sht.HARD_CANDIDATES if t not in sht.ENV04_INVALID]
    assert len(sht.T14) == 20
    assert sum(t.startswith('fastapi_') for t in sht.T14) == sum(t.startswith('rich_') for t in sht.T14) == 10
