"""Select T14, the hard public-task set: tasks whose reference fix spans several files or many lines.

Rule, fixed before any run on these tasks:
- package source: .py files outside test(s)/, doc(s)/, docs_src/, example(s)/, script(s)/ at any depth, not
  test_*.py or conftest.py; size = added plus removed lines in those files, counted from the hunk headers;
- hard: at least 2 source files or more than 40 source lines, and at most 300 source lines (the 4 larger
  public tasks change 622-12714 lines, beyond any agent of this family within 28 calls and 8 minutes);
- excluded: every task run before (T5, the old ten, requests_6592, T10, T11, T12) and every task sharing a
  base commit with one of them; one task per base commit (lowest instance_id);
- order: within each repository by instance_id, then round-robin over repositories sorted casefold, so a
  truncated run keeps the repositories balanced.
Only the reference patch's file names and line counts are read; no statement or test is read.

Usage: python3 -I scripts/select_hard_taskset.py [data/public/tasks.jsonl]
"""
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
MIN_LINES, MAX_LINES, MIN_FILES = 40, 300, 2
NON_SOURCE = re.compile(r'(^|/)(tests?|docs?|docs_src|examples?|scripts?)/|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$')
HUNK = re.compile(r'^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@')

# Task sets run before T14: T5, the old ten and requests_6592 (EXPOSED_BEFORE_T10), T10, T11, T12. Imported from
# select_taskset.py so that the two lists cannot drift apart.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_taskset import EXPOSED_BEFORE_T10, T10, T11, T12  # noqa: E402

EXPOSED: Set[str] = set(EXPOSED_BEFORE_T10) | set(T10) | set(T11) | set(T12)

# The output of select() on data/public/tasks.jsonl (SHA-256 e4b3fd60...8ad6), recorded 2026-10-20.
HARD_CANDIDATES = [
    'fastapi_14306', 'rich_3468', 'fastapi_14371', 'rich_3486', 'fastapi_14372', 'rich_3535', 'fastapi_14419',
    'rich_3675', 'fastapi_14448', 'rich_3676', 'fastapi_14459', 'rich_3772', 'fastapi_14512', 'rich_3777',
    'fastapi_14583', 'rich_3934', 'fastapi_14605', 'rich_3938', 'fastapi_14851', 'rich_3942', 'fastapi_14953',
    'rich_4006', 'fastapi_15785', 'rich_4070',
]

# Validity check ENV-04 on Kaggle (2026-10-20): the reference patch fails on three candidates and the empty patch
# passes on one.
ENV04_INVALID = {'rich_3486': 'reference_fails', 'fastapi_14851': 'empty_passes', 'fastapi_15785': 'reference_fails',
                 'rich_4070': 'reference_fails'}
# T14, frozen 2026-10-20 after ENV-04: the 20 valid candidates in selection order.
T14 = [t for t in HARD_CANDIDATES if t not in ENV04_INVALID]


def _path(header: str) -> str:
    path = header.split('\t')[0].strip()
    return path[2:] if path[:2] in ('a/', 'b/') else path


def changed_lines(patch: str) -> Dict[str, int]:
    """Added plus removed lines per file of a unified diff; hunk bodies are read by their header counts."""
    files: Dict[str, int] = {}
    # split('\n'), not splitlines(): a form feed or other separator inside a source line must not end it.
    rows, current, old_path, i = patch.rstrip('\n').split('\n'), None, None, 0
    while i < len(rows):
        row = rows[i]
        match = HUNK.match(row)
        if match and current is not None:
            old_left, new_left = (int(g) if g is not None else 1 for g in match.groups())
            i += 1
            while (old_left > 0 or new_left > 0) and i < len(rows):
                line = rows[i]
                if line.startswith('-'):
                    old_left, files[current] = old_left - 1, files[current] + 1
                elif line.startswith('+'):
                    new_left, files[current] = new_left - 1, files[current] + 1
                elif not line.startswith('\\'):
                    old_left, new_left = old_left - 1, new_left - 1
                i += 1
            continue
        if row.startswith('--- '):
            old_path = _path(row[4:])
        elif row.startswith('+++ '):
            new_path = _path(row[4:])
            current = old_path if new_path == '/dev/null' else new_path
            files.setdefault(current, 0)
        i += 1
    return files


def source_size(files: Dict[str, int]) -> Tuple[int, int]:
    """(changed lines, file count) over package-source files."""
    source = {f: n for f, n in files.items() if f.endswith('.py') and not NON_SOURCE.search(f)}
    return sum(source.values()), len(source)


def is_hard(lines: int, file_count: int) -> bool:
    return (file_count >= MIN_FILES or lines > MIN_LINES) and lines <= MAX_LINES


def load_public_tasks(path: Path) -> List[Dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def select(tasks: Iterable[Dict], exposed: Set[str]) -> List[str]:
    tasks = list(tasks)
    exposed_commits = {t['base_commit'] for t in tasks if t['instance_id'] in exposed}
    by_repo: Dict[str, List[Dict]] = {}
    for task in sorted(tasks, key=lambda t: t['instance_id']):
        if task['instance_id'] in exposed or task['base_commit'] in exposed_commits:
            continue
        if not is_hard(*source_size(changed_lines(task['patch']))):
            continue
        pool = by_repo.setdefault(task['repo'], [])
        if task['base_commit'] not in {t['base_commit'] for t in pool}:
            pool.append(task)
    order = sorted(by_repo, key=str.casefold)
    picked, depth = [], 0
    while any(len(by_repo[r]) > depth for r in order):
        picked += [by_repo[r][depth]['instance_id'] for r in order if len(by_repo[r]) > depth]
        depth += 1
    return picked


if __name__ == '__main__':
    tasks_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data' / 'public' / 'tasks.jsonl'
    tasks = load_public_tasks(tasks_path)
    picked = select(tasks, EXPOSED)
    sizes = {t['instance_id']: source_size(changed_lines(t['patch'])) for t in tasks}
    print(json.dumps(picked))
    for task_id in picked:
        print(task_id, *sizes[task_id])
    print('matches the recorded list:', picked == HARD_CANDIDATES)
