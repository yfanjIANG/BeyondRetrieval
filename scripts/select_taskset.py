"""Metadata-only task-set selection (the rule used for T10).

Exclude exposed tasks and every task sharing a base_commit with them; within each repo sort by
instance_id and keep one task per commit; then take tasks round-robin over repos sorted casefold.
No problem statement, patch or test is read.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from task_index import load_tasks  # noqa: E402

T5 = ['httpx_3672', 'fastapi_11194', 'requests_6589', 'rich_2725', 'fastapi_11355']
OLD_TEN = ['fastapi_15661', 'fastapi_15588', 'fastapi_15589', 'fastapi_15030', 'fastapi_14962',
           'fastapi_15280', 'fastapi_14964', 'fastapi_15023', 'fastapi_14986', 'fastapi_14978']
EXPOSED_BEFORE_T10 = set(T5 + OLD_TEN + ['requests_6592'])
T10 = ['fastapi_12942', 'requests_6644', 'rich_2943', 'fastapi_13207', 'requests_6757',
       'rich_3006', 'fastapi_13537', 'requests_7205', 'rich_3043', 'fastapi_13713']
T11 = ['fastapi_13786', 'requests_7309', 'rich_3052', 'fastapi_13920', 'requests_7315', 'rich_3061',
       'fastapi_14077', 'requests_7328', 'rich_3063', 'fastapi_14099', 'requests_7427', 'rich_3064']
T13 = ['fastapi_14297', 'rich_3278', 'fastapi_14301', 'rich_3296', 'fastapi_14303', 'rich_3454', 'fastapi_14306',
       'rich_3468', 'fastapi_14349', 'rich_3469', 'fastapi_14356', 'rich_3470', 'fastapi_14360', 'rich_3471',
       'fastapi_14361', 'rich_3472']
T12 = ['fastapi_14186', 'requests_7433', 'rich_3067', 'fastapi_14246', 'requests_7502', 'rich_3105',
       'fastapi_14258', 'requests_7505', 'rich_3130', 'fastapi_14262', 'rich_3180', 'fastapi_14266']


def select(tasks, exposed, count):
    exposed_commits = {t['base_commit'] for t in tasks if t['instance_id'] in exposed}
    by_repo = {}
    for task in sorted(tasks, key=lambda t: t['instance_id']):
        if task['instance_id'] in exposed or task['base_commit'] in exposed_commits:
            continue
        pool = by_repo.setdefault(task['repo'], [])
        if task['base_commit'] not in {t['base_commit'] for t in pool}:
            pool.append(task)
    order = sorted(by_repo, key=str.casefold)
    picked, depth = [], 0
    while len(picked) < count and any(len(by_repo[r]) > depth for r in order):
        for repo in order:
            if len(picked) < count and len(by_repo[repo]) > depth:
                picked.append(by_repo[repo][depth]['instance_id'])
        depth += 1
    return picked


if __name__ == '__main__':
    tasks = load_tasks(ROOT / 'data' / 'public' / 'tasks.jsonl')
    print('T10 reproduced:', select(tasks, EXPOSED_BEFORE_T10, 10) == T10)
    print('T11 reproduced:', select(tasks, EXPOSED_BEFORE_T10 | set(T10), 12) == T11)
    print('T12 reproduced:', select(tasks, EXPOSED_BEFORE_T10 | set(T10) | set(T11), 12) == T12)
    print('T13 reproduced:', select(tasks, EXPOSED_BEFORE_T10 | set(T10) | set(T11) | set(T12), 16) == T13)
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    print('next set:', select(tasks, EXPOSED_BEFORE_T10 | set(T10) | set(T11) | set(T12) | set(T13), count))
