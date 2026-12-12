"""Load the public development tasks and extract the source files edited by each gold patch."""
import json
import re
from pathlib import Path
from typing import Dict, List

_DIFF_HEADER = re.compile(r'^diff --git a/(\S+) b/(\S+)$', re.MULTILINE)
_PROTECTED_NAMES = {
    'conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg', '.pytest.ini',
    'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py',
}


def is_protected(rel_path: str) -> bool:
    """Return True for test or runner-config paths, mirroring swegemma/harness/verification.py:62-85."""
    path = Path(rel_path)
    name = path.name
    if name in _PROTECTED_NAMES or name.endswith('.pth'):
        return True
    if name.endswith('.py') and (name.startswith('test_') or name.endswith('_test.py')):
        return True
    parts = {part.lower() for part in path.parts[:-1]}
    return bool({'tests', 'test', 'testing'} & parts) and name.endswith('.py')


def _strip_prefix(path: str) -> str:
    path = path.split('\t')[0].strip()
    return path[2:] if path[:2] in ('a/', 'b/') else path


def gold_files(patch: str) -> List[str]:
    """Return the paths of non-test files touched by a unified diff, in order.

    Handles both `diff --git` patches and header-less patches that only carry
    `--- a/...` / `+++ b/...` lines (the format used in the public tasks.jsonl).
    """
    files: List[str] = []
    pre = None
    for line in patch.splitlines():
        header = _DIFF_HEADER.match(line)
        if header:
            candidate = header.group(2)
        elif line.startswith('--- '):
            pre = _strip_prefix(line[4:])
            continue
        elif line.startswith('+++ '):
            post = _strip_prefix(line[4:])
            candidate = pre if post == '/dev/null' else post
        else:
            continue
        if candidate and candidate != '/dev/null' and not is_protected(candidate) and candidate not in files:
            files.append(candidate)
    return files


def load_tasks(path: Path) -> List[Dict]:
    """Read tasks.jsonl into a list of dicts."""
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]
