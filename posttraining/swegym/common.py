# Shared rules for the SWE-Gym line (G10): which paths a model patch may not change, and patch file lists. The notebook
# runs common.py, env.py, grade.py, agent.py and traj.py in one namespace, in that order; select_g10.py and the tests
# load them the same way (posttraining/swegym/load.py).
import posixpath
import re

SG_PROTECTED_DIRS = frozenset({'tests', 'test', 'testing', '.github', '.git', '.circleci'})
SG_PROTECTED_FILES = frozenset({'conftest.py', 'setup.cfg', 'pytest.ini', 'tox.ini', 'pyproject.toml', 'setup.py',
                                'noxfile.py', 'Makefile', '.coveragerc', 'requirements.txt'})


def sg_protected(path: str) -> bool:
    """True for paths the grader never takes from a model patch: tests, test configuration and CI files."""
    parts = posixpath.normpath(path).split('/')
    name = parts[-1]
    return (any(p in SG_PROTECTED_DIRS for p in parts[:-1]) or name in SG_PROTECTED_FILES
            or (name.endswith('.py') and (name.startswith('test_') or name.endswith('_test.py'))))


def sg_patch_files(patch: str) -> list:
    """Destination paths of a git diff, in order, without repeats."""
    return list(dict.fromkeys(re.findall(r'diff --git a/.* b/(.*)', patch or '')))
