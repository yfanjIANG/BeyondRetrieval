"""Load the SWE-Gym modules into one namespace, as the notebook cell does (the files are not a package)."""
from pathlib import Path

SG_DIR = Path(__file__).resolve().parent
SG_ORDER = ('common.py', 'env.py', 'grade.py', 'agent.py', 'traj.py')


def sg_source(names=SG_ORDER) -> str:
    return '\n\n'.join((SG_DIR / name).read_text(encoding='utf-8') for name in names)


def sg_namespace(names=SG_ORDER, extra: dict | None = None) -> dict:
    namespace = {'__name__': 'swegym_ns', **(extra or {})}
    for name in names:
        exec(compile((SG_DIR / name).read_text(encoding='utf-8'), str(SG_DIR / name), 'exec'), namespace)
    return namespace
