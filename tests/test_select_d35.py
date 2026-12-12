"""Offline tests for posttraining/swegym/select_d35.py: single-file filter, issue-names-file levels, quotas, seeded
order, image and size rules. The registry is replaced by a function, so nothing touches the network."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('select_d35', ROOT / 'posttraining' / 'swegym' / 'select_d35.py')
D35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D35)


def diff(*paths):
    return ''.join(f'diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-x\n+y\n' for p in paths)


def test_ref_source_file_needs_exactly_one_changed_python_file():
    assert D35.ref_source_file(diff('src/pkg/mod.py')) == 'src/pkg/mod.py'
    assert D35.ref_source_file(diff('pkg/a.py', 'pkg/b.py')) is None
    assert D35.ref_source_file(diff('pkg/a.py', 'docs/changes.rst')) is None
    assert D35.ref_source_file(diff('setup.cfg')) is None


def test_issue_names_file_levels():
    f = 'src/pydantic/main.py'
    assert D35.issue_names_file('see src/pydantic/main.py line 3', f) == 'path'
    assert D35.issue_names_file('File "/x/site-packages/pydantic/main.py", line 9', f) == 'path'
    assert D35.issue_names_file('pydantic.main.BaseModel breaks', f) == 'module'
    assert D35.issue_names_file('the bug is in main.py somewhere', f) == 'basename'
    assert D35.issue_names_file('BaseModel.copy() drops fields', f) == 'none'
    assert D35.issue_names_file('my_main.py is unrelated, so is pydantic.mainframe', f) == 'none'
    assert D35.issue_names_file('edit __init__.py', 'pkg/sub/__init__.py') == 'none'
    assert D35.issue_names_file('pkg.sub is broken', 'pkg/sub/__init__.py') == 'module'


def test_proportional_quota_uses_largest_remainders():
    assert D35.proportional_quota({'bokeh': 6, 'conan': 39, 'hydra': 23, 'pydantic': 37}, 32) == {
        'bokeh': 2, 'conan': 12, 'hydra': 7, 'pydantic': 11}


def row(iid, repo, files=('pkg/mod.py',), issue='something fails', f2p=('t::a',)):
    return {'instance_id': iid, 'repo': repo, 'patch': diff(*files), 'test_patch': diff('tests/test_mod.py'),
            'problem_statement': issue, 'FAIL_TO_PASS': list(f2p), 'PASS_TO_PASS': [], 'version': '1.0',
            'base_commit': 'abc', 'created_at': '2023'}


def manifest_of(sizes, missing=()):
    def fn(image):
        if image in missing:
            raise KeyError('missing')
        return {'manifest_digest': 'm', 'config_digest': 'c', 'layers': [['sha256:base', 100], [f'sha256:{image}', sizes]]}
    return fn


def test_select_respects_pool_rules_order_quota_and_backups():
    rows = [row(f'r__a-{i}', 'r/a') for i in range(6)] + [
        row('r__a-multi', 'r/a', files=('pkg/a.py', 'pkg/b.py')),
        row('r__a-named', 'r/a', issue='broken in pkg/mod.py'),
        row('r__a-g10', 'r/a'),
        row('r__a-nof2p', 'r/a', f2p=())]
    out = D35.select(rows, dev_repos=['r/a'], used_ids={'r__a-g10'}, total=3, backups=1, cap_bytes=10 ** 12,
                     manifest_fn=manifest_of(10))
    ids = [c['instance_id'] for c in out['candidates']]
    expected = sorted((f'r__a-{i}' for i in range(6)), key=D35.order_key)[:4]
    assert ids == expected
    assert [c['role'] for c in out['candidates']] == ['primary'] * 3 + ['backup']
    assert all(c['hint_path'] == 'pkg/mod.py' and c['issue_names_file'] == 'none' for c in out['candidates'])
    assert out['quota'] == {'r/a': 3} and out['pool_counts']['r/a'] == {'unnamed': 6, 'named': 1}
    reasons = {e['instance_id']: e['reason'] for e in out['exclusions_before_cut']}
    assert reasons['r__a-multi'].startswith('reference patch changes') and 'G10' in reasons['r__a-g10']
    assert 'names the file (path)' in reasons['r__a-named'] and 'FAIL_TO_PASS' in reasons['r__a-nof2p']


def test_missing_images_are_skipped_and_the_size_cap_drops_backups_first():
    rows = [row(f'r__a-{i}', 'r/a') for i in range(5)]
    order = sorted((f'r__a-{i}' for i in range(5)), key=D35.order_key)
    missing = {D35.image_name(order[0])}
    out = D35.select(rows, dev_repos=['r/a'], used_ids=set(), total=2, backups=2, cap_bytes=100 + 3 * 1000,
                     manifest_fn=manifest_of(1000, missing))
    assert [c['instance_id'] for c in out['candidates']] == order[1:4]  # order[4] (last backup) dropped by the cap
    assert out['size_cap']['dropped'] == [order[4]] and out['size_cap']['bytes'] == 100 + 3 * 1000
    assert any('image unavailable' in e['reason'] for e in out['exclusions_before_cut'])
