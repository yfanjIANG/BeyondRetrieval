"""Offline tests for posttraining/swegym/grade.py: log parsers, resolution rule, patch filter, end-to-end controls."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining' / 'swegym'))
from load import sg_namespace  # noqa: E402
from test_swegym_env import make_repo  # noqa: E402

NS = sg_namespace(('common.py', 'env.py', 'grade.py'))

PYTEST_LOG = """
tests/test_a.py::test_one PASSED
=========================== short test summary info ============================
PASSED tests/test_a.py::test_one
FAILED tests/test_a.py::test_two - AssertionError: assert 1 == 2
ERROR tests/test_b.py::test_setup - fixture 'x' not found
SKIPPED [1] tests/test_c.py:4: no network
XFAIL tests/test_a.py::test_known - reason
"""


def test_parse_pytest_matches_swebench():
    status = NS['sg_parse_pytest'](PYTEST_LOG)
    assert status['tests/test_a.py::test_one'] == 'PASSED'
    assert status['tests/test_a.py::test_two'] == 'FAILED'
    assert status['tests/test_b.py::test_setup'] == 'ERROR'
    assert status['tests/test_a.py::test_known'] == 'XFAIL'
    assert status["[1]"] == "SKIPPED"  # as upstream: skipped summary lines carry no test id


def test_parse_pydantic_reads_verbose_lines():
    log = ('tests/test_main.py::test_ok PASSED\n'
           '\x1b[31mFAILED\x1b[0m tests/test_main.py::test_bad - ValueError\n'
           'tests/test_main.py::test_slow[case-1] FAILED\n')
    status = NS['sg_parse_pytest_pydantic'](log)
    assert status == {'tests/test_main.py::test_ok': 'PASSED', 'tests/test_main.py::test_bad': 'FAILED',
                      'tests/test_main.py::test_slow[case-1]': 'FAILED'}


def test_report_requires_every_listed_test():
    task = {'FAIL_TO_PASS': ['t::a', 't::b'], 'PASS_TO_PASS': ['t::c', 't::d']}
    ok = NS['sg_report']({'t::a': 'PASSED', 't::b': 'XFAIL', 't::c': 'PASSED', 't::d': 'PASSED'}, task)
    assert ok['resolved']
    missing = NS['sg_report']({'t::a': 'PASSED', 't::b': 'PASSED', 't::c': 'PASSED'}, task)
    assert not missing['resolved'] and missing['p2p_failure'] == ['t::d']
    skipped = NS['sg_report']({'t::a': 'PASSED', 't::b': 'PASSED', 't::c': 'PASSED', 't::d': 'SKIPPED'}, task)
    assert skipped['resolved']  # SKIPPED counts as neither success nor failure, as upstream
    assert not NS['sg_report']({}, {'FAIL_TO_PASS': [], 'PASS_TO_PASS': []})['resolved']


def test_filter_patch_drops_protected_sections():
    diff = ('diff --git a/pkg/calc.py b/pkg/calc.py\n--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -1 +1 @@\n-a\n+b\n'
            'diff --git a/tests/test_calc.py b/tests/test_calc.py\n--- a/tests/test_calc.py\n'
            '+++ b/tests/test_calc.py\n@@ -1 +1 @@\n-x\n+y\n'
            'diff --git a/setup.py b/setup.py\nnew file mode 100644\n--- /dev/null\n+++ b/setup.py\n@@ -0,0 +1 @@\n+z\n')
    kept, dropped = NS['sg_filter_patch'](diff)
    assert NS['sg_patch_files'](kept) == ['pkg/calc.py']
    assert dropped == ['tests/test_calc.py', 'setup.py']
    for path, protected in (('conans/test/utils/x.py', True), ('pkg/testing_utils.py', False),
                            ('src/test_helpers.py', True), ('docs/conf.py', False), ('pyproject.toml', True)):
        assert NS['sg_protected'](path) is protected, path


def toy_task(root: Path, ns: dict | None = None) -> dict:
    ns = ns or NS
    base = make_repo(root)
    ns['sg_sanitize_testbed'](root, base)
    gold = ('diff --git a/pkg/calc.py b/pkg/calc.py\n--- a/pkg/calc.py\n+++ b/pkg/calc.py\n'
            '@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n')
    test_patch = ('diff --git a/tests/test_calc.py b/tests/test_calc.py\n--- a/tests/test_calc.py\n'
                  '+++ b/tests/test_calc.py\n@@ -3,3 +3,7 @@ from pkg.calc import add\n \n def test_small():\n'
                  '     assert add(0, 0) == 0\n+\n+\n+def test_add():\n+    assert add(2, 3) == 5\n')
    ns['SG_TEST_CMD']['toy/toy'] = f'{sys.executable} -m pytest -rA -p no:cacheprovider'
    return {'instance_id': 'toy__toy-1', 'repo': 'toy/toy', 'patch': gold, 'test_patch': test_patch,
            'FAIL_TO_PASS': ['tests/test_calc.py::test_add'], 'PASS_TO_PASS': ['tests/test_calc.py::test_small']}


def test_controls_end_to_end_on_a_toy_repository(tmp_path):
    root = tmp_path / 'task_root'
    task = toy_task(root)
    work = tmp_path / 'work'
    work.mkdir()
    empty = NS['sg_grade'](task, '', root, work, mode='local', timeout=120, label='empty')
    gold = NS['sg_grade'](task, task['patch'], root, work, mode='local', timeout=120, label='gold')
    assert empty['applied'] and not empty['resolved'] and empty['f2p_failure'] == ['tests/test_calc.py::test_add']
    assert gold['resolved'] and gold['parsed'] == 2, gold.get('log', '')[-800:]
    assert NS['sg_control_verdict'](empty, gold) == 'valid'
    broken = NS['sg_grade'](task, task['patch'].replace('a - b', 'a * b'), root, work, mode='local', timeout=120,
                            label='broken')
    assert not broken['applied'] and broken['apply_error']
    # the task root is untouched by grading
    assert 'a - b' in (root / 'testbed' / 'pkg' / 'calc.py').read_text()
    assert not list(work.iterdir())
    status = subprocess.run(['git', '-C', str(root / 'testbed'), 'status', '--porcelain'], capture_output=True,
                            text=True).stdout
    assert status == ''


def test_parsers_ignore_lines_without_a_test_id():
    log = 'FAILED\nsomething_XFAIL\nPASSED t::a\n   FAILED\n'
    assert NS['sg_parse_pytest'](log) == {'t::a': 'PASSED'}
    assert NS['sg_parse_pytest_pydantic'](log) == {'t::a': 'PASSED'}


def test_empty_or_all_skipped_pass_to_pass_follows_upstream():
    assert NS['sg_report']({'t::a': 'PASSED'}, {'FAIL_TO_PASS': ['t::a'], 'PASS_TO_PASS': []})['resolved']
    skipped = NS['sg_report']({'t::a': 'PASSED', 't::b': 'SKIPPED'}, {'FAIL_TO_PASS': ['t::a'],
                                                                      'PASS_TO_PASS': ['t::b']})
    assert skipped['resolved']
