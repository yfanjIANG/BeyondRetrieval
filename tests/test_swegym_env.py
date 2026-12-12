"""Offline tests for posttraining/swegym/env.py (layer unpacking, task roots, sandbox) and grade.py."""
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining' / 'swegym'))
from load import sg_namespace  # noqa: E402

NS = sg_namespace(('common.py', 'env.py', 'grade.py'))


def make_layer(path: Path, entries: list) -> Path:
    """entries: (name, kind, payload) with kind in file, dir, symlink, fifo."""
    with tarfile.open(path, 'w:gz') as tar:
        for name, kind, payload in entries:
            info = tarfile.TarInfo(name)
            info.mode = 0o755 if kind == 'dir' else 0o644
            if kind == 'file':
                data = payload.encode()
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                continue
            info.type = {'dir': tarfile.DIRTYPE, 'symlink': tarfile.SYMTYPE, 'fifo': tarfile.FIFOTYPE}[kind]
            if kind == 'symlink':
                info.linkname = payload
            tar.addfile(info)
    return path


def test_member_path_rejects_escape():
    assert NS['sg_member_path']('./a/b') == 'a/b'
    assert NS['sg_member_path']('/abs/x') == 'abs/x'
    assert NS['sg_member_path']('./') == ''
    assert NS['sg_member_path']('../x') == 'x'  # normalized against the root, cannot climb above it


def test_unpack_applies_whiteouts_and_opaque_dirs(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    lower = make_layer(tmp_path / 'l1.tgz', [('a', 'dir', None), ('a/x', 'file', 'x1'), ('a/y', 'file', 'y1'),
                                             ('b', 'dir', None), ('b/z', 'file', 'z1'), ('c', 'symlink', 'a'),
                                             ('dev', 'dir', None), ('dev/pipe', 'fifo', None)])
    upper = make_layer(tmp_path / 'l2.tgz', [('a/.wh.x', 'file', ''), ('b/.wh..wh..opq', 'file', ''),
                                             ('b/w', 'file', 'w2'), ('a/y', 'file', 'y2')])
    stats1 = NS['sg_unpack_layer'](lower, root, use_gnu_tar=False)
    assert stats1['skipped_devices'] == 1
    NS['sg_unpack_layer'](upper, root, use_gnu_tar=False)
    assert not (root / 'a' / 'x').exists()
    assert (root / 'a' / 'y').read_text() == 'y2'
    assert sorted(p.name for p in (root / 'b').iterdir()) == ['w']
    assert os.readlink(root / 'c') == 'a'
    assert not list(root.rglob('.wh.*'))


def test_replacing_a_file_keeps_hard_linked_base_intact(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    NS['sg_unpack_layer'](make_layer(tmp_path / 'l1.tgz', [('f', 'file', 'base')]), base, use_gnu_tar=False)
    clone = tmp_path / 'clone'
    subprocess.run(['cp', '-al', str(base), str(clone)], check=True)
    assert (clone / 'f').stat().st_ino == (base / 'f').stat().st_ino
    NS['sg_unpack_layer'](make_layer(tmp_path / 'l2.tgz', [('f', 'file', 'task')]), clone, use_gnu_tar=False)
    assert (base / 'f').read_text() == 'base' and (clone / 'f').read_text() == 'task'


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def make_repo(root: Path) -> str:
    """A testbed with a future commit and a tag, checked out at the first commit; returns the base commit."""
    testbed = root / 'testbed'
    (testbed / 'pkg').mkdir(parents=True)
    (testbed / 'tests').mkdir()
    (testbed / 'pkg' / '__init__.py').write_text('')
    (testbed / 'pkg' / 'calc.py').write_text('def add(a, b):\n    return a - b\n')
    (testbed / 'tests' / 'test_calc.py').write_text('from pkg.calc import add\n\n\ndef test_small():\n'
                                                    '    assert add(0, 0) == 0\n')
    git(testbed, 'init', '-q', '-b', 'master')
    git(testbed, 'add', '-A')
    git(testbed, 'commit', '-q', '-m', 'base')
    base = git(testbed, 'rev-parse', 'HEAD')
    (testbed / 'pkg' / 'calc.py').write_text('def add(a, b):\n    return a + b  # the future fix\n')
    git(testbed, 'commit', '-qam', 'future fix')
    git(testbed, 'tag', 'v9')
    git(testbed, 'checkout', '-q', base)
    return base


def test_sanitize_leaves_one_base_commit(tmp_path):
    base = make_repo(tmp_path)
    tree = git(tmp_path / 'testbed', 'rev-parse', f'{base}^{{tree}}')
    info = NS['sg_sanitize_testbed'](tmp_path, base)
    testbed = tmp_path / 'testbed'
    assert info['head_is_base'] and info['original_refs'] >= 2
    assert info['tree'] == tree
    assert git(testbed, 'rev-list', '--all', '--count') == '1'
    assert git(testbed, 'tag') == ''
    assert 'future' not in git(testbed, 'log', '--all', '-p')
    again = tmp_path / 'again'
    (again / 'testbed').mkdir(parents=True)
    subprocess.run(['cp', '-a', str(testbed / 'pkg'), str(testbed / 'tests'), str(again / 'testbed')], check=True)
    git(again / 'testbed', 'init', '-q')
    assert NS['sg_sanitize_testbed'](again, 'x')['commit'] == info['commit']  # fixed identity and date


def test_clone_root_copies_private_dirs_and_links_the_rest(tmp_path):
    task = tmp_path / 'task'
    for d in ('testbed', 'opt/env', 'tmp', 'var/tmp', 'home/nonroot'):
        (task / d).mkdir(parents=True)
    (task / 'opt' / 'env' / 'lib.py').write_text('shared')
    (task / 'testbed' / 'code.py').write_text('mine')
    os.symlink('opt', task / 'link')
    dest = tmp_path / 'run'
    NS['sg_clone_root'](task, dest, owner=None)
    assert (dest / 'opt' / 'env' / 'lib.py').stat().st_ino == (task / 'opt' / 'env' / 'lib.py').stat().st_ino
    assert (dest / 'testbed' / 'code.py').stat().st_ino != (task / 'testbed' / 'code.py').stat().st_ino
    assert os.readlink(dest / 'link') == 'opt'


def test_local_sandbox_runs_times_out_and_guards_paths(tmp_path):
    (tmp_path / 'testbed').mkdir()
    box = NS['SgSandbox'](tmp_path, mode='local')
    result = box.run('echo hi; echo err >&2; exit 3', timeout=10)
    assert (result['exit_code'], result['stdout'], result['stderr']) == (3, 'hi\n', 'err\n')
    slow = box.run('sleep 5; echo late', timeout=0.5)
    assert slow['timed_out'] and 'late' not in slow['stdout']
    assert box.resolve('/testbed/a/b.py') == tmp_path / 'testbed' / 'a' / 'b.py'
    for bad in ('../x', '/etc/passwd/../../x/..', '.'):
        with pytest.raises(ValueError):
            box.resolve(bad)
    os.symlink('/etc', tmp_path / 'testbed' / 'out')
    with pytest.raises(ValueError):
        box.resolve('out/passwd')


def test_chroot_argv_uses_numeric_user_and_cleared_env(tmp_path):
    box = NS['SgSandbox'](tmp_path, mode='chroot', user=(1000, 1000, '/home/nonroot'))
    argv = box.argv('pytest -q')
    assert argv[:3] == ['chroot', '--userspec=1000:1000', str(tmp_path)]
    assert argv[-1] == 'cd /testbed && pytest -q'
    assert box.env['HOME'] == '/home/nonroot' and 'KAGGLE_USERNAME' not in box.env


def test_output_is_capped_while_read(tmp_path):
    (tmp_path / 'testbed').mkdir()
    box = NS['SgSandbox'](tmp_path, mode='local')
    box.OUTPUT_CAP = 1000
    result = box.run("python3 -c \"import sys; sys.stdout.write('x' * 3_000_000)\"", timeout=60)
    assert len(result['stdout']) == 1000 and result['output_bytes'][0] == 3_000_000


def test_escaped_background_child_does_not_block_a_timeout(tmp_path):
    import time
    (tmp_path / 'testbed').mkdir()
    box = NS['SgSandbox'](tmp_path, mode='local')
    started = time.monotonic()
    result = box.run('python3 -c "import os, time; os.setsid(); time.sleep(60)" & sleep 30', timeout=1)
    assert result['timed_out'] and time.monotonic() - started < 20


def test_remove_packages_only_for_listed_repositories(tmp_path):
    site = tmp_path / 'opt' / 'miniconda3' / 'envs' / 'testbed' / 'lib' / 'python3.10' / 'site-packages'
    for rel in ('psutil/__init__.py', 'psutil-5.9.8.dist-info/METADATA', 'psutil_extra/__init__.py',
                'numpy/__init__.py'):
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text('x')
    linked = tmp_path / 'linked'
    subprocess.run(['cp', '-al', str(tmp_path / 'opt'), str(linked)], check=True)
    assert NS['sg_remove_packages'](tmp_path, 'pydantic/pydantic') == []
    removed = NS['sg_remove_packages'](tmp_path, 'bokeh/bokeh')
    assert sorted(removed) == ['opt/miniconda3/envs/testbed/lib/python3.10/site-packages/psutil',
                               'opt/miniconda3/envs/testbed/lib/python3.10/site-packages/psutil-5.9.8.dist-info']
    assert sorted(p.name for p in site.iterdir()) == ['numpy', 'psutil_extra']
    assert (linked / 'miniconda3' / 'envs' / 'testbed' / 'lib' / 'python3.10' / 'site-packages' / 'psutil').is_dir()


def test_sanitize_keeps_tracked_files_that_match_gitignore(tmp_path):
    base = make_repo(tmp_path)
    testbed = tmp_path / 'testbed'
    git(testbed, 'checkout', '-q', '-b', 'tmp', base)
    (testbed / '.gitignore').write_text('*.dat\n')
    (testbed / 'fixture.dat').write_text('kept')
    git(testbed, 'add', '.gitignore')
    git(testbed, 'add', '-f', 'fixture.dat')
    git(testbed, 'commit', '-qm', 'tracked ignored file')
    head_tree = git(testbed, 'rev-parse', 'HEAD^{tree}')
    info = NS['sg_sanitize_testbed'](tmp_path, 'x')
    assert 'fixture.dat' in git(testbed, 'ls-files')
    assert info['tree'] == head_tree and info['tree_matches_original']
