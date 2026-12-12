# SWE-Gym task environments without Docker (G10, EXPERIMENTS.md). An image's layers are pulled over the registry HTTP
# API with their sha256 checked, unpacked into a root file system (whiteouts applied, device nodes skipped), and the
# repository at /testbed is reduced to one commit of the base snapshot, so no later commit, tag or remote is visible.
# Commands run inside the root with chroot as the image's unprivileged user and a cleared environment; the Kaggle GPU
# session has no network. Mode 'local' runs commands in a plain directory and exists only for the offline tests.
import hashlib
import json
import os
import posixpath
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SG_REGISTRY = 'https://registry-1.docker.io'
SG_TOKEN_URL = 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:{image}:pull'
SG_BASE_ENV = {'PATH': '/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:'
                       '/usr/sbin:/usr/bin:/sbin:/bin',
               'CONDA_PREFIX': '/opt/miniconda3/envs/testbed', 'CONDA_DEFAULT_ENV': 'testbed', 'TZ': 'Etc/UTC',
               'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8', 'PYTHONIOENCODING': 'utf-8', 'GIT_PAGER': 'cat', 'PAGER': 'cat',
               'TERM': 'dumb', 'NO_COLOR': '1'}
SG_GIT_IDENTITY = ['-c', 'user.name=base', '-c', 'user.email=base@localhost', '-c', 'commit.gpgsign=false']
SG_FIXED_DATE = {'GIT_AUTHOR_DATE': '2000-01-01T00:00:00Z', 'GIT_COMMITTER_DATE': '2000-01-01T00:00:00Z'}
SG_DEVICES = [('null', 1, 3), ('zero', 1, 5), ('random', 1, 8), ('urandom', 1, 9), ('tty', 5, 0)]
# Packages removed from a repository's task roots (a recorded deviation from the official image). The chroot has no
# /proc: mounting one needs CAP_SYS_ADMIN, which the Kaggle container lacks. bokeh imports psutil as an optional
# dependency and calls psutil.Process(os.getpid()) when bokeh.server.tornado is imported; that reads /proc/<pid>/stat,
# so the conftest plugin import fails and no test runs (G10-ENV Version 48: every bokeh reference patch "failed").
# Without psutil, bokeh skips that call.
SG_REMOVE_PACKAGES = {'bokeh/bokeh': ('psutil',)}


# --- registry -------------------------------------------------------------------------------------------------------

def sg_token(image: str) -> str:
    with urllib.request.urlopen(SG_TOKEN_URL.format(image=image), timeout=60) as response:
        return json.load(response)['token']


def sg_fetch_blob(image: str, digest: str, dest: Path, retries: int = 3) -> dict:
    """Download one blob to dest (skipped when dest already has the digest); returns {'digest', 'bytes', 'seconds'}."""
    dest = Path(dest)
    expected = digest.split(':', 1)[1]
    if dest.is_file() and sg_sha256(dest) == expected:
        return {'digest': digest, 'bytes': dest.stat().st_size, 'seconds': 0.0, 'cached': True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(retries):
        started = time.monotonic()
        try:
            request = urllib.request.Request(f'{SG_REGISTRY}/v2/{image}/blobs/{digest}',
                                             headers={'Authorization': f'Bearer {sg_token(image)}'})
            partial = dest.with_suffix('.part')
            sha = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=300) as response, open(partial, 'wb') as out:
                for chunk in iter(lambda: response.read(1 << 20), b''):
                    sha.update(chunk)
                    out.write(chunk)
            if sha.hexdigest() != expected:
                raise ValueError(f'sha256 mismatch for {digest}')
            partial.replace(dest)
            return {'digest': digest, 'bytes': dest.stat().st_size, 'seconds': round(time.monotonic() - started, 1),
                    'cached': False}
        except (urllib.error.URLError, ValueError, OSError) as caught:
            error = caught
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'blob {digest} of {image} failed after {retries} attempts: {error!r}')


def sg_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


# --- unpacking ------------------------------------------------------------------------------------------------------

def sg_member_path(name: str) -> str:
    """Normalized relative member path ('' for the root itself); raises on paths that leave the root."""
    path = posixpath.normpath('/' + name).lstrip('/')
    if path in ('', '.'):
        return ''
    if path.startswith('..'):
        raise ValueError(f'member outside the root: {name}')
    return path


def sg_inside(root: Path, rel: str) -> bool:
    """True when root/rel's parent directory resolves (following symlinks on this host) inside root."""
    parent = os.path.realpath(os.path.join(root, posixpath.dirname(rel)))
    real_root = os.path.realpath(root)
    return parent == real_root or parent.startswith(real_root + os.sep)


def sg_remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)


def sg_whiteouts(names) -> tuple:
    """(paths to delete, directories made opaque) from a layer's member names."""
    deleted, opaque = [], []
    for name in names:
        rel = sg_member_path(name)
        parent, base = posixpath.split(rel)
        if base == '.wh..wh..opq':
            opaque.append(parent)
        elif base.startswith('.wh.'):
            deleted.append(posixpath.join(parent, base[len('.wh.'):]))
    return deleted, opaque


def sg_unpack_layer(layer: Path, root: Path, use_gnu_tar: bool | None = None) -> dict:
    """Apply one gzip (or plain) tar layer on root. Whiteouts are applied to the lower layers first; existing files are
    unlinked before they are replaced, so files hard-linked from a shared lower root stay intact. Device nodes and
    members whose parent resolves outside root are skipped and counted."""
    root = Path(root)
    with tarfile.open(layer, 'r:*') as tar:
        members = tar.getmembers()
    deleted, opaque = sg_whiteouts(m.name for m in members)
    for rel in deleted:
        if sg_inside(root, rel):
            sg_remove(root / rel)
    for rel in opaque:
        target = root / rel
        if target.is_dir() and not target.is_symlink() and sg_inside(root, rel + '/x'):
            for child in target.iterdir():
                sg_remove(child)
    stats = {'members': len(members), 'whiteouts': len(deleted) + len(opaque), 'skipped_devices': 0,
             'skipped_outside': 0}
    keep = []
    for member in members:
        rel = sg_member_path(member.name)
        base = posixpath.basename(rel)
        if not rel or base.startswith('.wh.'):
            continue
        if member.ischr() or member.isblk() or member.isfifo():
            stats['skipped_devices'] += 1
            continue
        if not sg_inside(root, rel):
            stats['skipped_outside'] += 1
            continue
        target = root / rel
        if os.path.lexists(target) and not (member.isdir() and target.is_dir() and not target.is_symlink()):
            sg_remove(target)
        keep.append(member)
    if use_gnu_tar is None:
        use_gnu_tar = sg_has_gnu_tar()
    if use_gnu_tar:
        # The root entry ('.' or './') is never excluded: with GNU tar's leading-directory matching it would drop
        # every member under it.
        skip = {m.name for m in members if sg_member_path(m.name)} - {m.name for m in keep}
        skip |= {n[2:] for n in skip if n.startswith('./')} | {'./' + n for n in skip if not n.startswith('./')}
        excludes = root.parent / f'.{root.name}.exclude'
        excludes.write_text(''.join(n + '\n' for n in sorted(skip)), encoding='utf-8')
        try:
            subprocess.run(['tar', '-xf', str(layer), '-C', str(root), '--numeric-owner', '--anchored',
                            '--no-wildcards', '--exclude-from', str(excludes), '--warning=no-unknown-keyword'],
                           check=True, capture_output=True)
        finally:
            excludes.unlink()
    else:
        with tarfile.open(layer, 'r:*') as tar:
            for member in keep:
                tar.extract(member, root, numeric_owner=True, filter='fully_trusted')
    return stats


def sg_has_gnu_tar() -> bool:
    try:
        return 'GNU tar' in subprocess.run(['tar', '--version'], capture_output=True, text=True).stdout
    except OSError:
        return False


# --- task roots -----------------------------------------------------------------------------------------------------

def sg_common_prefix(tasks: list) -> list:
    """Layer digests every task's image starts with (unpacked once as the shared base root)."""
    first = [d for d, _ in tasks[0]['layers']]
    n = len(first)
    for task in tasks[1:]:
        digests = [d for d, _ in task['layers']]
        n = next((i for i in range(min(n, len(digests))) if digests[i] != first[i]), min(n, len(digests)))
    return first[:n]


def sg_git(repo: Path, *args, env=None, check=True) -> subprocess.CompletedProcess:
    full_env = dict(os.environ, **SG_FIXED_DATE, **(env or {}))
    return subprocess.run(['git', '-C', str(repo), *SG_GIT_IDENTITY, *args], capture_output=True, text=True,
                          check=check, env=full_env)


def sg_sanitize_testbed(root: Path, base_commit: str) -> dict:
    """Replace /testbed/.git with one commit holding the checked-out base snapshot. Files the original repository
    tracked are force-added, so tracked files that match .gitignore stay in the base commit. Returns the new tree and
    commit hashes (fixed author, date and message, so identical snapshots give identical commits), the original HEAD
    tree, and what the original repository exposed (refs, whether HEAD was the task's base commit)."""
    testbed = Path(root) / 'testbed'
    head = sg_git(testbed, 'rev-parse', 'HEAD', check=False).stdout.strip()
    head_tree = sg_git(testbed, 'rev-parse', 'HEAD^{tree}', check=False).stdout.strip()
    refs = sg_git(testbed, 'for-each-ref', '--format=%(refname)', check=False).stdout.split()
    status = sg_git(testbed, 'status', '--porcelain', '--untracked-files=no', check=False).stdout.strip()
    tracked = [p for p in sg_git(testbed, 'ls-files', '-z', check=False).stdout.split('\0')
               if p and os.path.lexists(testbed / p)]
    shutil.rmtree(testbed / '.git')
    sg_git(testbed, 'init', '-q', '-b', 'main')
    (testbed / '.git' / 'info').mkdir(parents=True, exist_ok=True)
    (testbed / '.git' / 'info' / 'exclude').write_text('__pycache__/\n*.pyc\n.pytest_cache/\n.mypy_cache/\n',
                                                       encoding='utf-8')
    sg_git(testbed, 'add', '-A')
    if tracked:
        listing = testbed.parent / '.tracked_paths'
        listing.write_text('\0'.join(tracked), encoding='utf-8')
        try:
            sg_git(testbed, 'add', '-f', f'--pathspec-from-file={listing}', '--pathspec-file-nul')
        finally:
            listing.unlink()
    sg_git(testbed, 'commit', '-q', '-m', 'base')
    tree = sg_git(testbed, 'rev-parse', 'HEAD^{tree}').stdout.strip()
    commit = sg_git(testbed, 'rev-parse', 'HEAD').stdout.strip()
    added = sg_git(testbed, 'ls-files', '-z').stdout.count('\0') - len(tracked)
    return {'original_head': head, 'head_is_base': head == base_commit, 'original_refs': len(refs),
            'original_tracked_changes': bool(status), 'original_tree': head_tree, 'tree': tree, 'commit': commit,
            'tree_matches_original': tree == head_tree, 'untracked_files_added': added}


def sg_remove_packages(root: Path, repo: str | None) -> list:
    """Remove SG_REMOVE_PACKAGES[repo] (the package directory or module and its dist-info/egg-info) from every conda
    environment's site-packages in root; returns the removed paths relative to root. Hard-linked copies elsewhere keep
    their files."""
    removed = []
    for name in SG_REMOVE_PACKAGES.get(repo, ()):
        for site in sorted(Path(root).glob('opt/miniconda3/envs/*/lib/python3*/site-packages')):
            hits = [site / name, site / f'{name}.py', *site.glob(f'{name}-*.dist-info'), *site.glob(f'{name}-*.egg-info')]
            for path in hits:
                if os.path.lexists(path):
                    sg_remove(path)
                    removed.append(str(path.relative_to(root)))
    return removed


def sg_prepare_root(root: Path, repo: str | None = None) -> dict:
    """Make a fresh root usable without mounts: device nodes (mknod; an OSError is raised when the host forbids it, since
    a regular-file /dev/null would silently break commands), an empty resolv.conf, a hosts file with localhost only,
    world-writable /tmp, no pip cache in /root, and the repository's SG_REMOVE_PACKAGES removed. Returns the device
    names, the unprivileged user's (uid, gid, home) and the removed package paths."""
    root = Path(root)
    removed = sg_remove_packages(root, repo)
    dev = root / 'dev'
    dev.mkdir(exist_ok=True)
    for name, major, minor in SG_DEVICES:
        path = dev / name
        if os.path.lexists(path):
            sg_remove(path)
        os.mknod(path, 0o20666, os.makedev(major, minor))
        os.chmod(path, 0o666)
    (root / 'etc').mkdir(exist_ok=True)
    for name, text in (('resolv.conf', ''), ('hosts', '127.0.0.1 localhost\n::1 localhost\n')):
        path = root / 'etc' / name
        if os.path.lexists(path):
            path.unlink()  # never write through a link shared with another root
        path.write_text(text, encoding='utf-8')
    for tmp in ('tmp', 'var/tmp'):
        (root / tmp).mkdir(parents=True, exist_ok=True)
        os.chmod(root / tmp, 0o1777)
    shutil.rmtree(root / 'root' / '.cache', ignore_errors=True)
    return {'devices': [d[0] for d in SG_DEVICES], 'user': sg_user(root), 'removed': removed}


def sg_user(root: Path, name: str = 'nonroot') -> tuple | None:
    """(uid, gid, home) of `name` in root's /etc/passwd, else None."""
    passwd = Path(root) / 'etc' / 'passwd'
    if not passwd.is_file():
        return None
    for line in passwd.read_text(encoding='utf-8', errors='replace').splitlines():
        parts = line.split(':')
        if len(parts) >= 6 and parts[0] == name:
            return int(parts[2]), int(parts[3]), parts[5]
    return None


def sg_clone_root(task_root: Path, dest: Path, owner: tuple | None) -> float:
    """A per-run root: everything hard-linked from task_root except /testbed, /tmp, /var/tmp, /root and /home, which
    are copied; /testbed and the user's home go to `owner` (uid, gid) when given. Returns seconds taken."""
    started = time.monotonic()
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    private = {'testbed', 'tmp', 'root', 'home'}
    dest.mkdir(parents=True)
    for entry in Path(task_root).iterdir():
        target = dest / entry.name
        if entry.is_symlink():
            os.symlink(os.readlink(entry), target)
        elif not entry.is_dir():
            os.link(entry, target)  # top-level files such as /miniconda.sh are large and never written
        elif entry.name in private:
            subprocess.run(['cp', '-a', str(entry), str(target)], check=True)
        else:
            subprocess.run(['cp', '-al', str(entry), str(target)], check=True)
    var_tmp = dest / 'var' / 'tmp'
    if var_tmp.exists():
        sg_remove(var_tmp)
        subprocess.run(['cp', '-a', str(Path(task_root) / 'var' / 'tmp'), str(var_tmp)], check=True)
    if owner is not None:
        uid, gid = owner[0], owner[1]
        for top in (dest / 'testbed', dest / owner[2].lstrip('/')) if len(owner) > 2 else (dest / 'testbed',):
            if top.exists():
                subprocess.run(['chown', '-R', '-h', f'{uid}:{gid}', str(top)], check=True)
    return round(time.monotonic() - started, 2)


def sg_kill_root(root: Path) -> int:
    """Kill every process whose root directory is `root` (chrooted runs, including ones that left their process group
    with setsid or timeout); returns how many were signalled. Needs /proc on the host."""
    real, killed = os.path.realpath(root), 0
    if not os.path.isdir('/proc'):
        return 0
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.readlink(f'/proc/{pid}/root') == real:
                os.kill(int(pid), 9)
                killed += 1
        except OSError:
            continue
    return killed


def sg_drain(stream, cap: int, sink: dict) -> None:
    """Read a pipe to its end, keeping the first `cap` bytes (sink['data']) and counting all of them (sink['total'])."""
    kept, total = [], 0
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        if total < cap:
            kept.append(chunk[:cap - total])
        total += len(chunk)
    sink['data'], sink['total'] = b''.join(kept), total


# --- running commands -----------------------------------------------------------------------------------------------

class SgSandbox:
    """Runs shell commands in one root at /testbed. mode 'chroot': chroot as `user` (uid, gid, home) or root when
    user is None; mode 'local': bash in root/testbed on this host (offline tests only)."""

    OUTPUT_CAP = 1_000_000  # bytes kept per stream; the rest is read and discarded

    def __init__(self, root: Path, mode: str = 'chroot', user: tuple | None = None, extra_env: dict | None = None):
        assert mode in ('chroot', 'local'), mode
        self.root, self.mode, self.user = Path(root), mode, user
        self.env = dict(SG_BASE_ENV, HOME=(user[2] if user else '/root'), **(extra_env or {}))
        if mode == 'local':
            self.env['PATH'] = os.environ.get('PATH', '/usr/bin:/bin')

    @property
    def workdir(self) -> Path:
        return self.root / 'testbed'

    def argv(self, command: str) -> list:
        script = f'cd /testbed && {command}' if self.mode == 'chroot' else command
        if self.mode == 'local':
            return ['bash', '-c', script]
        spec = [f'--userspec={self.user[0]}:{self.user[1]}'] if self.user else []
        return ['chroot', *spec, str(self.root), '/bin/bash', '-c', script]

    def kill_all(self) -> int:
        return sg_kill_root(self.root) if self.mode == 'chroot' else 0

    def run(self, command: str, timeout: float) -> dict:
        """{'exit_code', 'stdout', 'stderr', 'timed_out', 'seconds', 'output_bytes'}. Output beyond OUTPUT_CAP bytes per
        stream is discarded while it is read. On timeout the process group and every process in this root are
        killed."""
        import threading
        started = time.monotonic()
        cwd = str(self.workdir) if self.mode == 'local' else '/'
        proc = subprocess.Popen(self.argv(command), cwd=cwd, env=self.env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        sinks = [{'data': b'', 'total': 0}, {'data': b'', 'total': 0}]
        readers = [threading.Thread(target=sg_drain, args=(s, self.OUTPUT_CAP, k), daemon=True)
                   for s, k in ((proc.stdout, sinks[0]), (proc.stderr, sinks[1]))]
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            self.kill_all()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        for reader in readers:
            reader.join(timeout=5)  # a background child holding the pipe open must not block the run
        return {'exit_code': proc.returncode, 'stdout': sinks[0]['data'].decode('utf-8', errors='replace'),
                'stderr': sinks[1]['data'].decode('utf-8', errors='replace'), 'timed_out': timed_out,
                'seconds': round(time.monotonic() - started, 2), 'output_bytes': [sinks[0]['total'],
                                                                                  sinks[1]['total']]}

    def resolve(self, relpath: str) -> Path:
        """Host path of a file under /testbed; raises ValueError when it would leave /testbed."""
        rel = posixpath.normpath(relpath.strip().removeprefix('/testbed/').lstrip('/'))
        if rel in ('', '.') or rel.startswith('..'):
            raise ValueError(f'path outside the repository: {relpath}')
        path = self.workdir / rel
        real, base = os.path.realpath(path), os.path.realpath(self.workdir)
        if not real.startswith(base + os.sep):
            raise ValueError(f'path outside the repository: {relpath}')
        return path

    def chown(self, path: Path) -> None:
        if self.mode == 'chroot' and self.user is not None:
            os.chown(path, self.user[0], self.user[1])


SG_CHROOT_CHECKS = (('id', 'id -u'), ('python', 'python -c "import sys; print(sys.version.split()[0])"'),
                    ('devnull', 'echo ok > /dev/null && echo ok'), ('git', 'git rev-parse --short HEAD'))


def sg_chroot_check(root: Path, user: tuple | None, checks=SG_CHROOT_CHECKS) -> dict:
    """Whether a real root works: chroot into it (as `user` when given) and run bash, Python, /dev/null and git (a
    task root; a base root without /testbed takes checks[:3] after an empty /testbed is made). Exit 125 means chroot
    itself failed; 126/127 mean the command inside could not run."""
    box = SgSandbox(root, mode='chroot', user=user)
    out = {}
    for name, command in checks:
        try:
            result = box.run(command, timeout=60)
            out[name] = {'exit': result['exit_code'],
                         'out': (result['stdout'] + result['stderr']).strip()[-200:]}
        except OSError as error:  # no chroot binary
            out[name] = {'exit': None, 'out': repr(error)[:200]}
    out['ok'] = all(v['exit'] == 0 for v in out.values() if isinstance(v, dict))
    return out


def sg_probe_host(scratch: Path) -> dict:
    """What this host allows: uid, effective capabilities, chroot binary, mknod, unshare -n, CPUs and free disk. The
    chroot itself is tested on a real root (sg_chroot_check), since a minimal root has no loader."""
    scratch = Path(scratch)
    out = {'uid': os.geteuid(), 'cpus': os.cpu_count(), 'gnu_tar': sg_has_gnu_tar(),
           'chroot_binary': shutil.which('chroot')}
    try:
        status = Path('/proc/self/status').read_text()
        out['cap_eff'] = next((line.split()[1] for line in status.splitlines() if line.startswith('CapEff')), None)
    except OSError:
        out['cap_eff'] = None
    for path in ('/', '/kaggle/working', '/kaggle/tmp', '/tmp'):
        if os.path.isdir(path):
            usage = shutil.disk_usage(path)
            out[f'free_gib:{path}'] = round(usage.free / 2 ** 30, 1)
    probe = scratch / 'probe_root'
    shutil.rmtree(probe, ignore_errors=True)
    probe.mkdir(parents=True)
    try:
        os.mknod(probe / 'null', 0o20666, os.makedev(1, 3))
        out['mknod'] = True
    except OSError as error:
        out['mknod'] = repr(error)[:120]
    try:
        result = subprocess.run(['unshare', '-n', 'true'], capture_output=True, text=True, timeout=30)
        out['unshare_net'] = result.returncode == 0 or result.stderr.strip()[:200]
    except (OSError, subprocess.SubprocessError) as error:
        out['unshare_net'] = repr(error)[:200]
    shutil.rmtree(probe, ignore_errors=True)
    return out
