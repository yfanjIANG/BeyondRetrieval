# G10-ENV (EXPERIMENTS.md, G10): the CPU session with Internet that freezes the G10 task environments. It probes what
# the host allows (chroot, mknod, user), pulls every candidate image's layers into /kaggle/working/g10_layers (sha256
# checked; this version's output is attached to the GPU session, which runs offline), rebuilds each task root,
# reduces /testbed to one base commit, checks the unprivileged user can run the repository's tests, and grades the
# empty and the reference patch once. No model runs here. Needs G10_TASKS (the frozen candidates) and the swegym
# modules (common.py, env.py, grade.py) in the namespace.
import concurrent.futures
import threading
import traceback
import zipfile

G10_OUT = Path('/kaggle/working/g10_env')
G10_LAYERS = Path('/kaggle/working/g10_layers')
G10_SCRATCH = Path('/tmp/g10')
G10_CONTROL_TIMEOUT = 900
G10_LOCK = threading.Lock()


def g10_log(tag, payload):
    print(f'{tag} ' + json.dumps(payload, default=str), flush=True)


def g10_fetch_all(tasks, workers=4):
    """Every distinct layer of every candidate, deduplicated by digest; returns per-blob fetch rows."""
    blobs = {}
    for task in tasks:
        for digest, _ in task['layers']:
            blobs.setdefault(digest, task['image'])
    G10_LAYERS.mkdir(parents=True, exist_ok=True)

    def one(item):
        digest, image = item
        return sg_fetch_blob(image, digest, G10_LAYERS / digest.replace(':', '_'))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, sorted(blobs.items())))


def g10_build_base(prefix):
    base = G10_SCRATCH / 'base_root'
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    stats = [sg_unpack_layer(G10_LAYERS / d.replace(':', '_'), base) for d in prefix]
    return base, stats


def g10_build_task_root(task, base, prefix_len):
    """The task's root: the shared base cloned with hard links, its remaining layers applied, /testbed sanitized."""
    started = time.monotonic()
    root = G10_SCRATCH / 'tasks' / task['instance_id']
    if root.exists():
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['cp', '-al', str(base), str(root)], check=True)
    layer_stats = [sg_unpack_layer(G10_LAYERS / d.replace(':', '_'), root) for d, _ in task['layers'][prefix_len:]]
    git = sg_sanitize_testbed(root, task['base_commit'])
    prepared = sg_prepare_root(root, task['repo'])
    sizes = subprocess.run(f"du -sxm {root}/testbed {root}/root {root}/home {root}/opt 2>/dev/null", shell=True,
                           capture_output=True, text=True).stdout.split()
    return root, {'layers': layer_stats, 'git': git, 'prepare': prepared, 'mib': dict(zip(sizes[1::2], sizes[::2])),
                  'build_seconds': round(time.monotonic() - started, 1)}


def g10_user_check(task, root, user):
    """As the unprivileged user in a per-run clone: identity, Python, git, and test collection for the test files the
    base already has (the agent's view: no test patch)."""
    clone = G10_SCRATCH / 'runs' / f"{task['instance_id']}_usercheck"
    sg_clone_root(root, clone, owner=user)
    try:
        box = SgSandbox(clone, mode='chroot', user=user)
        existing = [p for p in sg_test_directives(task['test_patch']) if (clone / 'testbed' / p).exists()]
        checks = {'id': 'id', 'python': 'python -c "import sys; print(sys.version.split()[0])"',
                  'git': 'git status --porcelain | head -5; git log --oneline | head -3',
                  'net': 'python -c "import socket; socket.create_connection((\'pypi.org\', 443), 5)" 2>&1 | tail -1',
                  'collect': f"timeout 300 pytest --collect-only -q {' '.join(existing[:2])} 2>&1 | tail -3"
                  if existing else 'echo no existing test file'}
        out = {}
        for name, command in checks.items():
            result = box.run(command, timeout=360)
            out[name] = {'exit': result['exit_code'], 'out': (result['stdout'] + result['stderr']).strip()[-400:],
                         'seconds': result['seconds']}
        return out
    finally:
        subprocess.run(['rm', '-rf', str(clone)], capture_output=True)


def g10_task(task, base, prefix_len, mode):
    record = {'instance_id': task['instance_id'], 'repo': task['repo'], 'role': task['role']}
    root = None
    try:
        root, built = g10_build_task_root(task, base, prefix_len)
        record.update(built)
        user = record['prepare']['user']
        if user is None:
            raise RuntimeError('no nonroot user in /etc/passwd')
        record['user_check'] = g10_user_check(task, root, user)
        work = G10_SCRATCH / 'grading' / task['instance_id']
        work.mkdir(parents=True, exist_ok=True)
        empty = sg_grade(task, '', root, work, mode=mode, timeout=G10_CONTROL_TIMEOUT, label='empty')
        gold = sg_grade(task, task['patch'], root, work, mode=mode, timeout=G10_CONTROL_TIMEOUT, label='gold')
        for row in (empty, gold):
            sg_save_log(row, G10_OUT / 'logs' / task['instance_id'] / f"{row['mode']}.log")
        record['controls'] = {'empty': sg_row_summary(empty), 'gold': sg_row_summary(gold)}
        record['verdict'] = sg_control_verdict(empty, gold)
    except Exception as error:  # one task's failure is a recorded exclusion, not a crashed session
        record['verdict'] = f'infra: {error!r}'[:300]
        record['traceback'] = traceback.format_exc()[-2000:]
    finally:
        if root is not None:
            subprocess.run(['rm', '-rf', str(root)], capture_output=True)
    g10_log('G10_ENV_TASK', {k: record.get(k) for k in ('instance_id', 'role', 'verdict', 'build_seconds')}
            | {'empty_s': record.get('controls', {}).get('empty', {}).get('seconds'),
               'gold_s': record.get('controls', {}).get('gold', {}).get('seconds'),
               'removed': record.get('prepare', {}).get('removed')})
    return record


def g10_env_run():
    started = time.monotonic()
    G10_OUT.mkdir(parents=True, exist_ok=True)
    G10_SCRATCH.mkdir(parents=True, exist_ok=True)
    result = {'host': sg_probe_host(G10_SCRATCH), 'tasks': [], 'fetch': [], 'selected': []}
    g10_log('G10_ENV_HOST', result['host'])
    tasks = G10_TASKS['candidates']
    result['fetch'] = g10_fetch_all(tasks)
    result['fetch_gib'] = round(sum(r['bytes'] for r in result['fetch']) / 2 ** 30, 2)
    g10_log('G10_ENV_FETCH', {'blobs': len(result['fetch']), 'gib': result['fetch_gib'],
                              'seconds': round(sum(r['seconds'] for r in result['fetch']), 1)})
    prefix = sg_common_prefix(tasks)
    mode = 'none'
    try:  # the chroot test needs a real root (loader, libc, bash), so it runs on the shared base
        base, base_stats = g10_build_base(prefix)
        sg_prepare_root(base)
        (base / 'testbed').mkdir()
        result['chroot_base'] = sg_chroot_check(base, sg_user(base), SG_CHROOT_CHECKS[:3])
        result['chroot_base_root'] = sg_chroot_check(base, None, SG_CHROOT_CHECKS[:3])
        (base / 'testbed').rmdir()
        mode = 'chroot' if result['chroot_base']['ok'] else 'none'
        result.update({'shared_prefix_layers': len(prefix), 'base_stats': base_stats})
    except Exception as error:  # e.g. mknod refused: recorded; the layers above are already saved
        result['base_error'] = repr(error)[:500]
        result['traceback'] = traceback.format_exc()[-2000:]
    result['mode'] = mode
    g10_log('G10_ENV_CHROOT', {'mode': mode, 'nonroot': result.get('chroot_base'),
                               'root': result.get('chroot_base_root'), 'error': result.get('base_error')})
    if mode != 'chroot':
        result['stop'] = 'base root or chroot check failed: see chroot_base / base_error'
    else:
        free = result['host'].get('free_gib:/tmp') or result['host'].get('free_gib:/') or 0
        workers = max(1, min(4, (os.cpu_count() or 2) // 2, int(free // 25)))
        result['workers'] = workers
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            result['tasks'] = list(pool.map(lambda t: g10_task(t, base, len(prefix), mode), tasks))
        for repo, quota in G10_TASKS['quota'].items():
            valid = [r['instance_id'] for r in sorted(result['tasks'], key=lambda r: next(
                t['order_rank'] for t in tasks if t['instance_id'] == r['instance_id']))
                if r['repo'] == repo and r['verdict'] == 'valid']
            result['selected'] += valid[:quota]
    result['seconds'] = round(time.monotonic() - started, 1)
    (G10_OUT / 'g10_env_result.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')
    with zipfile.ZipFile('/kaggle/working/g10_env_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in G10_OUT.rglob('*'):
            if path.is_file():
                zf.write(path, path.relative_to(G10_OUT.parent))
    shutil.rmtree(G10_SCRATCH, ignore_errors=True)
    g10_log('G10_ENV_RESULT', {'mode': mode, 'selected': result['selected'], 'seconds': result['seconds'],
                               'verdicts': {r['instance_id']: r['verdict'] for r in result['tasks']},
                               'stop': result.get('stop')})
    return result


if RUN_MODE == 'g10_env':
    G10_ENV_RESULT = g10_env_run()
else:
    print("Skipped: set RUN_MODE = 'g10_env' to run the G10 environment session.")
