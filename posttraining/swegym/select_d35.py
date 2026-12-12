"""Freeze the D35 tasks (EXPERIMENTS.md, D35): does naming the file the reference fix modifies let E4B fix tasks it
otherwise misses? The rule reads only task metadata, never model output:
1. Pool: the four G10 development repositories (bokeh, conan, hydra, pydantic). The SWE-Gym training pool and the
   planned SWE-bench Verified test set stay untouched.
2. G10's run conditions (select_g10.eligibility); every G10 candidate is excluded (used in G10).
3. The reference patch changes exactly one file and it is a .py file; that path is the arm-B hint.
4. The issue does not already name that file: no repository path, no dotted module, no file name (issue_names_file).
   Named tasks are counted and recorded, not drawn.
5. Order: within each repository by sha256(f"{SD_SEED}:{instance_id}"); quotas proportional to the unnamed pool
   (largest remainders); `quota + backups` tasks per repository with an image on the registry.
6. Size cap: the distinct layers of all candidates must fit SD_CAP_BYTES (the GPU session reads them from one
   /kaggle/working output of about 19.5 GiB); over the cap, backups go first, latest rank first, then primaries.

Usage: python3 -I posttraining/swegym/select_d35.py data/swegym/swegym_train.parquet posttraining/configs/d35_tasks.json
"""
import hashlib
import importlib.util
import json
import re
import sys
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('select_g10', HERE / 'select_g10.py')
G10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G10)

SD_SEED = 20261119
SD_TOTAL = 32
SD_BACKUPS = 2
SD_CAP_BYTES = 17 * 10 ** 9
image_name = G10.image_name


def ref_source_file(patch: str):
    """The only file of the reference patch when there is exactly one and it is a .py file, else None."""
    files = G10.patch_paths(patch)
    return files[0] if len(files) == 1 and files[0].endswith('.py') else None


def issue_names_file(issue: str, path: str) -> str:
    """'path', 'module' or 'basename' when the issue already names the file, else 'none'. The path also counts without
    a leading src/ (tracebacks print installed paths); the module needs at least one dot; __init__.py is never matched
    by its file name."""
    short = path[4:] if path.startswith('src/') else path
    if path in issue or short in issue:
        return 'path'
    module = short[:-3].replace('/', '.')
    if module.endswith('.__init__'):
        module = module[:-len('.__init__')]
    if '.' in module and re.search(r'(?<![\w.])' + re.escape(module) + r'(?!\w)', issue):
        return 'module'
    base = path.rsplit('/', 1)[-1]
    if base != '__init__.py' and re.search(r'(?<![\w./-])' + re.escape(base) + r'\b', issue):
        return 'basename'
    return 'none'


def order_key(instance_id: str) -> str:
    return hashlib.sha256(f'{SD_SEED}:{instance_id}'.encode()).hexdigest()


def proportional_quota(counts: dict, total: int) -> dict:
    """Largest-remainder split of `total` over repositories in proportion to `counts` (ties by repository name)."""
    pool = sum(counts.values())
    exact = {r: total * n / pool for r, n in counts.items()}
    quota = {r: int(x) for r, x in exact.items()}
    for r in sorted(counts, key=lambda r: (-(exact[r] - quota[r]), r))[:total - sum(quota.values())]:
        quota[r] += 1
    return quota


def select(rows, dev_repos, used_ids, total=SD_TOTAL, backups=SD_BACKUPS, cap_bytes=SD_CAP_BYTES,
           manifest_fn=G10.registry_manifest) -> dict:
    exclusions, pools, pool_counts = [], {}, {}
    for repo in sorted(dev_repos):
        unnamed, named = [], 0
        for r in sorted((r for r in rows if r['repo'] == repo), key=lambda r: order_key(r['instance_id'])):
            path = ref_source_file(r['patch'])
            if r['instance_id'] in used_ids:
                reason = 'used in G10'
            elif G10.eligibility(r):
                reason = G10.eligibility(r)
            elif path is None:
                reason = f"reference patch changes {G10.patch_paths(r['patch'])}, not exactly one .py file"
            else:
                level = issue_names_file(r['problem_statement'], path)
                reason = '' if level == 'none' else f'issue already names the file ({level})'
                named += level != 'none'
            if reason:
                exclusions.append({'instance_id': r['instance_id'], 'reason': reason})
            else:
                unnamed.append(r)
        pools[repo] = unnamed
        pool_counts[repo] = {'unnamed': len(unnamed), 'named': named}
    quota = proportional_quota({r: len(p) for r, p in pools.items()}, total)
    candidates = []
    for repo, pool in pools.items():
        taken = 0
        for rank, r in enumerate(pool):
            if taken == quota[repo] + backups:
                break
            image = image_name(r['instance_id'])
            try:
                manifest = manifest_fn(image)
            except (urllib.error.URLError, StopIteration, KeyError) as error:
                exclusions.append({'instance_id': r['instance_id'], 'reason': f'image unavailable: {error!r}'[:200]})
                continue
            candidates.append({
                'instance_id': r['instance_id'], 'repo': repo, 'version': str(r['version']),
                'base_commit': r['base_commit'], 'created_at': str(r['created_at']), 'order_rank': rank,
                'role': 'primary' if taken < quota[repo] else 'backup', 'image': image, **manifest,
                'hint_path': ref_source_file(r['patch']), 'issue_names_file': 'none',
                'problem_statement': r['problem_statement'], 'patch': r['patch'], 'test_patch': r['test_patch'],
                'FAIL_TO_PASS': G10.as_list(r['FAIL_TO_PASS']), 'PASS_TO_PASS': G10.as_list(r['PASS_TO_PASS'])})
            taken += 1

    def layer_bytes(cands):
        return sum(dict((d, s) for c in cands for d, s in c['layers']).values())

    dropped = []
    drop_order = sorted(candidates, key=lambda c: (c['role'] == 'primary', -c['order_rank'], c['instance_id']))
    while candidates and layer_bytes(candidates) > cap_bytes:
        victim = drop_order.pop(0)
        candidates.remove(victim)
        dropped.append(victim['instance_id'])
        exclusions.append({'instance_id': victim['instance_id'], 'reason': 'dropped by the layer size cap'})
    return {'experiment': 'D35', 'dataset': G10.SG_DATASET, 'seed': SD_SEED, 'dev_repos': sorted(dev_repos),
            'quota': quota, 'backups_per_repo': backups, 'pool_counts': pool_counts,
            'size_cap': {'cap_bytes': cap_bytes, 'bytes': layer_bytes(candidates), 'dropped': dropped},
            'exclusions_before_cut': exclusions, 'candidates': candidates}


def main(parquet: str, out: str) -> None:
    import pandas as pd
    digest = hashlib.sha256(Path(parquet).read_bytes()).hexdigest()
    assert digest == G10.SG_DATASET['parquet_sha256'], f'parquet sha256 {digest} differs from the frozen revision'
    g10 = json.loads((HERE.parent / 'configs' / 'g10_tasks.json').read_text(encoding='utf-8'))
    rows = pd.read_parquet(parquet).to_dict('records')
    result = select(rows, g10['dev_repos'], {c['instance_id'] for c in g10['candidates']})
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for c in result['candidates']:
        print(f"{c['role']:7s} {c['instance_id']:34s} {c['hint_path']}")
    print('quota', result['quota'], 'pool', result['pool_counts'], 'size', result['size_cap'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
