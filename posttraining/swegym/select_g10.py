"""Freeze the G10 task candidates (EXPERIMENTS.md, G10): repository split, run-condition filters, seeded order.

The rule is fixed before any model output exists and reads only task metadata:
1. Repository split: the four SWE-Gym repositories with the fewest tasks are development repositories; the other seven
   are the training pool. G10 draws only from development repositories.
2. Run conditions: at least one FAIL_TO_PASS test; a problem statement of at most SG_MAX_ISSUE_CHARS characters; a
   test patch that changes at least one .py file; a reference patch that changes no protected path (tests, test
   configuration, CI), since the grader drops such changes from model patches; an image on the registry.
3. Order: within each repository, sha256(f"{seed}:{instance_id}"); quota per repository by descending repository size.
   The first quota + SG_BACKUPS tasks per repository are fetched; the first `quota` that pass both control runs
   (empty patch fails, reference patch passes) enter the probe. Every exclusion keeps its reason.

Usage: python3 -I posttraining/swegym/select_g10.py data/swegym/swegym_train.parquet posttraining/configs/g10_tasks.json
"""
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SG_SEED = 20261118
SG_DEV_REPO_COUNT = 4
SG_QUOTA_TOTAL = 10
SG_BACKUPS = 2
SG_MAX_ISSUE_CHARS = 8000
SG_DATASET = {'name': 'SWE-Gym/SWE-Gym', 'revision': 'bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb',
              'parquet_commit': '5e9e1897eb5162c8b5622754085807f22af34ba2',
              'parquet_sha256': '60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97'}
SG_NAMESPACE = 'xingyaoww'
SG_MANIFEST_TYPES = ('application/vnd.docker.distribution.manifest.v2+json,'
                     'application/vnd.oci.image.manifest.v1+json,'
                     'application/vnd.docker.distribution.manifest.list.v2+json,'
                     'application/vnd.oci.image.index.v1+json')


exec(compile((Path(__file__).resolve().parent / 'common.py').read_text(encoding='utf-8'), 'common.py', 'exec'))
patch_paths = sg_patch_files  # noqa: F821 (common.py)


def image_name(instance_id: str) -> str:
    return f"{SG_NAMESPACE}/sweb.eval.x86_64.{instance_id.lower().replace('__', '_s_')}"


def registry_manifest(image: str) -> dict:
    """{'manifest_digest', 'config_digest', 'layers': [[digest, size], ...]} for image:latest (linux/amd64)."""
    with urllib.request.urlopen('https://auth.docker.io/token?service=registry.docker.io'
                                f'&scope=repository:{image}:pull', timeout=60) as response:
        token = json.load(response)['token']

    def get(ref):
        request = urllib.request.Request(f'https://registry-1.docker.io/v2/{image}/manifests/{ref}',
                                         headers={'Authorization': f'Bearer {token}', 'Accept': SG_MANIFEST_TYPES})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response), response.headers.get('Docker-Content-Digest')

    manifest, digest = get('latest')
    if 'manifests' in manifest:
        entry = next(m for m in manifest['manifests']
                     if m.get('platform', {}).get('architecture') == 'amd64' and m['platform'].get('os') == 'linux')
        manifest, digest = get(entry['digest'])
    return {'manifest_digest': digest, 'config_digest': manifest['config']['digest'],
            'layers': [[layer['digest'], layer['size']] for layer in manifest['layers']]}


def as_list(value) -> list:
    if isinstance(value, str):
        return json.loads(value)
    return [str(v) for v in value]


def eligibility(row) -> str:
    """'' when the task meets the run conditions, else the first failed condition."""
    if not as_list(row['FAIL_TO_PASS']):
        return 'no FAIL_TO_PASS test'
    if len(row['problem_statement']) > SG_MAX_ISSUE_CHARS:
        return f'problem statement over {SG_MAX_ISSUE_CHARS} characters'
    if not any(p.endswith('.py') for p in patch_paths(row['test_patch'])):
        return 'test patch changes no .py file'
    protected = [p for p in patch_paths(row['patch']) if sg_protected(p)]  # noqa: F821 (common.py)
    if protected:
        return f'reference patch changes protected paths {protected}'
    return ''


def order_key(instance_id: str) -> str:
    return hashlib.sha256(f'{SG_SEED}:{instance_id}'.encode()).hexdigest()


def quotas(dev_counts: dict) -> dict:
    """Split SG_QUOTA_TOTAL over the development repositories, larger repositories first (3, 3, 2, 2 for four)."""
    repos = sorted(dev_counts, key=lambda r: (-dev_counts[r], r))
    base, extra = divmod(SG_QUOTA_TOTAL, len(repos))
    return {repo: base + (1 if i < extra else 0) for i, repo in enumerate(repos)}


def select(df, check_registry: bool = True) -> dict:
    counts = df['repo'].value_counts().to_dict()
    by_size = sorted(counts, key=lambda r: (counts[r], r))
    dev_repos = sorted(by_size[:SG_DEV_REPO_COUNT])
    quota = quotas({r: counts[r] for r in dev_repos})
    candidates, exclusions, eligible_counts = [], [], {}
    for repo in dev_repos:
        rows = df[df['repo'] == repo].to_dict('records')
        rows.sort(key=lambda r: order_key(r['instance_id']))
        eligible = []
        for row in rows:
            reason = eligibility(row)
            if reason:
                exclusions.append({'instance_id': row['instance_id'], 'reason': reason})
            else:
                eligible.append(row)
        eligible_counts[repo] = len(eligible)
        taken = 0
        for rank, row in enumerate(eligible):
            if taken == quota[repo] + SG_BACKUPS:
                break
            image = image_name(row['instance_id'])
            try:
                manifest = registry_manifest(image) if check_registry else {}
            except (urllib.error.URLError, StopIteration, KeyError) as error:
                exclusions.append({'instance_id': row['instance_id'], 'reason': f'image unavailable: {error!r}'[:200]})
                continue
            candidates.append({
                'instance_id': row['instance_id'], 'repo': repo, 'version': str(row['version']),
                'base_commit': row['base_commit'], 'created_at': str(row['created_at']), 'order_rank': rank,
                'role': 'primary' if taken < quota[repo] else 'backup', 'image': image, **manifest,
                'problem_statement': row['problem_statement'], 'patch': row['patch'], 'test_patch': row['test_patch'],
                'FAIL_TO_PASS': as_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': as_list(row['PASS_TO_PASS'])})
            taken += 1
    return {'experiment': 'G10', 'dataset': SG_DATASET, 'seed': SG_SEED, 'dev_repos': dev_repos,
            'train_repos': sorted(by_size[SG_DEV_REPO_COUNT:]), 'repo_task_counts': counts, 'quota': quota,
            'backups_per_repo': SG_BACKUPS, 'max_issue_chars': SG_MAX_ISSUE_CHARS,
            'eligible_counts': eligible_counts, 'exclusions_before_cut': exclusions, 'candidates': candidates}


def main(parquet: str, out: str) -> None:
    import pandas as pd
    digest = hashlib.sha256(Path(parquet).read_bytes()).hexdigest()
    assert digest == SG_DATASET['parquet_sha256'], f'parquet sha256 {digest} differs from the frozen revision'
    result = select(pd.read_parquet(parquet))
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for c in result['candidates']:
        size = sum(s for _, s in c['layers']) / 1e9
        print(f"{c['role']:7s} {c['instance_id']:32s} v{c['version']:6s} layers={len(c['layers'])} {size:.2f} GB")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
