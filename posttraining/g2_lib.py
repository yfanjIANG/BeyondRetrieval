"""Data and loss helpers for G2 (A24 LoRA on Gemma 4 E4B). Standard library plus torch; inlined into the G2 notebook
by the G2 notebook builder (not included) and unit-tested in tests/test_g2_lib.py.

A native trajectory from Gluzdov's kit is a list of steps, each with the served prompt token IDs (the whole history up
to an assistant turn) and the target IDs (that turn). When step k+1's prompt starts with step k's prompt + target, the
steps form a prefix chain and the whole trajectory trains as one sequence with one loss span per assistant turn; that
costs the final sequence length instead of the sum of all prompt lengths. Steps that break the chain train alone.
"""
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

OOD45_REPOS = ('apprise', 'cachetools', 'feast', 'filesystem_spec', 'great_tables', 'iceberg-python', 'kedro',
               'kedro-viz', 'nox', 'pdm', 'pint', 'plotnine', 'polars', 'py-shiny', 'pyjanitor', 'tox', 'urllib3')


def _norm(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def ood45_overlap(names: Iterable[str]) -> List[str]:
    """OOD-45 repository slugs that appear as whole tokens in any of the given names (issue id, repo field)."""
    hits = []
    for repo in OOD45_REPOS:
        slug = _norm(repo)
        if any(re.search(rf'(^|-){re.escape(slug)}(-|$)', _norm(n)) for n in names if n):
            hits.append(repo)
    return hits


def read_native(path: Path) -> List[Dict]:
    """Trajectories of lora_native_resolved.jsonl as {id, issue, repo_names, steps: [(prompt_ids, target_ids)]}."""
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            issue = rec.get('issue_id') or rec.get('instance') or rec.get('task_id') or ''
            names = [issue] + [str(rec[k]) for k in ('repo', 'repository', 'repo_name') if rec.get(k)]
            steps = [(list(ex['prompt_token_ids']), list(ex['completion_token_ids']))
                     for ex in rec['sft_examples']
                     if ex.get('prompt_token_ids') is not None and ex.get('completion_token_ids')]
            out.append({'id': rec.get('id'), 'issue': issue, 'repo_names': names, 'steps': steps})
    return out


def pack_trajectory(steps: Sequence[Tuple[List[int], List[int]]], max_len: int) -> List[Dict]:
    """Pack one trajectory into training sequences: {'ids': [...], 'spans': [(start, end), ...]}.

    The longest step that fits in max_len defines the main sequence; every step whose prompt + target is a prefix of
    it contributes its target span. Fitting steps that are not prefixes become their own one-span sequences."""
    fitting = [(p, t) for p, t in steps if len(p) + len(t) <= max_len]
    if not fitting:
        return []
    fitting.sort(key=lambda s: len(s[0]))
    main = fitting[-1][0] + fitting[-1][1]
    sequences: List[Dict] = [{'ids': main, 'spans': []}]
    for prompt, target in fitting:
        full = prompt + target
        if main[:len(full)] == full:
            sequences[0]['spans'].append((len(prompt), len(full)))
        else:
            sequences.append({'ids': full, 'spans': [(len(prompt), len(full))]})
    return sequences


def chain_stats(steps: Sequence[Tuple[List[int], List[int]]]) -> Tuple[int, int]:
    """(consecutive step pairs that form a prefix chain, pairs checked), steps in prompt-length order."""
    ordered = sorted(steps, key=lambda s: len(s[0]))
    good = sum(1 for (p, t), (q, _) in zip(ordered, ordered[1:]) if q[:len(p) + len(t)] == p + t)
    return good, max(0, len(ordered) - 1)


def supervised_positions(spans: Sequence[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    """(logit positions, target positions): the logit at position i predicts the token at i + 1."""
    targets = [i for start, end in spans for i in range(start, end)]
    return [i - 1 for i in targets], targets


def masked_nll(logits, ids, target_positions):
    """Sum of negative log-likelihoods of ids[target_positions] given logits already gathered at target - 1."""
    import torch
    targets = torch.as_tensor([ids[i] for i in target_positions], device=logits.device)
    return torch.nn.functional.cross_entropy(logits.float(), targets, reduction='sum')


def split_heldout(trajectories: List[Dict], n_heldout: int, seed: int = 4243) -> Tuple[List[Dict], List[Dict]]:
    """Hold out whole issues (all attempts of an issue stay on one side)."""
    import random
    issues = sorted({t['issue'] for t in trajectories})
    random.Random(seed).shuffle(issues)
    held = set(issues[:n_heldout])
    return [t for t in trajectories if t['issue'] not in held], [t for t in trajectories if t['issue'] in held]


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warmup to peak, then linear decay to 10% of peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, total - warmup)
    return peak * (1.0 - 0.9 * min(1.0, frac))


def check_adapter_keys(keys: Iterable[str]) -> Optional[str]:
    """None if every key has the layout vLLM loaded in G1, else the first offending key."""
    pattern = re.compile(r'^base_model\.model\.model\.language_model\.layers\.\d+\.(self_attn|mlp)\.'
                         r'(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_[AB]\.weight$')
    return next((k for k in keys if not pattern.match(k)), None)


def even_subsample(items: Sequence, k: int) -> List:
    """Up to k items spread evenly over the sequence, first and last included (all items when len <= k)."""
    n = len(items)
    if n <= k:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    return [items[round(i * (n - 1) / (k - 1))] for i in range(k)]
