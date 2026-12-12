"""Helpers for the GRPO line (posttraining/README.md): the T16 split, group advantages and dynamic sampling, the
policy-gradient loss on top of posttraining/g2_lib.py's summed NLL, monitoring estimates, the pre-registered R02 stop rules,
R01 sample selection and the D28 paired bootstrap. Standard library plus torch; inlined into the stage notebooks
before cells/grpo_gpu.py and unit-tested in tests/test_grpo_lib.py.

R02 is on-policy: each batch takes one gradient step, so the importance ratio is 1 (up to numerical differences
between vLLM's w4a16 kernels and the trainer's bf16 weights) and no ratio clipping is applied. The advantage is the
reward minus its group mean without division by the group's standard deviation, and the loss divides by a constant
token count rather than each response's length (Dr. GRPO); groups whose samples all earn the same reward carry no
signal and are dropped (DAPO's dynamic sampling).
"""
import hashlib
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HELDOUT_FRACTION = 0.2  # T16 share held out by sha1(instance_id)


def is_heldout(instance_id: str, fraction: float = HELDOUT_FRACTION) -> bool:
    """Fixed T16 split: a task is held out when the first 8 hex digits of sha1(instance_id) fall below fraction."""
    return int(hashlib.sha1(instance_id.encode()).hexdigest()[:8], 16) / 2 ** 32 < fraction


def group_advantages(rewards: Sequence[float]) -> List[float]:
    """Each sample's reward minus its group's mean (no standard-deviation scaling)."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def is_informative(rewards: Sequence[float]) -> bool:
    """A group trains only when its rewards differ; otherwise every advantage is zero."""
    return len(set(rewards)) > 1


def pick_tasks(pool: Iterable[str], k: int, rng: random.Random, exclude: Iterable[str] = ()) -> List[str]:
    """k distinct tasks for one step from the sorted pool minus exclude (the step's first draw, for a redraw); all
    remaining tasks when k or fewer are left."""
    skip = set(exclude)
    remaining = sorted(t for t in set(pool) if t not in skip)
    return remaining if len(remaining) <= k else rng.sample(remaining, k)


def loss_normalizer(max_tokens: int, n_samples: int) -> int:
    """Constant denominator of a step's loss: max response tokens times samples per step."""
    return max_tokens * n_samples


def pg_loss(nll_sum, advantage: float, normalizer: float):
    """One response's policy-gradient loss, -A * sum(log pi) / normalizer, from the summed NLL of its response tokens.
    Compute nll_sum with the G2 notebook's chunk_nll, which applies final_logit_softcapping; g2_lib.masked_nll on raw
    lm_head logits does not. With A = 1 and normalizer = the batch's response-token count it equals G2's loss."""
    return nll_sum * (advantage / normalizer)


def entropy_estimate(token_logprobs: Iterable[float]) -> float:
    """Mean negative log-probability of sampled tokens: an unbiased estimate of the per-token entropy when the
    tokens were sampled from the policy at temperature 1."""
    values = list(token_logprobs)
    return -sum(values) / len(values) if values else float('nan')


def kl_k3(policy_logprobs: Sequence[float], ref_logprobs: Sequence[float]) -> float:
    """Mean k3 estimate of KL(policy || reference) over tokens freshly sampled from the current policy:
    exp(d) - d - 1 with d = log ref - log policy; never negative."""
    if len(policy_logprobs) != len(ref_logprobs):
        raise ValueError('policy and reference log-probs must cover the same tokens')
    terms = [math.exp(r - p) - (r - p) - 1.0 for p, r in zip(policy_logprobs, ref_logprobs)]
    return sum(terms) / len(terms) if terms else float('nan')


def stop_reason(history: Sequence[Dict]) -> Optional[str]:
    """The pre-registered R02 stop rule (step 0 first; None to continue). Each record holds: loss; format_fail_rate,
    the share of the step's samples that failed to parse or apply; informative_groups, the number of groups the step
    trained on after any redraw; entropy, the mean NLL per token of the responses the step trained on (informative
    groups only; 0 if none); mean_reward, over all samples the step generated (both draws). The entropy rule applies from step 9: entropy below half of step 0's
    while the mean reward of the last 5 steps is no higher than that of steps 0-4. The notebook enforces the session cap
    (R02: 11 h)."""
    if not history:
        return None
    last = history[-1]
    if not math.isfinite(last['loss']):
        return 'non-finite loss'
    if len(history) >= 3 and all(h['format_fail_rate'] > 0.30 for h in history[-3:]):
        return 'format failures above 30% for 3 steps'
    if len(history) >= 5 and all(h['informative_groups'] < 2 for h in history[-5:]):
        return 'fewer than 2 informative groups for 5 steps'
    if len(history) >= 10:
        early = sum(h['mean_reward'] for h in history[:5]) / 5
        recent = sum(h['mean_reward'] for h in history[-5:]) / 5
        if last['entropy'] < 0.5 * history[0]['entropy'] and recent <= early:
            return 'entropy below half of step 0 without a reward gain'
    return None


def rft_select(samples: Iterable[Dict], per_task: int = 2) -> List[Dict]:
    """R01 training samples: passing samples ({'instance_id', 'reward', 'patch', ...}) with distinct patches, at most
    per_task per task, in input order. Held-out T16 tasks (is_heldout) never enter training."""
    kept: Dict[str, List[str]] = {}
    out = []
    for sample in samples:
        if sample['reward'] <= 0 or is_heldout(sample['instance_id']):
            continue
        seen = kept.setdefault(sample['instance_id'], [])
        patch = sample['patch'].strip()
        if patch in seen or len(seen) >= per_task:
            continue
        seen.append(patch)
        out.append(sample)
    return out


def pass_rates(samples: Iterable[Dict]) -> Dict[str, float]:
    """Mean reward per task."""
    totals: Dict[str, List[float]] = {}
    for sample in samples:
        totals.setdefault(sample['instance_id'], []).append(float(sample['reward']))
    return {task: sum(r) / len(r) for task, r in totals.items()}


def paired_bootstrap(rates_a: Dict[str, float], rates_b: Dict[str, float], n: int = 10000,
                     seed: int = 0) -> Tuple[float, float, float, int]:
    """(mean, 2.5th, 97.5th percentile, tasks) of the per-task difference a - b, resampling tasks with replacement
    (the D28 decision statistic). Both arms must cover the same tasks: record a crashed or missing sample as reward 0
    rather than dropping the task."""
    if set(rates_a) != set(rates_b) or not rates_a:
        raise ValueError('both arms must cover the same, non-empty task set')
    tasks = sorted(rates_a)
    diffs = [rates_a[t] - rates_b[t] for t in tasks]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1], len(tasks)


def verdict(low: float, high: float) -> str:
    """D28 rule on the bootstrap interval of a - b."""
    if low > 0:
        return 'improvement'
    if high < 0:
        return 'regression'
    return 'no detectable improvement'
