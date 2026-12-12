"""Unit tests for posttraining/grpo_lib.py (GRPO line: split, advantages, loss, monitors, stop rule, RFT, bootstrap)."""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining'))
from g2_lib import masked_nll  # noqa: E402  (imports torch only when called)
from grpo_lib import (entropy_estimate, group_advantages, is_heldout, is_informative, kl_k3, loss_normalizer,  # noqa: E402
                      paired_bootstrap, pass_rates, pg_loss, pick_tasks, rft_select, stop_reason, verdict)


def test_heldout_split_is_fixed_and_near_the_fraction():
    ids = [f'fastapi_{i}' for i in range(2000)]
    held = [i for i in ids if is_heldout(i)]
    assert held == [i for i in ids if is_heldout(i)]  # deterministic
    assert 0.17 < len(held) / len(ids) < 0.23
    assert not is_heldout('rich_1', fraction=0.0) and is_heldout('rich_1', fraction=1.0)


def test_advantages_sum_to_zero_and_uniform_groups_carry_no_signal():
    adv = group_advantages([1, 0, 0, 1, 1, 0, 0, 0])
    assert math.isclose(sum(adv), 0.0, abs_tol=1e-12) and adv[0] == 0.625 and adv[1] == -0.375
    assert not is_informative([0] * 8) and not is_informative([1] * 8) and is_informative([0, 1])
    assert group_advantages([1] * 4) == [0.0] * 4


def test_pick_tasks_is_distinct_and_reproducible():
    pool = [f't{i}' for i in range(20)]
    a, b = pick_tasks(pool, 8, random.Random(3)), pick_tasks(pool, 8, random.Random(3))
    assert a == b and len(set(a)) == 8 and set(a) <= set(pool)
    assert pick_tasks(pool[:5], 8, random.Random(0)) == pool[:5]
    assert pick_tasks(list(reversed(pool)), 8, random.Random(3)) == a  # pool order does not matter
    assert not set(pick_tasks(pool, 8, random.Random(4), exclude=a)) & set(a)  # a redraw avoids the first draw


def test_pg_loss_reduces_to_the_sft_loss_and_pushes_the_right_way():
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    ids = [3, 1, 4, 1, 5]
    logits = torch.randn(len(ids), 7, requires_grad=True)
    positions = [1, 2, 3, 4]
    nll = masked_nll(logits[[p - 1 for p in positions]], ids, positions)
    assert torch.equal(pg_loss(nll, 1.0, len(positions)), nll / len(positions))  # G2's per-token SFT loss
    assert loss_normalizer(4096, 64) == 262144
    for advantage, sign in ((0.5, 1), (-0.5, -1)):
        logits.grad = None
        pg_loss(masked_nll(logits[[p - 1 for p in positions]], ids, positions), advantage, 8).backward()
        with torch.no_grad():  # one small step along -grad raises the targets' log-prob iff A > 0
            stepped = logits - 0.1 * logits.grad
            before = -masked_nll(logits[[p - 1 for p in positions]], ids, positions)
            after = -masked_nll(stepped[[p - 1 for p in positions]], ids, positions)
        assert (after - before).item() * sign > 0


def test_monitor_estimates():
    assert math.isclose(entropy_estimate([-0.5, -1.5]), 1.0)
    assert math.isnan(entropy_estimate([]))
    assert kl_k3([-1.0, -2.0], [-1.0, -2.0]) == 0.0
    assert kl_k3([-1.0], [-3.0]) > 0 and kl_k3([-3.0], [-1.0]) > 0
    # Direction: over tokens drawn from the policy p, the k3 mean is KL(p || q), not KL(q || p). Token counts in
    # proportion to p = (0.9, 0.1) make the sample mean equal the expectation exactly; q = (0.5, 0.5).
    p, q = (0.9, 0.1), (0.5, 0.5)
    tokens = [0] * 9 + [1]
    policy, ref = [math.log(p[t]) for t in tokens], [math.log(q[t]) for t in tokens]
    kl_pq = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    kl_qp = sum(qi * math.log(qi / pi) for pi, qi in zip(p, q))
    assert math.isclose(kl_k3(policy, ref), kl_pq, rel_tol=1e-12)
    assert abs(kl_pq - kl_qp) > 0.1 and not math.isclose(kl_k3(ref, policy), kl_pq, rel_tol=1e-3)
    try:
        kl_k3([-1.0, -2.0], [-1.0])
        raise AssertionError('length mismatch accepted')
    except ValueError:
        pass


def step(**overrides):
    record = {'loss': 0.1, 'format_fail_rate': 0.05, 'informative_groups': 6, 'entropy': 1.0, 'mean_reward': 0.3}
    record.update(overrides)
    return record


def test_stop_rules_follow_the_preregistration():
    assert stop_reason([]) is None and stop_reason([step()] * 10) is None
    assert stop_reason([step(), step(loss=float('nan'))]) == 'non-finite loss'
    assert stop_reason([step()] + [step(format_fail_rate=0.31)] * 3).startswith('format failures')
    assert stop_reason([step()] + [step(format_fail_rate=0.31)] * 2) is None
    assert stop_reason([step()] + [step(informative_groups=1)] * 5).startswith('fewer than 2')
    assert stop_reason([step()] + [step(informative_groups=1)] * 4) is None
    assert stop_reason([step()] * 9 + [step(entropy=0.4)]).startswith('entropy')
    assert stop_reason([step()] * 8 + [step(entropy=0.4)]) is None  # the entropy rule starts at step 9
    assert stop_reason([step()] * 5 + [step(entropy=0.4, mean_reward=0.5)] * 5) is None  # collapse with a reward gain


def test_rft_select_keeps_distinct_passing_patches_per_task():
    samples = [{'instance_id': 'a', 'reward': 1, 'patch': 'p1'}, {'instance_id': 'a', 'reward': 1, 'patch': 'p1\n'},
               {'instance_id': 'a', 'reward': 0, 'patch': 'p2'}, {'instance_id': 'a', 'reward': 1, 'patch': 'p3'},
               {'instance_id': 'a', 'reward': 1, 'patch': 'p4'}, {'instance_id': 'b', 'reward': 1, 'patch': 'p1'}]
    assert [(s['instance_id'], s['patch']) for s in rft_select(samples)] == [('a', 'p1'), ('a', 'p3'), ('b', 'p1')]
    held = next(f'h{i}' for i in range(1000) if is_heldout(f'h{i}'))
    assert rft_select([{'instance_id': held, 'reward': 1, 'patch': 'p'}]) == []


def test_paired_bootstrap_and_verdict():
    rates_a = pass_rates([{'instance_id': f't{i}', 'reward': r} for i in range(40) for r in (1, 1, 0, 0)])
    rates_b = pass_rates([{'instance_id': f't{i}', 'reward': r} for i in range(40) for r in (1, 0, 0, 0)])
    assert rates_a['t0'] == 0.5 and rates_b['t0'] == 0.25
    mean, low, high, n = paired_bootstrap(rates_a, rates_b, n=2000)
    assert n == 40 and math.isclose(mean, 0.25) and low <= mean <= high
    assert verdict(low, high) == 'improvement'
    noisy = {f't{i}': (0.5 if i % 2 else 0.0) for i in range(40)}
    flipped = {f't{i}': (0.0 if i % 2 else 0.5) for i in range(40)}
    _, low, high, _ = paired_bootstrap(noisy, flipped, n=2000)
    assert verdict(low, high) == 'no detectable improvement'
    assert verdict(-0.3, -0.1) == 'regression'
    try:
        paired_bootstrap(rates_a, {k: v for k, v in rates_b.items() if k != 't0'})
        raise AssertionError('a missing task was dropped silently')
    except ValueError:
        pass
