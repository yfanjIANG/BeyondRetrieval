"""Unit tests for posttraining/g2_lib.py (G2 data packing, loss alignment, schedule, adapter key layout)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining'))
from g2_lib import (check_adapter_keys, chain_stats, even_subsample, lr_at, masked_nll, ood45_overlap, pack_trajectory,  # noqa: E402
                    read_native, split_heldout, supervised_positions)


def chain(n_steps, prompt0=3, target=2):
    """Steps of a perfect prefix chain: each prompt is the previous prompt + target + 1 observation token."""
    steps, history, tok = [], list(range(100, 100 + prompt0)), 0
    for _ in range(n_steps):
        tgt = [tok + i for i in range(target)]
        tok += target
        steps.append((list(history), tgt))
        history = history + tgt + [900 + tok]
    return steps


def test_perfect_chain_packs_into_one_sequence_with_one_span_per_turn():
    steps = chain(4)
    seqs = pack_trajectory(steps, max_len=100)
    assert len(seqs) == 1
    ids, spans = seqs[0]['ids'], seqs[0]['spans']
    assert len(spans) == 4
    for (prompt, target), (start, end) in zip(steps, spans):
        assert ids[start:end] == target and start == len(prompt)
    assert chain_stats(steps) == (3, 3)


def test_broken_step_trains_alone_and_long_steps_are_dropped():
    steps = chain(3)
    broken = ([7, 7, 7], [8, 8])
    seqs = pack_trajectory(steps + [broken], max_len=100)
    assert len(seqs) == 2 and seqs[1] == {'ids': [7, 7, 7, 8, 8], 'spans': [(3, 5)]}
    assert pack_trajectory(steps, max_len=4) == []  # nothing fits
    short = pack_trajectory(steps, max_len=len(steps[1][0]) + 2)  # only the first two steps fit
    assert len(short) == 1 and len(short[0]['spans']) == 2


def test_supervised_positions_predict_the_next_token_and_nll_matches_manual_value():
    ids = [5, 6, 7, 8, 9]
    logit_pos, target_pos = supervised_positions([(2, 4)])
    assert (logit_pos, target_pos) == ([1, 2], [2, 3])
    torch = pytest.importorskip('torch')
    logits = torch.zeros(len(logit_pos), 10)
    logits[0, 7] = 2.0  # predicts ids[2] = 7
    logits[1, 8] = 2.0  # predicts ids[3] = 8
    expected = -sum(torch.log_softmax(logits[i], 0)[t] for i, t in enumerate([7, 8]))
    assert torch.isclose(masked_nll(logits, ids, target_pos), expected)


def test_ood45_overlap_matches_whole_repository_tokens_only():
    assert ood45_overlap(['tox-dev__tox-3051']) == ['tox']
    assert ood45_overlap(['kedro-org__kedro-viz-2000']) == ['kedro', 'kedro-viz']
    assert ood45_overlap(['fsspec__filesystem_spec-12']) == ['filesystem_spec']
    assert ood45_overlap(['psf__toxic-1', 'someone__pintail-2', 'x__mynox-3']) == []


def test_split_keeps_all_attempts_of_an_issue_together():
    trajs = [{'issue': f'i{i % 5}', 'id': i} for i in range(15)]
    train, held = split_heldout(trajs, n_heldout=2)
    assert len({t['issue'] for t in held}) == 2
    assert not {t['issue'] for t in train} & {t['issue'] for t in held}
    assert len(train) + len(held) == 15


def test_lr_schedule_warms_up_and_decays_to_ten_percent():
    assert lr_at(0, 100, 1e-4, 10) == 1e-5
    assert lr_at(9, 100, 1e-4, 10) == 1e-4
    assert abs(lr_at(100, 100, 1e-4, 10) - 1e-5) < 1e-12


def test_adapter_key_layout_matches_g1():
    good = 'base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight'
    assert check_adapter_keys([good, good.replace('lora_A', 'lora_B')]) is None
    bad = 'base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.default.weight'
    assert check_adapter_keys([good, bad]) == bad


def test_read_native_keeps_steps_with_ids(tmp_path):
    rec = {'id': 't1', 'issue_id': 'org__repo-1', 'sft_examples': [
        {'prompt_token_ids': [1, 2], 'completion_token_ids': [3]},
        {'prompt_token_ids': None, 'completion_token_ids': [4]},
        {'prompt_token_ids': [1, 2, 3, 9], 'completion_token_ids': [5, 6]}]}
    path = tmp_path / 'native.jsonl'
    path.write_text(json.dumps(rec) + '\n')
    (traj,) = read_native(path)
    assert traj['issue'] == 'org__repo-1' and traj['steps'] == [([1, 2], [3]), ([1, 2, 3, 9], [5, 6])]


def test_even_subsample_spreads_over_the_trajectory():
    assert even_subsample(list(range(10)), 5) == [0, 2, 4, 7, 9]
    assert even_subsample([1, 2, 3], 5) == [1, 2, 3]
    assert even_subsample(list(range(9)), 1) == [4]
