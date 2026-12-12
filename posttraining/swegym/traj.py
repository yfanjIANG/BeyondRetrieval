# Trajectories to training signal (G10, EXPERIMENTS.md "G10–D34 v2 冻结条款" 2-3). Each turn's action is trained with
# teacher forcing on the exact prompt ids vLLM rendered for that turn, and only the ids the model generated in that
# turn carry loss; tool outputs, earlier actions inside a later prompt, and padding never do. When every turn's prompt
# extends the previous prompt plus its action, the whole trajectory is also one sequence with one loss span per
# action, and the two forms must give the same loss and gradient. The multi-turn GRPO variant: reward 0/1, advantage
# = reward - group mean (all-equal groups carry no update), each trajectory's loss is the mean over its action tokens,
# trajectories average within a group, and informative groups average with equal weight; one update per batch.
SG_LOGPROB_OUTLIER = 0.5  # nat; a sampled token whose two-engine log-probability gap exceeds this is an outlier


def sg_turn_examples(traj: dict) -> list:
    """[(prompt_ids, action_ids)] for every turn that generated tokens, in order."""
    out = []
    for turn in traj['turns']:
        prompt, action = list(turn.get('prompt_token_ids') or []), list(turn.get('token_ids') or [])
        if prompt and action:
            out.append((prompt, action))
    return out


def sg_prefix_checks(traj: dict) -> list:
    """For turns 1.., whether the turn's prompt starts with the previous prompt plus the previous action."""
    examples = sg_turn_examples(traj)
    return [cur[0][:len(prev[0]) + len(prev[1])] == prev[0] + prev[1] for prev, cur in zip(examples, examples[1:])]


def sg_merged(traj: dict):
    """(ids, spans) of the whole trajectory as one sequence when every prefix check passes, else None. spans are
    [start, end) ranges of action ids."""
    examples = sg_turn_examples(traj)
    if not examples or not all(sg_prefix_checks(traj)):
        return None
    ids, spans = [], []
    for prompt, action in examples:
        ids += prompt[len(ids):]
        spans.append((len(ids), len(ids) + len(action)))
        ids += action
    return ids, spans


def sg_action_tokens(traj: dict) -> int:
    return sum(len(a) for _, a in sg_turn_examples(traj))


def sg_group_advantages(rewards: list) -> list:
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def sg_informative(rewards: list) -> bool:
    return len(set(rewards)) > 1


def sg_loss_weights(groups: list) -> list:
    """[(group index, trajectory index, weight)] for the multi-turn GRPO variant: a trajectory's summed action NLL is
    multiplied by weight = advantage / (action tokens x group size x informative groups). Zero-advantage trajectories
    and groups whose rewards are all equal are left out."""
    informative = [gi for gi, g in enumerate(groups) if sg_informative([t['reward'] for t in g])]
    out = []
    for gi in informative:
        group = groups[gi]
        for ti, (traj, adv) in enumerate(zip(group, sg_group_advantages([t['reward'] for t in group]))):
            tokens = sg_action_tokens(traj)
            if adv != 0 and tokens:
                out.append((gi, ti, adv / (tokens * len(group) * len(informative))))
    return out


def sg_logprob_gap(trainer: list, engine: list) -> dict:
    """Two engines' log-probabilities of the same sampled tokens: mean and max absolute gap, outlier share."""
    pairs = [(a, b) for a, b in zip(trainer, engine) if a is not None and b is not None]
    if not pairs:
        return {'tokens': 0}
    gaps = [abs(a - b) for a, b in pairs]
    return {'tokens': len(pairs), 'mean_abs': sum(gaps) / len(gaps), 'max_abs': max(gaps),
            'outlier_share': sum(g > SG_LOGPROB_OUTLIER for g in gaps) / len(gaps),
            'mean_signed': sum(a - b for a, b in pairs) / len(pairs)}


def sg_pearson(xs: list, ys: list) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else None


def sg_span_nll_factory(model, softcap, chunk: int = 1024):
    """nll_spans(ids, spans): summed NLL of ids inside spans given everything before them, one forward pass, chunked
    like rl_load_trainer's nll (the same checkpointed chunk loss, final_logit_softcapping included)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    hf = model.base_model.model
    lm_head = hf.get_output_embeddings()
    first_device = next(model.parameters()).device

    def chunk_nll(h, targets):
        logits = lm_head(h)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits.float(), targets, reduction='sum')

    def nll_spans(ids, spans):
        hidden = hf.model(input_ids=torch.tensor([ids], device=first_device), use_cache=False).last_hidden_state[0]
        total = 0.0
        for start, end in spans:
            for i in range(start, end, chunk):
                j = min(i + chunk, end)
                pos = torch.arange(i - 1, j - 1, device=hidden.device)
                tgt = torch.tensor(ids[i:j], device=lm_head.weight.device)
                total = total + checkpoint(chunk_nll, hidden[pos].to(lm_head.weight.device), tgt, use_reentrant=False)
        return total

    return nll_spans


def sg_lora_state(model) -> dict:
    """Detached CPU float copies of every trainable (LoRA) parameter."""
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def sg_state_delta(before: dict, after: dict) -> dict:
    sq = sum(float(((after[n] - before[n]) ** 2).sum()) for n in before)
    changed = sum(int((after[n] != before[n]).any()) for n in before)
    return {'l2': sq ** 0.5, 'tensors_changed': changed, 'tensors': len(before)}


def sg_base_fingerprint(model, names: int = 6) -> dict:
    """Sums of a few frozen base weights, to show an update leaves the base model unchanged."""
    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad and 'lora' not in name and len(out) < names and p.dim() == 2:
            out[name] = float(p.detach().float().sum())
    return out


def sg_flat_grad(params: list):
    import torch
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu()
                      for p in params])
