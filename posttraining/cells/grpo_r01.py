# R01 (GRPO line, posttraining/README.md): the RFT baseline. SFT on D27's passing samples of T16 training tasks (at
# most 2 distinct patches per task; held-out tasks never enter, rft_select), trained on the exact tokens vLLM generated
# (thinking and answer) after the exact prompt tokens. G2's recipe: LoRA r 16 / alpha 16 on the text projections,
# AdamW lr 1e-4 with warmup then linear decay to 10%, 2 epochs, 4 sequences per step, loss on response tokens divided
# by the step's response-token count. Saves the adapter in vLLM's layout as r01_out/adapters/r01 for D28. The builder
# puts this after grpo_lib.py and grpo_gpu.py; attach the D27 notebook output (d27_samples/).
import glob as _r01_glob
import random
import zipfile

R01_EPOCHS, R01_LR, R01_ACCUM, R01_SEED = 2, 1e-4, 4, 4243
R01_OUT = WORKING_DIR / f'{RUN_NAME}_out'


def r01_lr(step, total, peak, warmup):
    # Linear warmup to peak, then linear decay to 10% of peak (G2's schedule).
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (1.0 - 0.9 * min(1.0, (step - warmup) / max(1, total - warmup)))


def r01_sequences(samples, prompts):
    # Training sequences {'id', 'ids', 'start'} from rft_select's samples; samples without token ids are skipped.
    out = []
    rows = [dict(s, instance_id=s.get('instance_id', s['id'])) for s in samples]  # D27 rows key tasks by 'id'
    for sample in rft_select(rows, per_task=2):
        if sample.get('token_ids') and prompts.get(sample['id']):
            prompt = list(prompts[sample['id']])
            out.append({'id': sample['id'], 'ids': prompt + list(sample['token_ids']), 'start': len(prompt)})
    return out


def r01_d27_lengths(samples):
    # D27's generated-token counts, over all samples and over R02's pool (T16 training tasks with 0 < p < 1); they
    # size R02's steps.
    def stats(lengths):
        lengths = sorted(lengths)
        if not lengths:
            return None
        return {'n': len(lengths), 'mean': round(sum(lengths) / len(lengths)), 'median': lengths[len(lengths) // 2],
                'p90': lengths[int(0.9 * (len(lengths) - 1))], 'max': lengths[-1]}
    rates = pass_rates(dict(s, instance_id=s['id']) for s in samples)
    pool = {t for t, p in rates.items() if 0 < p < 1 and not is_heldout(t)}
    counts = [(s['id'], len(s['token_ids'])) for s in samples if s.get('token_ids')]
    return {'all': stats([n for _, n in counts]), 'r02_pool': stats([n for t, n in counts if t in pool])}


def r01_run():
    found = sorted(_r01_glob.glob('/kaggle/input/**/d27_samples/samples.jsonl', recursive=True))
    assert found, 'Attach the D27 notebook output that holds d27_samples/samples.jsonl'
    root = Path(found[0]).parent
    samples = [json.loads(line) for line in (root / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    prompts = json.loads((root / 'prompt_token_ids.json').read_text(encoding='utf-8'))
    seqs = [s for s in r01_sequences(samples, prompts) if len(s['ids']) <= RL_MAX_MODEL_LEN]
    record = {'samples_in': len(samples), 'sequences': len(seqs), 'tasks': len({s['id'] for s in seqs}),
              'response_tokens': sum(len(s['ids']) - s['start'] for s in seqs), 'source': str(root),
              'd27_generated_tokens': r01_d27_lengths(samples)}
    print('R01_DATA ' + json.dumps(record), flush=True)
    assert seqs, 'no passing samples with token ids'
    import torch
    model, nll = rl_load_trainer(rl_model_path(MODEL_NAME), {i: '19GiB' for i in range(4)})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=R01_LR, weight_decay=0.0)
    total = R01_EPOCHS * ((len(seqs) + R01_ACCUM - 1) // R01_ACCUM)
    warmup = max(1, total // 20)
    log, step, stop = [], 0, 'completed'
    started = time.monotonic()
    model.train()
    for epoch in range(R01_EPOCHS):
        order = list(range(len(seqs)))
        random.Random(R01_SEED + epoch).shuffle(order)
        for i in range(0, len(order), R01_ACCUM):
            if SESSION_DEADLINE - time.monotonic() < 20 * 60:
                stop = 'session time'
                break
            group = [seqs[j] for j in order[i:i + R01_ACCUM]]
            n_tok = sum(len(s['ids']) - s['start'] for s in group)
            for g in optimizer.param_groups:
                g['lr'] = r01_lr(step, total, R01_LR, warmup)
            step_loss = 0.0
            for seq in group:
                loss = nll(seq['ids'], seq['start'])
                (loss / n_tok).backward()
                step_loss += float(loss)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            entry = {'step': step, 'epoch': epoch, 'loss': step_loss / n_tok, 'grad_norm': grad_norm,
                     'lr': optimizer.param_groups[0]['lr'], 'minutes': round((time.monotonic() - started) / 60, 2)}
            log.append(entry)
            print('R01_STEP ' + json.dumps(entry), flush=True)
            step += 1
            if not (math.isfinite(entry['loss']) and math.isfinite(grad_norm)):
                stop = 'non-finite loss or gradient'
                break
        if stop != 'completed':
            break
    path = rl_save_adapter(model, R01_OUT / 'adapters' / 'r01', MODEL_NAME)
    record.update({'steps': step, 'stop': stop, 'log': log, 'adapter': str(path),
                   'adapter_bytes': (path / 'adapter_model.safetensors').stat().st_size})
    (R01_OUT / 'r01_result.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    bundle = WORKING_DIR / f'{RUN_NAME}_bundle.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(R01_OUT / 'r01_result.json', f'{RUN_NAME}_out/r01_result.json')
    print('R01_RESULT ' + json.dumps({k: v for k, v in record.items() if k != 'log'}), flush=True)
    return record


if RUN_MODE == 'controls':
    R01_RESULT = r01_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: R01 runs only in the run copy (RUN_MODE controls).')
