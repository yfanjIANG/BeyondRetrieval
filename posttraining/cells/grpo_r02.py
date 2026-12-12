# R02 (GRPO line, posttraining/README.md): GRPO on Gemma 4 E4B in the single-turn format, LoRA, strictly on-policy.
# Size A (chosen 11-02, after G7 and D27): R02_STEPS steps of R02_TASKS pool tasks x R02_GROUP samples from the current
# adapter (temperature 1.0, RL_SAMPLING); applied samples graded on the dev path (reward 1 = hidden tests pass,
# everything else 0); advantage = reward - group mean; groups with equal rewards are dropped and, when fewer than
# R02_MIN_INFORMATIVE remain, R02_TASKS other tasks are drawn once more; loss = -sum A * log pi over each response's
# generated tokens / (max_tokens x 64); one AdamW step (lr 2e-5, clip 1.0); the new adapter is saved in vLLM's layout
# and loaded under a new name. vLLM runs in sleep mode (G7) and sleeps whenever the trainer needs the GPUs: the training
# step and the KL probe's forward passes. Every wake is followed by G7's base top-20 check, and the served adapter is
# always one loaded after the latest wake (G7's tested order). KL to the base model on fresh probe responses every 5
# steps; held-out T16 tasks x 4 samples every 10 steps; grpo_lib.stop_reason after every step. Any failure inside a
# step ends the run cleanly (the version must succeed for D28 to attach its output). The pool comes from D27's pass
# rates, which the builder writes into R02_D27_RATES from the run config. The builder puts this after grpo_lib.py and
# grpo_gpu.py.
import collections
import contextlib
import dataclasses
import gc
import math
import random
import zipfile

R02_STEPS, R02_TASKS, R02_GROUP, R02_LR, R02_MAX_TOKENS = 20, 8, 8, 2e-5, RL_SAMPLING['max_tokens']
R02_MIN_INFORMATIVE, R02_SEED, R02_KL_EVERY, R02_EVAL_EVERY = 4, 4243, 5, 10
R02_VLLM_MEMORY = 0.45  # G7: 20,480-token training steps fit while a 0.45 server sleeps
R02_BASE_SHIFT = 0.05  # G7's limit on the base model's first-token top-20 change after a wake (nat)
R02_TRAIN_RESERVE = 10 * 60  # a training step stops (no optimizer step) when less than this is left in the session
R02_D27_RATES = None  # D27's per-task pass rates (Version 43), written by the builder from the run config
R02_OUT = WORKING_DIR / f'{RUN_NAME}_out'


def r02_pool(pass_rates, train_ids):
    # Registered pool: T16 training tasks with 0 < p < 1 in D27 when there are at least 16, else every training task
    # with p > 0 (tasks never solved in D27 would only add groups without signal).
    informative = sorted(t for t in train_ids if 0 < pass_rates.get(t, 0) < 1)
    return informative if len(informative) >= 16 else sorted(t for t in train_ids if pass_rates.get(t, 0) > 0)


@contextlib.contextmanager
def r02_asleep(server, log, base_top20=None):
    # vLLM sleeps while the trainer uses the GPUs; the trainer's cached blocks are freed before the wake (G7's order).
    # log['seconds'] adds up sleep and wake seconds; log keeps the first free GiB per GPU while asleep and the largest
    # base top-20 shift after a wake (when base_top20 is given).
    import torch
    times = log['seconds']
    times['sleep'] = times.get('sleep', 0) + server.sleep()
    log.setdefault('free_gib_asleep', [round(torch.cuda.mem_get_info(i)[0] / 2 ** 30, 2)
                                       for i in range(torch.cuda.device_count())])
    try:
        yield
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        times['wake'] = times.get('wake', 0) + server.wake()
        if base_top20 is not None:
            shift = rl_effect(base_top20, server.top20(server.base_model))
            log['base_top20_shift'] = max(log.get('base_top20_shift', 0.0), shift)


def r02_last(history, key, default):
    # The latest recorded seconds for `key` (a step's 'kl' or 'eval'), else default.
    return next((h['seconds'][key] for h in reversed(history) if key in h['seconds']), default)


def r02_next_step_fits(history, remaining, step):
    # True when step `step` fits in `remaining` seconds: 1.25 x the longest of the last 3 steps without their KL probe
    # and held-out eval (25 min before the first step), plus this step's KL probe and eval when it runs them (last
    # measured, else 10 and 15 min), plus 15 min to save and bundle.
    if history:
        need = 1.25 * max(h['seconds']['total'] - h['seconds'].get('kl', 0) - h['seconds'].get('eval', 0)
                          for h in history[-3:])
    else:
        need = 25 * 60
    if (step + 1) % R02_KL_EVERY == 0:
        need += r02_last(history, 'kl', 10 * 60)
    if (step + 1) % R02_EVAL_EVERY == 0:
        need += r02_last(history, 'eval', 15 * 60)
    return remaining >= need + 15 * 60


def r02_rollouts(server, model, task_ids, contexts, n=R02_GROUP, max_tokens=R02_MAX_TOKENS):
    # [{'id', 'prompt_ids', 'rows'}]: n samples per task from `model`, classified; rewards are filled by r02_grade.
    def one(task_id):
        return task_id, server.chat_n(contexts[task_id][1], n, model=model, max_tokens=max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, task_ids))
    groups = []
    for task_id, result in results:
        rows = []
        for sample in result['samples']:
            outcome, patch = rl_classify(sample, contexts[task_id][0])
            rows.append({'outcome': outcome, 'patch': patch, 'token_ids': sample['token_ids'], 'reward': 0,
                         'finish_reason': sample['finish_reason']})
        groups.append({'id': task_id, 'prompt_ids': result['prompt_token_ids'], 'rows': rows})
    return groups


def r02_grade(groups, by_id, out_dir):
    jobs, where = [], []
    for gi, group in enumerate(groups):
        for si, row in enumerate(group['rows']):
            if row['outcome'] == 'applied':
                jobs.append((dataclasses.replace(by_id[group['id']], patch=row['patch']), 'reference_patch'))
                where.append((gi, si))
    for (gi, si), result in zip(where, rl_grade(jobs, 8, out_dir, timeout=RL_TRAIN_GRADE_TIMEOUT) if jobs else []):
        groups[gi]['rows'][si]['reward'] = int(result['resolved'])
    return groups


def r02_draw(server, model, task_ids, contexts, by_id, out_dir, times):
    # Rollouts plus grading for one draw of tasks; generation and grading seconds add up in times.
    started = time.monotonic()
    groups = r02_rollouts(server, model, task_ids, contexts)
    generated = time.monotonic()
    groups = r02_grade(groups, by_id, out_dir)
    times['generate'] = times.get('generate', 0) + generated - started
    times['grade'] = times.get('grade', 0) + time.monotonic() - generated
    return groups


def r02_train_step(nll, optimizer, params, groups, stop_at=None):
    # One on-policy step on the informative groups: returns (loss, grad_norm, mean NLL per generated token, groups
    # trained). The mean NLL of tokens sampled at temperature 1 estimates the policy's per-token entropy. A non-finite
    # gradient norm skips the optimizer step, so the adapter stays finite. Past stop_at (time.monotonic()) it raises
    # RuntimeError before the next sequence; the caller drops the step's gradients.
    import torch
    normalizer = loss_normalizer(R02_MAX_TOKENS, R02_TASKS * R02_GROUP)
    loss_sum, tokens, nll_sum, trained = 0.0, 0, 0.0, 0
    for group in groups:
        rewards = [row['reward'] for row in group['rows']]
        if not is_informative(rewards):
            continue
        trained += 1
        for row, advantage in zip(group['rows'], group_advantages(rewards)):
            ids = list(group['prompt_ids'] or []) + list(row['token_ids'] or [])
            if advantage == 0 or not row['token_ids'] or len(ids) > RL_MAX_MODEL_LEN:
                continue
            if stop_at is not None and time.monotonic() > stop_at:
                raise RuntimeError('session deadline reached during the training step')
            response_nll = nll(ids, len(group['prompt_ids']))
            loss = pg_loss(response_nll, advantage, normalizer)
            loss.backward()
            loss_sum += float(loss.detach())
            nll_sum += float(response_nll.detach())
            tokens += len(row['token_ids'])
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if trained else 0.0
    if trained and math.isfinite(grad_norm):
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss_sum, grad_norm, nll_sum / max(1, tokens), trained


def r02_step_record(step, groups, trained, loss, grad_norm, entropy):
    rows = [row for group in groups for row in group['rows']]
    outcomes = collections.Counter(row['outcome'] for row in rows)
    lengths = [len(row['token_ids']) for row in rows if row.get('token_ids')]
    return {'step': step, 'tasks': [g['id'] for g in groups], 'samples': len(rows),
            'mean_reward': sum(row['reward'] for row in rows) / max(1, len(rows)),
            'format_fail_rate': (outcomes['parse_fail'] + outcomes['apply_fail']) / max(1, len(rows)),
            'truncated': outcomes['truncated'], 'informative_groups': trained, 'loss': loss, 'grad_norm': grad_norm,
            'entropy': entropy, 'mean_response_tokens': round(sum(lengths) / max(1, len(lengths))),
            'outcomes': dict(outcomes)}


def r02_kl(run, probe_ids, log):
    # Mean k3 KL(policy || base) over fresh responses of the current policy (2 per probe task, 1024 tokens at most);
    # the trainer's forward passes run while vLLM sleeps.
    model, nll = run['model'], run['nll']
    groups = r02_rollouts(run['server'], run['current'], probe_ids, run['contexts'], n=2, max_tokens=1024)
    policy, base = [], []
    with r02_asleep(run['server'], log, run['base_top20']):
        for group in groups:
            for row in group['rows']:
                if not row['token_ids']:
                    continue
                ids, start = list(group['prompt_ids']) + list(row['token_ids']), len(group['prompt_ids'])
                policy += nll.per_token(ids, start)
                with model.disable_adapter():
                    base += nll.per_token(ids, start)
    return kl_k3(policy, base)


def r02_serve(run, name, path):
    # Load the adapter at `path` as `name`, then unload the previous one (at most 2 loaded, max_loras 2); returns
    # seconds. run['adapter'] is the served adapter's directory, which r02_final copies.
    seconds = run['server'].load(name, path)
    if run['current'] != run['server'].base_model:
        run['server'].unload(run['current'])
    run['current'], run['adapter'] = name, path
    return seconds


def r02_step(run, step):
    # One GRPO step: (record, None), or (None, stop reason) when the training step fails.
    import torch
    server, started = run['server'], time.monotonic()
    log = {'seconds': {}, 'base_top20_shift': 0.0}
    times = log['seconds']
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    first = pick_tasks(run['pool'], R02_TASKS, run['rng'])
    groups = r02_draw(server, run['current'], first, run['contexts'], run['by_id'],
                      R02_OUT / 'grading' / f'{step:02d}', times)
    if sum(is_informative([r['reward'] for r in g['rows']]) for g in groups) < R02_MIN_INFORMATIVE:
        extra = pick_tasks(run['pool'], R02_TASKS, run['rng'], exclude=first)
        groups += r02_draw(server, run['current'], extra, run['contexts'], run['by_id'],
                           R02_OUT / 'grading' / f'{step:02d}b', times)
    error = None
    with r02_asleep(server, log, run['base_top20']):
        train_started = time.monotonic()
        try:
            loss, grad_norm, entropy, trained = r02_train_step(run['nll'], run['optimizer'], run['params'], groups,
                                                               stop_at=SESSION_DEADLINE - R02_TRAIN_RESERVE)
        except RuntimeError as caught:  # CUDA OOM (G7 ran one backward pass, not a step) or the session deadline
            run['optimizer'].zero_grad(set_to_none=True)
            error = repr(caught)  # handled here, so its frames are freed before the wake
        times['train'] = time.monotonic() - train_started
    if error:
        return None, f'training error at step {step}: {error}'[:600]
    record = r02_step_record(step, groups, trained, loss, grad_norm, entropy)
    name, path = f'r02_s{step + 1:02d}', rl_save_adapter(run['model'], R02_OUT / 'adapters' / f's{step + 1:02d}',
                                                          MODEL_NAME)
    times['adapter_load'] = r02_serve(run, name, path)
    if (step + 1) % R02_KL_EVERY == 0 and SESSION_DEADLINE - time.monotonic() > 20 * 60:
        kl_started = time.monotonic()
        record['kl'] = r02_kl(run, run['rng'].sample(run['pool'], min(8, len(run['pool']))), log)
        times['adapter_load'] += r02_serve(run, f'{name}k', path)  # served adapters are loaded after the last wake
        times['kl'] = time.monotonic() - kl_started
    if (step + 1) % R02_EVAL_EVERY == 0:
        shutil.copytree(path, R02_OUT / 'adapters' / f'step_{step + 1:02d}', dirs_exist_ok=True)
        if SESSION_DEADLINE - time.monotonic() > 20 * 60:
            eval_started = time.monotonic()
            held = r02_grade(r02_rollouts(server, run['current'], run['heldout'], run['contexts'], n=4), run['by_id'],
                             R02_OUT / 'grading' / f'eval_{step + 1:02d}')
            rewards = [row['reward'] for g in held for row in g['rows']]
            run['evals'].append({'step': step + 1, 'heldout_mean_reward': sum(rewards) / max(1, len(rewards)),
                                 'samples': len(rewards)})
            times['eval'] = time.monotonic() - eval_started
    record.update({'base_top20_shift': log['base_top20_shift'], 'free_gib_asleep': log.get('free_gib_asleep'),
                   'gpu': rl_gpu_memory(),
                   'seconds': dict({k: round(v, 1) for k, v in times.items()},
                                   total=round(time.monotonic() - started, 1))})
    return record, None


def r02_run():
    import torch
    assert R02_D27_RATES, 'R02_D27_RATES is empty: build R02 from posttraining/configs/r02.json'
    by_id = {t.instance_id: t for t in DEV_TASKS}
    train_ids = [t for t in by_id if not is_heldout(t)]
    heldout_ids = sorted(t for t in by_id if is_heldout(t))
    pool = r02_pool(R02_D27_RATES, train_ids)
    assert pool, 'no R02 pool tasks among DEV_TASKS'
    contexts = {t: rl_context(by_id[t], DATA_DIR / 'snapshots') for t in sorted(set(pool) | set(heldout_ids))}
    model_path = rl_model_path(MODEL_NAME)
    server = RlServer(model_path, memory=R02_VLLM_MEMORY, sleep_mode=True).start()
    free = [torch.cuda.mem_get_info(i)[0] / 2 ** 30 for i in range(4)]
    model, nll = rl_load_trainer(model_path, {i: f'{max(1, int(f) - 2)}GiB' for i, f in enumerate(free)})
    params = [p for p in model.parameters() if p.requires_grad]
    R02_OUT.mkdir(parents=True, exist_ok=True)
    result = {'pool': pool, 'pool_size': len(pool), 'heldout': heldout_ids, 'steps_planned': R02_STEPS,
              'free_gib_awake': [round(f, 2) for f in free], 'history': [], 'evals': [], 'stop': None}
    run = {'server': server, 'model': model, 'nll': nll, 'params': params, 'pool': pool, 'heldout': heldout_ids,
           'optimizer': torch.optim.AdamW(params, lr=R02_LR, weight_decay=0.0), 'rng': random.Random(R02_SEED),
           'contexts': contexts, 'by_id': by_id, 'base_top20': server.top20(server.base_model),
           'current': server.base_model, 'adapter': None, 'evals': result['evals']}
    model.train()
    try:
        for step in range(R02_STEPS):
            if not r02_next_step_fits(result['history'], SESSION_DEADLINE - time.monotonic(), step):
                result['stop'] = 'session time'
                break
            try:
                record, reason = r02_step(run, step)
            except Exception as error:  # any failure ends the run here: the version must succeed for D28 to attach it
                result['stop'] = f'error at step {step}: {error!r}'[:600]
                break
            if record is None:
                result['stop'] = reason
                break
            result['history'].append(record)
            print('R02_STEP ' + json.dumps({k: v for k, v in record.items() if k != 'tasks'}), flush=True)
            (R02_OUT / 'r02_result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
            reason = stop_reason(result['history'])
            if not math.isfinite(record['grad_norm']):
                reason = reason or 'non-finite gradient norm'
            if record['base_top20_shift'] > R02_BASE_SHIFT:
                reason = f"base top-20 changed by {record['base_top20_shift']:.3f} nat after a wake"
            if reason:
                result['stop'] = reason
                break
        result['stop'] = result['stop'] or 'completed'
    finally:
        if run['adapter'] is not None:
            shutil.copytree(run['adapter'], R02_OUT / 'adapters' / 'r02_final', dirs_exist_ok=True)
        result['final_adapter'] = str(run['adapter'])
        server.stop()
        (R02_OUT / 'r02_result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
        bundle = WORKING_DIR / f'{RUN_NAME}_bundle.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(R02_OUT / 'r02_result.json', f'{RUN_NAME}_out/r02_result.json')
        print('R02_RESULT ' + json.dumps({'stop': result['stop'], 'steps': len(result['history']),
                                          'final_adapter': result['final_adapter'], 'evals': result['evals']}),
              flush=True)
    return result


if RUN_MODE == 'controls':
    R02_RESULT = r02_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: R02 runs only in the run copy (RUN_MODE controls).')
