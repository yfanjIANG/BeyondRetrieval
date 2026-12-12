# G10 probe (EXPERIMENTS.md, G10): 10 development tasks x 4 base trajectories of the multi-turn agent on Gemma 4 E4B,
# offline, plus the training-path checks. Order: rebuild the task roots from the G10-ENV output while vLLM starts;
# gate on a chroot check and free disk; repeat the empty/reference controls offline; run the 40 trajectories (4 per
# task together, independent seeds, a fresh root each) and grade each final diff in a clean clone; then, with vLLM
# asleep, check one backward pass on the longest turn, merged-sequence vs per-turn gradients, the two engines'
# log-probabilities, one real AdamW update, and the adapter reload in both engines. The update's adapter is a smoke
# artifact and never trains further. g10_result.json is rewritten after every phase, so a watchdog stop keeps what
# finished. Needs the starter's setup cells (controls mode), grpo_gpu.py, the swegym modules and G10_TASKS.
import collections
import concurrent.futures
import gc
import hashlib
import math
import threading
import zipfile

G10P_OUT = WORKING_DIR / 'g10_out'
G10P_SCRATCH = Path('/tmp/g10p')
G10P_SAMPLES, G10P_PARALLEL, G10P_SEED = 4, 8, 101_000
# G10 second probe (EXPERIMENTS.md, G10 results): the design's one budget revision after the truncation check (34/40
# runs hit 8 calls or 4,096 tokens in Version 52). 16 tool calls, 8,192 new tokens, 600 s; temperature 1.0, thinking
# off. The context grows to fit 16 truncated tool outputs (about 38k tokens at most).
G10P_LIMITS = SgLimits(max_tool_calls=16, max_new_tokens=8192, wall_seconds=600.0, max_model_len=49152)
G10P_VLLM_MEMORY = 0.45  # R02 / G7: training steps fit while a 0.45 server sleeps
G10P_LR, G10P_CLIP = 2e-5, 1.0  # R02's AdamW step
G10P_RELOAD_SCALES = (30, 300)  # lora_B multipliers that make the reload comparison measurable
G10P_GRADE_TIMEOUT = 900
G10P_JOB_RESERVE = 30 * 60  # a trajectory starts only with this much session left (one 600 s job + train checks)
G10P_TRAIN_MIN = 15 * 60  # train checks start only with this much session left (about 5 minutes in Version 52)
G10P_MIN_FREE_GIB = 40
G10P_ROOT_WORKERS = 8  # task roots built in parallel (D35 raises it for 30 roots)
G10P_BASE_TOP20 = None  # vLLM's base first-token top-20 before any sleep, set in g10p_run


def g10p_log(tag, payload):
    print(f'{tag} ' + json.dumps(payload, default=str), flush=True)


def g10p_save(result):
    G10P_OUT.mkdir(parents=True, exist_ok=True)
    (G10P_OUT / 'g10_result.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')


def g10p_inputs():
    """(layer dir, G10-ENV result) from the attached G10-ENV version output."""
    layers = sorted(p for p in Path('/kaggle/input').glob('**/g10_layers') if p.is_dir())
    results = sorted(Path('/kaggle/input').glob('**/g10_env/g10_env_result.json'))
    assert layers and results, 'attach the G10-ENV version output (g10_layers/ and g10_env/)'
    return layers[0], json.loads(results[0].read_text(encoding='utf-8'))


def g10p_build_roots(tasks, layers_dir, env_result, out):
    """Task roots rebuilt exactly as G10-ENV did; each /testbed tree must match the G10-ENV tree hash. A task whose
    root fails is recorded in out['_errors'] and left out."""
    started = time.monotonic()
    out['_errors'] = {}
    try:
        prefix = sg_common_prefix(G10_TASKS['candidates'])
        base = G10P_SCRATCH / 'base_root'
        base.mkdir(parents=True, exist_ok=True)
        for d in prefix:
            sg_unpack_layer(layers_dir / d.replace(':', '_'), base)
        sg_prepare_root(base)
    except Exception as error:  # nothing can run without the base
        out['_errors']['base'] = repr(error)[:500]
        out['_seconds'] = round(time.monotonic() - started, 1)
        return
    env_tree = {r['instance_id']: r.get('git', {}).get('tree') for r in env_result['tasks']}

    def one(task):
        try:
            root = G10P_SCRATCH / 'tasks' / task['instance_id']
            root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['cp', '-al', str(base), str(root)], check=True)
            for d, _ in task['layers'][len(prefix):]:
                sg_unpack_layer(layers_dir / d.replace(':', '_'), root)
            git = sg_sanitize_testbed(root, task['base_commit'])
            prepared = sg_prepare_root(root, task['repo'])
            if git['tree'] != env_tree.get(task['instance_id']):
                raise RuntimeError(f"tree {git['tree']} differs from G10-ENV {env_tree.get(task['instance_id'])}")
            return task['instance_id'], {'root': root, 'git': git, 'user': prepared['user']}
        except Exception as error:
            out['_errors'][task['instance_id']] = repr(error)[:500]
            return task['instance_id'], None

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(G10P_ROOT_WORKERS, len(tasks))) as pool:
        out.update({k: v for k, v in pool.map(one, tasks) if v is not None})
    out['_seconds'] = round(time.monotonic() - started, 1)


def g10p_controls(tasks, roots):
    def one(task):
        try:
            work = G10P_SCRATCH / 'grading' / task['instance_id']
            work.mkdir(parents=True, exist_ok=True)
            root = roots[task['instance_id']]['root']
            empty = sg_grade(task, '', root, work, timeout=G10P_GRADE_TIMEOUT, label='empty')
            gold = sg_grade(task, task['patch'], root, work, timeout=G10P_GRADE_TIMEOUT, label='gold')
            for row in (empty, gold):
                sg_save_log(row, G10P_OUT / 'controls' / task['instance_id'] / f"{row['mode']}.log")
            return task['instance_id'], {'verdict': sg_control_verdict(empty, gold), 'empty_s': empty['seconds'],
                                         'gold_s': gold['seconds']}
        except Exception as error:
            return task['instance_id'], {'verdict': f'infra: {error!r}'[:300]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(one, tasks))


def g10p_gate(root_info):
    """The chroot checks run the way rollouts run: as the unprivileged user in a per-run clone whose /testbed it
    owns. (On the task root itself /testbed belongs to root, and git refuses it as 'dubious ownership'; Version 50.)"""
    gate = G10P_SCRATCH / 'runs' / 'gate'
    sg_clone_root(root_info['root'], gate, owner=root_info['user'])
    try:
        return sg_chroot_check(gate, root_info['user'])
    finally:
        sg_kill_root(gate)
        subprocess.run(['rm', '-rf', str(gate)], capture_output=True)


def g10p_patch_key(diff):
    lines = [l.rstrip() for l in (diff or '').splitlines() if not l.startswith('index ')]
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:16] if lines else ''


def g10p_trajectory(task, k, root_info, client, truncate):
    run_id = f"{task['instance_id']}#{k}"
    run_root = G10P_SCRATCH / 'runs' / f"{task['instance_id']}_{k}"
    started = time.monotonic()
    traj = {'stop': 'infra_error', 'infra_error': '', 'turns': [], 'diff': '', 'diff_full': '', 'tool_calls': 0,
            'new_tokens': 0, 'wall_seconds': 0.0, 'max_turn_tokens': 0}
    if SESSION_DEADLINE - time.monotonic() < G10P_JOB_RESERVE:
        traj.update({'stop': 'deadline_skip', 'infra_error': 'not started: session reserve reached'})
    else:
        try:
            sg_clone_root(root_info['root'], run_root, owner=root_info['user'])
            box = SgSandbox(run_root, mode='chroot', user=root_info['user'])
            seed = G10P_SEED + G10_TASK_INDEX[task['instance_id']] * 10 + k
            traj = sg_rollout(task['problem_statement'], box, client, G10P_LIMITS, seed,
                              {'name': 'base', 'adapter': None}, truncate)
        except Exception as error:  # an environment failure around the rollout: recorded, never a reward
            traj['infra_error'] = repr(error)[:500]
        finally:
            sg_kill_root(run_root)
            subprocess.run(['rm', '-rf', str(run_root)], capture_output=True)
            traj['wall_seconds'] = traj.get('wall_seconds') or round(time.monotonic() - started, 1)
    graded = {'resolved': False, 'infra_error': 'not graded'}
    if traj['stop'] not in ('infra_error', 'deadline_skip'):
        work = G10P_SCRATCH / 'grading' / f"{task['instance_id']}_{k}"
        try:
            work.mkdir(parents=True, exist_ok=True)
            graded = sg_grade(task, traj['diff'], root_info['root'], work, timeout=G10P_GRADE_TIMEOUT, label='model')
            sg_save_log(graded, G10P_OUT / 'grading' / task['instance_id'] / f'{k}.log')
        except Exception as error:
            graded = {'resolved': False, 'infra_error': f'grader: {error!r}'[:500]}
    verified = (traj['stop'] not in ('infra_error', 'deadline_skip') and not graded.get('infra_error')
                and not graded.get('timed_out'))
    reward = int(bool(graded.get('resolved')) and verified)
    traj.update({'run_id': run_id, 'instance_id': task['instance_id'], 'sample': k, 'reward': reward,
                 'verified': verified, 'grade': sg_row_summary(graded), 'patch_key': g10p_patch_key(traj['diff'])})
    path = G10P_OUT / 'trajectories' / task['instance_id'] / f'{k}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(traj), encoding='utf-8')
    g10p_log('G10_TRAJ', {'id': run_id, 'reward': reward, 'verified': verified, 'stop': traj['stop'],
                          'calls': traj['tool_calls'], 'new_tokens': traj['new_tokens'], 'wall': traj['wall_seconds'],
                          'grade_s': graded.get('seconds'), 'applied': graded.get('applied'),
                          'grade_timeout': graded.get('timed_out'),
                          'infra': (traj.get('infra_error') or graded.get('infra_error') or '')[:120]})
    return traj


def g10p_row(task, trajs, control):
    rewards = [t['reward'] for t in trajs]
    ok = [t for t in trajs if t['reward']]
    verified = [t for t in trajs if t.get('verified')]
    return {'instance_id': task['instance_id'], 'repo': task['repo'], 'rewards': rewards, 'successes': len(ok),
            'distinct_success_patches': len({t['patch_key'] for t in ok}),
            'distinct_patches': len({t['patch_key'] for t in trajs}), 'empty_patches': sum(not t['diff'] for t in trajs),
            'mixed': len(verified) == len(trajs) and sg_informative(rewards),
            'max_prompt_tokens': max((len(u['prompt_token_ids'] or []) for t in trajs for u in t['turns']), default=0),
            'max_turn_output': max((len(u['token_ids'] or []) for t in trajs for u in t['turns']), default=0),
            'max_traj_new_tokens': max(t['new_tokens'] for t in trajs),
            'wall_mean': round(sum(t['wall_seconds'] for t in trajs) / len(trajs), 1),
            'wall_max': max(t['wall_seconds'] for t in trajs),
            'grade_max': max((t['grade'].get('seconds') or 0) for t in trajs),
            'grade_timeouts': sum(bool(t['grade'].get('timed_out')) for t in trajs),
            'stops': dict(collections.Counter(t['stop'] for t in trajs)),
            'verified': len(verified), 'control_offline': control.get('verdict')}


def g10p_greedy(server, model, ids, n=48):
    """(token ids, log-probabilities) of a greedy continuation of `ids` from vLLM's completions endpoint."""
    body = server.post('/completions', {'model': model, 'prompt': ids, 'max_tokens': n, 'temperature': 0,
                                        'logprobs': 1, 'return_token_ids': True})
    choice = body['choices'][0]
    return list(choice.get('token_ids') or []), list((choice.get('logprobs') or {}).get('token_logprobs') or [])


def g10p_load_into_trainer(model, path):
    """Copy an adapter saved in vLLM's layout back into the trainer's LoRA parameters; returns tensors copied."""
    from safetensors.torch import load_file
    saved = load_file(str(Path(path) / 'adapter_model.safetensors'))
    copied = 0
    for name, p in model.named_parameters():
        m = RL_ADAPTER_KEY.search(name.replace('.default.', '.'))  # PEFT names carry the adapter name
        if not m:
            continue
        key = f'base_model.model.model.language_model.layers.{m[1]}.{m[2]}.{m[3]}.lora_{m[4]}.weight'
        p.data.copy_(saved[key].to(p.device, p.dtype))
        copied += 1
    assert copied == len(saved), f'copied {copied} of {len(saved)} adapter tensors'
    return copied


def g10p_check(out, name, fn, state=None):
    """Run one check; an error (CUDA OOM included) is recorded under `name` and the next check still runs. Gradients
    are cleared before and after, so a failed backward pass cannot leak into the next check."""
    import torch
    t0 = time.monotonic()
    model = (state or {}).get('model')
    if model is not None:
        model.zero_grad(set_to_none=True)
    try:
        out[name] = fn()
    except Exception as error:
        out[name] = {'error': repr(error)[:600]}
    finally:
        if model is not None:
            model.zero_grad(set_to_none=True)
        model = None
        gc.collect()
        torch.cuda.empty_cache()
    if isinstance(out[name], dict):
        out[name].setdefault('seconds', round(time.monotonic() - t0, 1))
    g10p_log('G10_CHECK', {name: out[name]})
    return 'error' not in out[name] if isinstance(out[name], dict) else True


def g10p_nll_traj(nll, nll_spans, traj):
    """Summed action NLL of one trajectory: one merged pass when its prompts are prefix-consistent, else per turn."""
    merged = sg_merged(traj)
    if merged is not None:
        return [nll_spans(*merged)]
    return [nll(p + a, len(p)) for p, a in sg_turn_examples(traj)]


def g10p_train_checks(server, trajs, groups, out):
    """Fills `out` in place. vLLM sleeps; the trainer loads within the memory vLLM leaves; the checks run; the smoke
    adapter and two scaled copies are saved; vLLM wakes and decodes greedily with each; vLLM sleeps again so the
    trainer scores the same tokens; the trainer is released."""
    import torch
    usable = [t for t in trajs if sg_turn_examples(t)]
    if not usable:
        out['skipped'] = 'no trajectory with generated tokens'
        return
    state = {}
    free = [torch.cuda.mem_get_info(i)[0] / 2 ** 30 for i in range(torch.cuda.device_count())]
    if not g10p_check(out, 'sleep', lambda: {'sleep_s': server.sleep()}):
        return

    def load():
        t0 = time.monotonic()
        model, nll = rl_load_trainer(rl_model_path(MODEL_NAME), {i: f'{max(1, int(f) - 2)}GiB'
                                                                 for i, f in enumerate(free)})
        hf = model.base_model.model
        softcap = getattr(getattr(hf.config, 'text_config', hf.config), 'final_logit_softcapping', None)
        state.update(model=model, nll=nll, nll_spans=sg_span_nll_factory(model, softcap),
                     params=[p for p in model.parameters() if p.requires_grad])
        return {'load_s': round(time.monotonic() - t0, 1), 'free_gib_awake': [round(f, 1) for f in free],
                'trainable': sum(p.numel() for p in state['params'])}

    loaded = g10p_check(out, 'trainer_load', load)
    probe = usable[0]['turns'][0]['prompt_token_ids'][:1024]
    reload_paths = {}

    def longest_turn():  # 1. one backward pass on the longest single turn
        prompt, action = max(((p, a) for t in usable for p, a in sg_turn_examples(t)),
                             key=lambda x: len(x[0]) + len(x[1]))
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        loss = state['nll'](prompt + action, len(prompt))
        loss.backward()
        grad = sg_flat_grad(state['params'])
        return {'tokens': len(prompt) + len(action), 'action_tokens': len(action),
                'nll_per_token': float(loss.detach()) / len(action), 'grad_norm': float(grad.norm()),
                'finite': bool(torch.isfinite(grad).all()), 'gpu': rl_gpu_memory()}

    def merged_vs_turns():  # 2. one merged sequence vs per-turn accumulation, same trajectory
        merged = [(t, m) for t, m in ((t, sg_merged(t)) for t in usable) if m is not None]
        result = {'prefix_consistent_trajectories': f'{len(merged)}/{len(usable)}'}
        if not merged:
            return dict(result, skipped='no prefix-consistent trajectory')
        traj, (ids, spans) = max(merged, key=lambda x: len(x[1][0]))
        a = state['nll_spans'](ids, spans)
        a.backward()
        g_merged = sg_flat_grad(state['params'])
        state['model'].zero_grad(set_to_none=True)
        b = 0.0
        for prompt, action in sg_turn_examples(traj):
            part = state['nll'](prompt + action, len(prompt))
            part.backward()
            b += float(part.detach())
        g_turns = sg_flat_grad(state['params'])
        return dict(result, tokens=len(ids), turns=len(spans), loss_merged=float(a.detach()), loss_turns=b,
                    grad_cosine=float(torch.nn.functional.cosine_similarity(g_merged, g_turns, dim=0)),
                    grad_rel_diff=float((g_merged - g_turns).norm() / g_turns.norm().clamp_min(1e-12)))

    def engine_gap():  # 3. trainer vs vLLM log-probabilities of sampled action tokens, at most 12 turns
        trainer_lp, engine_lp, turns = [], [], 0
        for t in usable:
            for u in t['turns']:
                if turns < 12 and u.get('token_ids') and len(u.get('logprobs') or []) == len(u['token_ids']):
                    trainer_lp += state['nll'].per_token(u['prompt_token_ids'] + u['token_ids'],
                                                         len(u['prompt_token_ids']))
                    engine_lp += u['logprobs']
                    turns += 1
        return dict(sg_logprob_gap(trainer_lp, engine_lp), turns=turns)

    def update():  # 4. one AdamW step with the frozen rule on the first mixed group (smoke), else a mechanics step
        model, nll, params = state['model'], state['nll'], state['params']
        mixed = [g for g in groups if sg_informative([t['reward'] for t in g])][:1]
        batch = mixed or [[max(usable, key=sg_action_tokens)]]
        weights = sg_loss_weights(batch) if mixed else [(0, 0, 1.0 / sg_action_tokens(batch[0][0]))]
        before, fingerprint = sg_lora_state(model), sg_base_fingerprint(model)
        with model.disable_adapter():
            base_before = nll.per_token(probe, len(probe) // 2)
        optimizer = torch.optim.AdamW(params, lr=G10P_LR, weight_decay=0.0)
        for gi, ti, w in weights:
            for part in g10p_nll_traj(nll, state['nll_spans'], batch[gi][ti]):
                (part * w).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, G10P_CLIP))
        if math.isfinite(grad_norm):
            optimizer.step()
        with model.disable_adapter():
            base_after = nll.per_token(probe, len(probe) // 2)
        return {'kind': 'grpo_first_mixed_group' if mixed else 'mechanics_only_positive_longest',
                'group': batch[0][0]['instance_id'], 'trajectories': len(weights), 'grad_norm': grad_norm,
                'finite': math.isfinite(grad_norm), 'delta': sg_state_delta(before, sg_lora_state(model)),
                'base_fingerprint_same': fingerprint == sg_base_fingerprint(model),
                'base_logprob_max_change': max(abs(x - y) for x, y in zip(base_before, base_after))}

    def save_adapters():  # 5a. save the smoke adapter, round trip it through the trainer, write scaled copies
        model, nll = state['model'], state['nll']
        half = len(probe) // 2
        smoke = rl_save_adapter(model, G10P_OUT / 'smoke_adapter_DO_NOT_TRAIN', MODEL_NAME)
        trained = nll.per_token(probe, half)
        repeat = nll.per_token(probe, half)  # same weights twice: scoring noise with the adapter on (Version 52: 1.29)
        with model.disable_adapter():
            base = nll.per_token(probe, half)
        in_memory = sg_lora_state(model)
        copied = g10p_load_into_trainer(model, smoke)
        reloaded = sg_lora_state(model)
        diff = lambda a, b: max(abs(x - y) for x, y in zip(a, b))  # noqa: E731
        weights = {'weight_max_abs_change': max(float((reloaded[n] - in_memory[n]).abs().max()) for n in in_memory),
                   'lora_b_max_abs': max(float(v.abs().max()) for n, v in in_memory.items() if 'lora_B' in n),
                   'repeat_max_change': diff(trained, repeat), 'adapter_vs_base_max': diff(trained, base)}
        from safetensors.torch import load_file
        saved = load_file(str(smoke / 'adapter_model.safetensors'))
        reload_paths['smoke'] = smoke
        for k in G10P_RELOAD_SCALES:
            tensors = {n: (v * k if '.lora_B.' in n else v) for n, v in saved.items()}
            reload_paths[f'x{k}'] = rl_write_adapter(tensors, {n.split('.')[-3] for n in tensors},
                                                     G10P_SCRATCH / f'scaled_{k}', MODEL_NAME)
        after = nll.per_token(probe, half)
        return dict(weights, tensors=copied, max_logprob_change_after_roundtrip=diff(trained, after),
                    reloaded_repeat_max_change=diff(after, nll.per_token(probe, half)))

    if loaded:
        for name, fn in (('longest_turn', longest_turn), ('merged_vs_turns', merged_vs_turns),
                         ('engine_gap', engine_gap), ('update', update), ('save_adapters', save_adapters)):
            g10p_check(out, name, fn, state)
    gc.collect()
    torch.cuda.empty_cache()
    greedy = {}

    def wake_and_decode():  # 5b. vLLM decodes greedily from the probe with the base model and each adapter
        result = {'wake_s': server.wake(), 'base_top20_shift': rl_effect(G10P_BASE_TOP20,
                                                                         server.top20(server.base_model))}
        greedy['base'] = g10p_greedy(server, server.base_model, probe)
        for name, path in reload_paths.items():
            server.load(f'g10_{name}', path)
            greedy[name] = g10p_greedy(server, f'g10_{name}', probe)
            server.unload(f'g10_{name}')
        result['tokens'] = {k: len(v[0]) for k, v in greedy.items()}
        return result

    if not g10p_check(out, 'wake_and_decode', wake_and_decode) or 'model' not in state or not reload_paths:
        state.clear()
        return

    def trainer_scores():  # 5c. vLLM asleep again: the trainer scores the same tokens with the same adapter
        server.sleep()
        model, nll = state['model'], state['nll']
        result = {}
        for name, (tokens, engine_lp) in greedy.items():
            if not tokens or len(engine_lp) != len(tokens):
                result[name] = {'skipped': 'no token ids or log-probabilities from vLLM'}
                continue
            if name == 'base':
                with model.disable_adapter():
                    trainer_lp = nll.per_token(probe + tokens, len(probe))
            else:
                g10p_load_into_trainer(model, reload_paths[name])
                trainer_lp = nll.per_token(probe + tokens, len(probe))
            result[name] = dict(sg_logprob_gap(trainer_lp, engine_lp), same_tokens_as_base=sum(
                a == b for a, b in zip(tokens, greedy['base'][0])) / max(1, len(tokens)))
        return result

    g10p_check(out, 'reload_scores', trainer_scores, state)
    state.clear()  # releases the trainer; the server is stopped by the caller


def g10p_run():
    started = time.monotonic()
    G10P_OUT.mkdir(parents=True, exist_ok=True)
    layers_dir, env_result = g10p_inputs()
    selected = env_result['selected']
    tasks = [t for t in G10_TASKS['candidates'] if t['instance_id'] in selected]
    result = {'selected': selected, 'limits': dataclasses.asdict(G10P_LIMITS), 'host': sg_probe_host(G10P_SCRATCH)}
    g10p_log('G10_START', {'tasks': selected, 'host': result['host']})
    roots = {}
    builder = threading.Thread(target=g10p_build_roots, args=(tasks, layers_dir, env_result, roots), daemon=True)
    builder.start()
    server = None
    global G10P_BASE_TOP20
    try:
        server = RlServer(rl_model_path(MODEL_NAME), memory=G10P_VLLM_MEMORY, max_loras=2,
                          max_model_len=G10P_LIMITS.max_model_len, sleep_mode=True).start()
        globals()['server_instance'] = server.server
        result['vllm_ready_s'] = round(time.monotonic() - started, 1)
        G10P_BASE_TOP20 = server.top20(server.base_model)
        try:
            tokens, lps = g10p_greedy(server, server.base_model, [2] + [818] * 15, n=8)
            result['completions_probe'] = {'tokens': len(tokens), 'logprobs': len(lps)}
        except Exception as error:  # recorded; only the reload comparison depends on it
            result['completions_probe'] = {'error': repr(error)[:300]}
        builder.join()
        result['roots_s'] = roots.pop('_seconds', None)
        result['root_errors'] = roots.pop('_errors', {})
        tasks = [t for t in tasks if t['instance_id'] in roots]
        result['roots'] = {k: {'git': v['git'], 'user': v['user']} for k, v in roots.items()}
        if tasks:
            first = roots[tasks[0]['instance_id']]
            result['chroot_gate'] = g10p_gate(first)
        result['free_gib_tmp'] = round(shutil.disk_usage('/tmp').free / 2 ** 30, 1)
        g10p_save(result)
        if not tasks or not result['chroot_gate']['ok'] or result['free_gib_tmp'] < G10P_MIN_FREE_GIB:
            result['stop'] = 'gate failed: task roots, chroot or free disk'
            return result
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(rl_model_path(MODEL_NAME)))
        truncate = SgTruncator(tokenizer, G10P_LIMITS.observation_tokens)
        client = SgVllmClient(server, server.base_model, G10P_LIMITS)
        controls_box = {}
        controls = threading.Thread(target=lambda: controls_box.update(g10p_controls(tasks, roots)), daemon=True)
        controls.start()
        t0 = time.monotonic()
        jobs = [(t, k) for t in tasks for k in range(G10P_SAMPLES)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=G10P_PARALLEL) as pool:
            trajs = list(pool.map(lambda job: g10p_trajectory(job[0], job[1], roots[job[0]['instance_id']], client,
                                                              truncate), jobs))
        result['rollout_s'] = round(time.monotonic() - t0, 1)
        controls.join(timeout=max(60, SESSION_DEADLINE - time.monotonic() - G10P_TRAIN_MIN))
        result['controls_offline'] = dict(controls_box)
        by_task = collections.defaultdict(list)
        for t in trajs:
            by_task[t['instance_id']].append(t)
        result['rows'] = [g10p_row(t, by_task[t['instance_id']], controls_box.get(t['instance_id'], {}))
                          for t in tasks]
        for row in result['rows']:
            g10p_log('G10_ROW', row)
        result['sampling_node_hours'] = round((time.monotonic() - started) / 3600, 3)
        g10p_save(result)
        groups = [by_task[t['instance_id']] for t in tasks
                  if all(x.get('verified') for x in by_task[t['instance_id']])
                  and controls_box.get(t['instance_id'], {}).get('verdict') == 'valid']
        result['train_checks'] = {}
        remaining = SESSION_DEADLINE - time.monotonic()
        if remaining > G10P_TRAIN_MIN:
            try:
                g10p_train_checks(server, trajs, groups, result['train_checks'])
            except Exception as error:  # the checks that finished stay in result['train_checks']
                result['train_checks']['error'] = repr(error)[:800]
        else:
            result['train_checks']['skipped'] = f'{remaining / 60:.0f} minutes left'
        return result
    finally:
        if server is not None:
            server.stop()
        result['session_node_hours'] = round((time.monotonic() - started) / 3600, 3)
        g10p_save(result)
        with zipfile.ZipFile(WORKING_DIR / 'g10_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in G10P_OUT.rglob('*'):
                if path.is_file() and 'smoke_adapter' not in str(path):
                    zf.write(path, path.relative_to(G10P_OUT.parent))
        g10p_log('G10_RESULT', {k: result.get(k) for k in ('selected', 'vllm_ready_s', 'roots_s', 'rollout_s', 'stop',
                                                          'sampling_node_hours', 'session_node_hours')})


G10_TASK_INDEX = {t['instance_id']: i for i, t in enumerate(G10_TASKS['candidates'])}
# PROBE_STAGE: a later stage (D35) reuses these functions and sets it before this cell, so G10 itself does not run.
if RUN_MODE == 'controls' and globals().get('PROBE_STAGE', 'G10') == 'G10':
    G10_RESULT = g10p_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: the G10 probe runs only in the G10 run copy (RUN_MODE controls, PROBE_STAGE G10).')
