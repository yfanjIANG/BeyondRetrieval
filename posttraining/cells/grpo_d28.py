# D28 (GRPO line, posttraining/README.md): single-turn evaluation on OOD-45 (16 repositories, never trained on). Arms:
# base, SFT-31B (A24's adapter, G2 Version 33 output), RFT (R01), GRPO (R02 final, step 20 at size A; step 10
# secondary); D28_ONLY (run config) picks the arms a run samples, all in that one session. Each arm samples every
# eligible task D28_SAMPLES times (temperature 1.0, RL_SAMPLING); applied samples are graded on the OOD-45 dev path.
# Pre-registered rule: per-task pass-rate differences, their mean over tasks, a 95% bootstrap interval over tasks
# (10,000 resamples); interval above 0 = improvement, below 0 = regression, otherwise no detectable improvement. A task
# is eligible when its round-trip passes, it needs no new file and its prompt fits 12,288 tokens; the same tasks serve
# every arm, and a task whose requests fail scores 0 on all its samples. An arm whose adapter input is not attached is
# reported missing; an arm that fails is reported and the next one runs.
import collections
import dataclasses
import glob as _d28_glob
import hashlib
import zipfile

D28_SAMPLES = 8
D28_A24_SHA256 = 'f9eb182730cdc91fc6b4a13d52078b2ddd0a649bedd1f25f637fff42c5e297df'  # G2 Version 33 (A24)
D28_ARMS = (('base', None), ('sft31b', D28_A24_SHA256), ('rft', 'r01_out/adapters/r01'),
            ('grpo', 'r02_out/adapters/r02_final'), ('grpo_step10', 'r02_out/adapters/step_10'))
D28_COMPARISONS = (('grpo', 'base'), ('grpo', 'rft'), ('rft', 'base'), ('sft31b', 'base'), ('grpo_step10', 'base'))
D28_ONLY = None  # arm names this run samples (run config); None samples every arm
D28_OUT = WORKING_DIR / f'{RUN_NAME}_eval'


def d28_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def d28_adapter(source, root='/kaggle/input'):
    # The attached adapter directory for an arm's source, or None: a 64-hex SHA256 matches any attached
    # adapter_model.safetensors with that hash (A24 can come from an old notebook output or a dataset); otherwise the
    # directory path must end in `source`.
    found = sorted(Path(p) for p in _d28_glob.glob(f'{root}/**/adapter_model.safetensors', recursive=True))
    if len(source) == 64 and all(c in '0123456789abcdef' for c in source):
        return next((p.parent for p in found if d28_sha256(p) == source), None)
    return next((p.parent for p in found if p.parent.as_posix().endswith('/' + source)), None)


def d28_eligible(tasks, records):
    return [t for t in tasks if records.get(t.instance_id, {}).get('ok')
            and not records[t.instance_id]['needs_new_file']
            and (records[t.instance_id]['prompt_tokens'] or 0) <= ST_PROMPT_TOKEN_LIMIT]


def d28_rates(rows):
    by_task = collections.defaultdict(list)
    for row in rows:
        by_task[row['id']].append(row['reward'])
    return {t: sum(r) / len(r) for t, r in by_task.items()}


def d28_compare(rates):
    out = {}
    for a, b in D28_COMPARISONS:
        if a in rates and b in rates:
            try:
                mean, low, high, n = paired_bootstrap(rates[a], rates[b], n=10000, seed=0)
            except ValueError as error:  # task sets differ: reported, never silently narrowed
                out[f'{a}_vs_{b}'] = {'error': str(error)}
                continue
            out[f'{a}_vs_{b}'] = {'mean_diff': mean, 'ci95': [low, high], 'tasks': n, 'verdict': verdict(low, high)}
    return out


def d28_arm_fits(previous, remaining):
    # True when one more arm fits in `remaining` seconds: 1.25 x the longest earlier arm (50 min before the first),
    # plus 10 min to compare and bundle.
    need = 1.25 * max(previous) if previous else 50 * 60
    return remaining >= need + 10 * 60


def d28_sample(server, contexts, task_ids, model):
    # Rows for D28_SAMPLES samples of every task; a task whose request fails twice gets D28_SAMPLES 'request_error'
    # rows with reward 0, so every arm covers the same tasks. Each sampled row keeps the reply's first 6,000 characters
    # (as D27), so parse and apply failures can be read afterwards.
    def one(task_id):
        for attempt in range(2):
            try:
                return task_id, server.chat_n(contexts[task_id][1], D28_SAMPLES, model=model, token_ids=False)
            except (OSError, ValueError, KeyError) as error:
                print(f'D28_REQUEST_ERROR {task_id} attempt {attempt}: {error!r}'[:300], flush=True)
        return task_id, None

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for task_id, result in pool.map(one, task_ids):
            if result is None:
                rows += [{'id': task_id, 'outcome': 'request_error', 'patch': '', 'reward': 0}] * D28_SAMPLES
                continue
            for sample in result['samples']:
                outcome, patch = rl_classify(sample, contexts[task_id][0])
                rows.append({'id': task_id, 'outcome': outcome, 'patch': patch, 'reward': 0,
                             'finish_reason': sample['finish_reason'], 'content': sample['content'][:6000],
                             'reasoning_chars': sample['reasoning_chars']})
    return rows


def d28_arm(server, arm, model, by_id, contexts, factory):
    rows = d28_sample(server, contexts, sorted(by_id), model)
    applied = [i for i, r in enumerate(rows) if r['outcome'] == 'applied']
    graded = rl_grade([(dataclasses.replace(by_id[rows[i]['id']], patch=rows[i]['patch']), 'reference_patch')
                       for i in applied], 8, D28_OUT / 'grading' / arm, factory)
    for i, g in zip(applied, graded):
        rows[i] = dict(rows[i], reward=int(g['resolved']))
    with open(D28_OUT / f'{arm}_samples.jsonl', 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    return rows


def d28_write(summary, rates):
    summary['pass_rates'] = rates
    summary['comparisons'] = d28_compare(rates)
    (D28_OUT / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


def d28_run():
    D28_OUT.mkdir(parents=True, exist_ok=True)
    tasks = d28_eligible(DEV_TASKS, ST_RECORDS)
    by_id = {t.instance_id: t for t in tasks}
    contexts = {t.instance_id: rl_context(t, OOD45_RUN.snapshots) for t in tasks}
    factory = lambda mode, results_dir: ood45_per_repo(make_control_evaluator(mode, results_dir))  # noqa: E731
    arms = [(arm, source) for arm, source in D28_ARMS if D28_ONLY is None or arm in D28_ONLY]
    summary = {'eligible_tasks': sorted(by_id), 'excluded': sorted(set(ST_RECORDS) - set(by_id)),
               'arms_selected': [arm for arm, _ in arms], 'arms': {}}
    rates, durations = {}, []
    server = RlServer(rl_model_path(MODEL_NAME), memory=0.85).start()
    try:
        for arm, source in arms:
            if not d28_arm_fits(durations, SESSION_DEADLINE - time.monotonic()):
                summary['arms'][arm] = {'status': 'not run: session time'}
                continue
            model, path, loaded, started = None, None, False, time.monotonic()
            try:
                if source:
                    path = d28_adapter(source)
                    if path is None:
                        summary['arms'][arm] = {'status': 'missing adapter input', 'source': source}
                        print(f'D28_ARM {arm} ' + json.dumps(summary['arms'][arm]), flush=True)
                        continue
                    model = f'd28_{arm}'
                    server.load(model, path)
                    loaded = True
                rows = d28_arm(server, arm, model, by_id, contexts, factory)
            except Exception as error:  # one failed arm is a recorded error; the other arms still run
                summary['arms'][arm] = {'status': f'error: {error!r}'[:600], 'adapter': str(path) if path else None}
                print(f'D28_ARM {arm} ' + json.dumps(summary['arms'][arm]), flush=True)
                continue
            finally:
                if loaded:
                    try:
                        server.unload(model)
                    except (OSError, ValueError) as error:
                        print(f'D28_UNLOAD_ERROR {arm}: {error!r}'[:300], flush=True)
            durations.append(time.monotonic() - started)
            rates[arm] = d28_rates(rows)
            summary['arms'][arm] = {'status': 'ok', 'samples': len(rows), 'adapter': str(path) if path else None,
                                    'adapter_sha256': d28_sha256(path / 'adapter_model.safetensors') if path else None,
                                    'mean_reward': sum(r['reward'] for r in rows) / max(1, len(rows)),
                                    'outcomes': dict(collections.Counter(r['outcome'] for r in rows)),
                                    'seconds': round(durations[-1], 1)}
            print(f'D28_ARM {arm} ' + json.dumps(dict(summary['arms'][arm], pass_rates=rates[arm])), flush=True)
            d28_write(summary, rates)
    finally:
        server.stop()
        d28_write(summary, rates)
        bundle = WORKING_DIR / f'{RUN_NAME}_bundle.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(D28_OUT.glob('*.json*')):
                zf.write(path, f'{RUN_NAME}_eval/{path.name}')
        print('D28_SUMMARY ' + json.dumps({'arms': summary['arms'], 'comparisons': summary['comparisons']}),
              flush=True)
    return summary


if RUN_MODE == 'controls':
    D28_SUMMARY = d28_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: D28 runs only in the run copy (RUN_MODE controls).')
