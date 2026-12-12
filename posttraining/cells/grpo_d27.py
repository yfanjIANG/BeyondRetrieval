# D27 (GRPO line, posttraining/README.md): base E4B samples every T16 task D27_SAMPLES times in the single-turn format
# (temperature 1.0, RL_SAMPLING: the mode G6 chose); applied samples are graded on the dev evaluation path. Writes per-task pass rates,
# the registered signal check (stop when fewer than 10 T16 training tasks have 0 < p < 1), every sample with its token
# ids (R01's training data), and an MDE proxy for D28. The builder puts this after grpo_lib.py and grpo_gpu.py.
import collections
import dataclasses
import math
import zipfile

D27_SAMPLES = 8
D27_PARALLEL_GRADING = 8
D27_REQUESTS = 8  # concurrent requests to vLLM, each asking for D27_SAMPLES samples of one prompt
D27_OUT = WORKING_DIR / f'{RUN_NAME}_samples'


def d27_sample_all(server, tasks, contexts):
    # {instance_id: chat_n result} for every task; stops issuing new tasks when the session is nearly over. A task
    # whose request fails twice is left out (summary: tasks_not_sampled).
    results = {}

    def one(task):
        if SESSION_DEADLINE - time.monotonic() < 40 * 60:
            return task.instance_id, None
        for attempt in range(2):  # one failed request (HTTP error, timeout, malformed body) must not end the run
            try:
                return task.instance_id, server.chat_n(contexts[task.instance_id][1], D27_SAMPLES)
            except (OSError, ValueError, KeyError) as error:
                print(f'D27_REQUEST_ERROR {task.instance_id} attempt {attempt}: {error!r}'[:300], flush=True)
        return task.instance_id, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=D27_REQUESTS) as pool:
        for instance_id, result in pool.map(one, tasks):
            if result is not None:
                results[instance_id] = result
    return results


def d27_summary(rows, train_ids):
    # Per-task pass rates, the signal check and an MDE proxy (binomial sampling noise of a paired per-task mean
    # difference with D27_SAMPLES samples per task, both arms at the observed pass rates).
    by_task = collections.defaultdict(list)
    for row in rows:
        by_task[row['id']].append(row['reward'])
    rates = {t: sum(r) / len(r) for t, r in by_task.items()}
    informative_train = sorted(t for t in train_ids if t in rates and 0 < rates[t] < 1)
    variance = sum(2 * p * (1 - p) / D27_SAMPLES for p in rates.values()) / max(1, len(rates))
    return {'tasks': len(rates), 'samples': len(rows), 'mean_reward': round(sum(r['reward'] for r in rows) / max(1, len(rows)), 4),
            'outcomes': dict(collections.Counter(r['outcome'] for r in rows)),
            'informative_train_tasks': len(informative_train), 'stop_no_signal': len(informative_train) < 10,
            'all_zero_tasks': sum(p == 0 for p in rates.values()), 'all_one_tasks': sum(p == 1 for p in rates.values()),
            'ci_half_width_44_tasks': round(1.96 * math.sqrt(variance / 44), 4), 'pass_rates': rates}


def d27_run():
    D27_OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    contexts = {t.instance_id: rl_context(t, DATA_DIR / 'snapshots') for t in DEV_TASKS}
    server = RlServer(rl_model_path(MODEL_NAME), memory=0.85).start()
    try:
        sampled = d27_sample_all(server, DEV_TASKS, contexts)
    finally:
        server.stop()
    sample_seconds = time.monotonic() - started
    by_id = {t.instance_id: t for t in DEV_TASKS}
    rows, prompts = [], {}
    for instance_id, result in sampled.items():
        prompts[instance_id] = result['prompt_token_ids']
        for k, sample in enumerate(result['samples']):
            outcome, patch = rl_classify(sample, contexts[instance_id][0])
            rows.append({'id': instance_id, 'k': k, 'outcome': outcome, 'patch': patch, 'reward': 0,
                         'finish_reason': sample['finish_reason'], 'token_ids': sample['token_ids'],
                         'content': sample['content'][:6000], 'reasoning_chars': sample['reasoning_chars']})
    applied = [i for i, r in enumerate(rows) if r['outcome'] == 'applied']
    graded = rl_grade([(dataclasses.replace(by_id[rows[i]['id']], patch=rows[i]['patch']), 'reference_patch')
                       for i in applied], D27_PARALLEL_GRADING, D27_OUT / 'grading', timeout=RL_TRAIN_GRADE_TIMEOUT)
    for i, g in zip(applied, graded):
        rows[i]['reward'] = int(g['resolved'])
        rows[i]['grading_error'] = g['error']
    train_ids = [t.instance_id for t in DEV_TASKS if not is_heldout(t.instance_id)]
    summary = d27_summary(rows, train_ids)
    summary.update({'sample_seconds': round(sample_seconds, 1), 'total_seconds': round(time.monotonic() - started, 1),
                    'tasks_not_sampled': sorted(set(by_id) - set(sampled)),
                    'token_ids_returned': all(r['token_ids'] for r in rows) if rows else None})
    with open(D27_OUT / 'samples.jsonl', 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    (D27_OUT / 'prompt_token_ids.json').write_text(json.dumps(prompts), encoding='utf-8')
    (D27_OUT / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    bundle = WORKING_DIR / f'{RUN_NAME}_bundle.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name in ('samples.jsonl', 'prompt_token_ids.json', 'summary.json'):
            zf.write(D27_OUT / name, f'{RUN_NAME}_samples/{name}')
        st_file = WORKING_DIR / f'{RUN_NAME}_st_tasks.json'
        if st_file.is_file():
            zf.write(st_file, st_file.name)
    print('D27_SUMMARY ' + json.dumps({k: v for k, v in summary.items() if k != 'pass_rates'}), flush=True)
    print(f'BUNDLE {bundle} ({bundle.stat().st_size} bytes)', flush=True)
    return summary


if RUN_MODE == 'controls':
    D27_SUMMARY = d27_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: D27 runs only in the run copy (RUN_MODE controls).')
