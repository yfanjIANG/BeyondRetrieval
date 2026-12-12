# D35 (EXPERIMENTS.md): does naming the file the reference fix modifies let E4B fix tasks it otherwise misses? 30
# frozen development tasks (posttraining/configs/d35_tasks.json, loaded as G10_TASKS so the G10 helpers apply), each
# run 4 times in arm A (the issue only, G10's exact message) and 4 times in arm B (plus one sentence naming the file).
# Same model, tools, limits, sampling, seeds and grader for both arms; a fresh root for every run; arms of the same task
# and sample run side by side; tasks in a seeded order that mixes repositories. No training. Reuses g10_probe.py (roots
# from the G10-ENV-style output, gate, offline controls, grading) and d35_lib.py (reference-file diagnostic, prompt
# check, rows, decision rule). d35_result.json is written after the gate, after the runs and at the end; the planned
# tasks (D35_START), every run (D35_TRAJ) and every control verdict (D35_CONTROL) are also logged as they finish, so
# posttraining/swegym/d35_table.py rebuilds the table from the log alone after a watchdog stop.
import uuid

D35_OUT = WORKING_DIR / 'd35_out'
D35_SAMPLES, D35_PARALLEL, D35_SEED = 4, 8, 351_000
D35_LIMITS = SgLimits(max_tool_calls=16, max_new_tokens=8192, wall_seconds=600.0, max_model_len=49152)  # G10 probe 2
D35_JOB_RESERVE = 12 * 60  # a run starts only with this much session left (G10 probe 2: runs <= 151 s, grading <= 23 s)
D35_REGRADE_RESERVE = G10P_GRADE_TIMEOUT + 120  # a regrade starts only when a full grading still fits
G10P_OUT = D35_OUT  # the reused G10 helpers write controls and grading logs here
G10P_ROOT_WORKERS = 16  # 30 task roots on the 48-CPU GPU host
assert D35_LIMITS == G10P_LIMITS, 'D35 must use the frozen G10 probe-2 limits'


def d35_save(result):
    D35_OUT.mkdir(parents=True, exist_ok=True)
    (D35_OUT / 'd35_result.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')


def d35_log_traj(traj, graded):
    """One D35_TRAJ line per run record: everything d35_row needs, so the table can be rebuilt from the log."""
    g10p_log('D35_TRAJ', {'id': traj['run_id'], 'task': traj['instance_id'], 'arm': traj['arm'],
                          'sample': traj['sample'], 'reward': traj['reward'], 'verified': traj['verified'],
                          'stop': traj['stop'], 'calls': traj['tool_calls'], 'new_tokens': traj['new_tokens'],
                          'wall': traj['wall_seconds'], 'grade_s': graded.get('seconds'),
                          'grade_timeout': graded.get('timed_out'), 'ref_modified': traj['ref_modified'],
                          'ref_read': traj['ref_read'], 'files_changed': traj['files_changed'], 'empty': traj['empty'],
                          'prompt_ok': traj['prompt_ok'], 'rerun': traj.get('rerun', False),
                          'regraded': traj.get('regraded', False),
                          'infra': (traj.get('infra_error') or graded.get('infra_error') or '')[:120]})


def d35_trajectory(task, arm, k, root_info, client, truncate, rerun=False):
    """One run of one arm: rollout in a fresh clone (arm B gets the hint), grading in a clean clone, the
    reference-file diagnostic and the first-message check. The seed depends on task and sample only, so both arms
    share it. A rerun keeps the failed attempt's trajectory as {arm}{k}_attempt0.json."""
    iid, path = task['instance_id'], task['hint_path']
    run_id = f'{iid}#{arm}{k}'
    # A neutral directory name: tool error messages can show this host path, and it must not tell the model its arm.
    run_root = G10P_SCRATCH / 'runs' / uuid.uuid4().hex[:12]
    started = time.monotonic()
    traj = {'stop': 'infra_error', 'infra_error': '', 'turns': [], 'diff': '', 'diff_full': '', 'tool_calls': 0,
            'new_tokens': 0, 'wall_seconds': 0.0, 'max_turn_tokens': 0, 'user_sha256': None}
    if SESSION_DEADLINE - time.monotonic() < D35_JOB_RESERVE:
        traj.update({'stop': 'deadline_skip', 'infra_error': 'not started: session reserve reached'})
    else:
        try:
            sg_clone_root(root_info['root'], run_root, owner=root_info['user'])
            box = SgSandbox(run_root, mode='chroot', user=root_info['user'])
            traj = sg_rollout(task['problem_statement'], box, client, D35_LIMITS,
                              D35_SEED + G10_TASK_INDEX[iid] * 10 + k, {'name': 'base', 'adapter': None}, truncate,
                              hint=path if arm == 'B' else None)
        except Exception as error:  # an environment failure around the rollout: recorded, never a reward
            traj['infra_error'] = repr(error)[:500]
        finally:
            sg_kill_root(run_root)
            subprocess.run(['rm', '-rf', str(run_root)], capture_output=True)
            traj['wall_seconds'] = traj.get('wall_seconds') or round(time.monotonic() - started, 1)
    graded = {'resolved': False, 'infra_error': 'not graded'}
    if traj['stop'] not in ('infra_error', 'deadline_skip'):
        work = G10P_SCRATCH / 'grading' / f'{iid}_{arm}{k}'
        try:
            work.mkdir(parents=True, exist_ok=True)
            graded = sg_grade(task, traj['diff'], root_info['root'], work, timeout=G10P_GRADE_TIMEOUT, label='model')
            sg_save_log(graded, D35_OUT / 'grading' / iid / f'{arm}{k}.log')
        except Exception as error:
            graded = {'resolved': False, 'infra_error': f'grader: {error!r}'[:500]}
    verified = (traj['stop'] not in ('infra_error', 'deadline_skip') and not graded.get('infra_error')
                and not graded.get('timed_out'))
    traj.update({'run_id': run_id, 'instance_id': iid, 'arm': arm, 'sample': k, 'verified': verified,
                 'reward': int(bool(graded.get('resolved')) and verified), 'grade': sg_row_summary(graded),
                 'patch_key': g10p_patch_key(traj['diff']), 'empty': not traj['diff'], 'rerun': rerun,
                 'run_dir': run_root.name, **d35_ref_touch(traj, path)})
    traj['prompt_ok'] = d35_prompt_ok(traj, task['problem_statement'], path)
    out = D35_OUT / 'trajectories' / iid / f'{arm}{k}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    if rerun and out.exists():
        out.rename(out.with_name(f'{arm}{k}_attempt0.json'))
    out.write_text(json.dumps(traj), encoding='utf-8')
    d35_log_traj(traj, graded)
    return traj


def d35_regrade(task, traj, root_info):
    """Grade the saved diff of a run whose grader failed once more (the rollout is not repeated). Skipped, leaving the
    run unverified, when a full grading no longer fits in the session."""
    iid, arm, k = task['instance_id'], traj['arm'], traj['sample']
    if SESSION_DEADLINE - time.monotonic() < D35_REGRADE_RESERVE:
        traj['regrade_skipped'] = 'session reserve reached'
        return traj
    work = G10P_SCRATCH / 'grading' / f'{iid}_{arm}{k}_regrade'
    try:
        work.mkdir(parents=True, exist_ok=True)
        graded = sg_grade(task, traj['diff'], root_info['root'], work, timeout=G10P_GRADE_TIMEOUT, label='model')
        sg_save_log(graded, D35_OUT / 'grading' / iid / f'{arm}{k}_regrade.log')
    except Exception as error:
        graded = {'resolved': False, 'infra_error': f'grader: {error!r}'[:500]}
    verified = not graded.get('infra_error') and not graded.get('timed_out')
    traj.update({'verified': verified, 'reward': int(bool(graded.get('resolved')) and verified),
                 'first_grade': traj['grade'], 'grade': sg_row_summary(graded), 'regraded': True})
    (D35_OUT / 'trajectories' / iid / f'{arm}{k}.json').write_text(json.dumps(traj), encoding='utf-8')
    d35_log_traj(traj, graded)
    return traj


def d35_controls(tasks, roots, box):
    """The offline empty / reference controls on this host, one D35_CONTROL line per task as soon as all are done."""
    verdicts = g10p_controls(tasks, roots)
    for iid, control in verdicts.items():
        g10p_log('D35_CONTROL', dict(control, task=iid, source='offline'))
    box.update(verdicts)


def d35_run():
    started = time.monotonic()
    D35_OUT.mkdir(parents=True, exist_ok=True)
    layers_dir, env_result = g10p_inputs()
    planned = G10_TASKS['candidates']  # the 30 frozen tasks: every one gets a row, complete or not
    selected = env_result['selected']
    assert selected and set(selected) <= {t['instance_id'] for t in planned}, \
        'attach the D35-ENV version output: its selected tasks must be D35 tasks'
    tasks = [t for t in planned if t['instance_id'] in selected]
    jobs = d35_jobs(tasks, D35_SAMPLES, seed=D35_SEED)
    result = {'experiment': 'D35', 'selected': selected, 'limits': dataclasses.asdict(D35_LIMITS),
              'samples': D35_SAMPLES, 'host': sg_probe_host(G10P_SCRATCH)}
    g10p_log('D35_START', {'tasks': [{k: t[k] for k in ('instance_id', 'repo', 'hint_path')} for t in planned],
                           'run_order': list(dict.fromkeys(t['instance_id'] for t, _, _ in jobs)),
                           'samples': D35_SAMPLES, 'host': result['host']})
    env_verdicts = {r['instance_id']: r.get('verdict') for r in env_result.get('tasks', [])}
    controls_all = {}  # every planned task's control: offline on this host, or why it has none
    for t in planned:
        if t['instance_id'] not in selected:
            controls_all[t['instance_id']] = {'verdict': f"not selected in D35-ENV ({env_verdicts.get(t['instance_id'])})",
                                              'source': 'env'}
            g10p_log('D35_CONTROL', dict(controls_all[t['instance_id']], task=t['instance_id']))
    roots = {}
    builder = threading.Thread(target=g10p_build_roots, args=(tasks, layers_dir, env_result, roots), daemon=True)
    builder.start()
    server = None
    try:
        server = RlServer(rl_model_path(MODEL_NAME), memory=G10P_VLLM_MEMORY, max_loras=2,
                          max_model_len=D35_LIMITS.max_model_len, sleep_mode=True).start()
        globals()['server_instance'] = server.server
        result['vllm_ready_s'] = round(time.monotonic() - started, 1)
        builder.join()
        result['roots_s'] = roots.pop('_seconds', None)
        result['root_errors'] = roots.pop('_errors', {})
        for iid, error in result['root_errors'].items():
            if iid in selected:
                controls_all[iid] = {'verdict': f'task root failed: {error}'[:300], 'source': 'root'}
                g10p_log('D35_CONTROL', dict(controls_all[iid], task=iid))
        tasks = [t for t in tasks if t['instance_id'] in roots]
        jobs = [job for job in jobs if job[0]['instance_id'] in roots]
        if tasks:
            result['chroot_gate'] = g10p_gate(roots[tasks[0]['instance_id']])
        result['free_gib_tmp'] = round(shutil.disk_usage('/tmp').free / 2 ** 30, 1)
        d35_save(result)
        if not tasks or not result['chroot_gate']['ok'] or result['free_gib_tmp'] < G10P_MIN_FREE_GIB:
            result['stop'] = 'gate failed: task roots, chroot or free disk'
            return result
        from transformers import AutoTokenizer
        truncate = SgTruncator(AutoTokenizer.from_pretrained(str(rl_model_path(MODEL_NAME))),
                               D35_LIMITS.observation_tokens)
        client = SgVllmClient(server, server.base_model, D35_LIMITS)
        controls_box = {}
        controls = threading.Thread(target=d35_controls, args=(tasks, roots, controls_box), daemon=True)
        controls.start()
        t0 = time.monotonic()

        def run(job, rerun=False):
            task, arm, k = job
            return d35_trajectory(task, arm, k, roots[task['instance_id']], client, truncate, rerun=rerun)

        with concurrent.futures.ThreadPoolExecutor(max_workers=D35_PARALLEL) as pool:
            trajs = list(pool.map(run, jobs))
            kinds = {i: d35_retry_kind(t) for i, t in enumerate(trajs)}
            result['retried'] = {trajs[i]['run_id']: kind for i, kind in kinds.items() if kind}

            def again(i):
                task, _, _ = jobs[i]
                if kinds[i] == 'rerun':
                    return run(jobs[i], rerun=True)
                return d35_regrade(task, trajs[i], roots[task['instance_id']])

            retry = [i for i, kind in kinds.items() if kind]
            for i, redone in zip(retry, pool.map(again, retry)):
                trajs[i] = redone
        result['rollout_s'] = round(time.monotonic() - t0, 1)
        d35_save(result)
        controls.join(timeout=max(0, SESSION_DEADLINE - time.monotonic() - 120))
        result['controls_offline'] = dict(controls_box)
        controls_all.update(controls_box)
        result['prompt_check'] = d35_prompt_check(trajs, {t['instance_id']: t['problem_statement'] for t in tasks},
                                                  {t['instance_id']: t['hint_path'] for t in tasks})
        if result['prompt_check']['mismatches']:
            result['invalid'] = 'a run sent the wrong first message for its arm; the comparison is void'
        result['rows'] = d35_rows(planned, trajs, controls_all, D35_SAMPLES)
        for row in result['rows']:
            g10p_log('D35_ROW', row)
        result['decision'] = {'primary': d35_decide(result['rows']), 'robust': d35_decide(result['rows'], min_pass=2)}
        g10p_log('D35_DECISION', dict(result['decision'], prompt_check=result['prompt_check'],
                                      invalid=result.get('invalid')))
        return result
    finally:
        if server is not None:
            server.stop()
        result['session_node_hours'] = round((time.monotonic() - started) / 3600, 3)
        d35_save(result)
        with zipfile.ZipFile(WORKING_DIR / 'd35_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in D35_OUT.rglob('*'):
                if path.is_file():
                    zf.write(path, path.relative_to(D35_OUT.parent))
        g10p_log('D35_RESULT', {k: result.get(k) for k in ('vllm_ready_s', 'roots_s', 'rollout_s', 'retried', 'stop',
                                                          'invalid', 'session_node_hours')})


if RUN_MODE == 'controls' and PROBE_STAGE == 'D35':
    D35_RESULT = d35_run()
    if SESSION_WATCHDOG is not None:
        SESSION_WATCHDOG.cancel()
else:
    print('Skipped: D35 runs only in the D35 run copy (RUN_MODE controls, PROBE_STAGE D35).')
