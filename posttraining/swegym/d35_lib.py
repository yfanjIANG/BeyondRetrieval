# D35 (EXPERIMENTS.md): does naming the file the reference fix modifies let E4B fix tasks it otherwise misses? Pure
# helpers shared by the GPU cell (posttraining/cells/d35_probe.py) and the local table (d35_table.py): the reference-file
# diagnostic, the job order, the check that every run sent its arm's first message, the per-task rows and the paired
# decision rule fixed before the run. Uses sg_patch_files (common.py), sg_parse_arguments and sg_user_message
# (agent.py) when loaded after the other swegym modules; the row and decision helpers need nothing else.
import hashlib
import math
import random
import re

D35_ARMS = ('A', 'B')  # A: the issue only; B: the issue plus one sentence naming the reference file
D35_FILE_TOOLS = ('read_file', 'edit_file', 'write_file')
D35_MIN_TASKS = 24  # of the 30 frozen tasks; fewer complete tasks give no conclusion (decision 'insufficient')


def d35_ref_touch(traj: dict, path: str) -> dict:
    """Did the run modify the reference file (it is in the graded diff) and did it read it (a file tool on that path,
    or a shell command naming the path, the path without src/, or the file name)?"""
    changed = sg_patch_files(traj.get('diff') or '')  # noqa: F821 (swegym namespace)
    short = path[4:] if path.startswith('src/') else path
    base = path.rsplit('/', 1)[-1]
    # the file name alone, optionally after ./, but not after another directory (hydra/core/utils.py is not
    # hydra/_internal/utils.py); same boundary as select_d35.issue_names_file
    base_re = re.compile(r'(?<![\w./-])(?:\./)?' + re.escape(base) + r'\b') if base != '__init__.py' else None
    read = False
    for turn in traj.get('turns') or []:
        for call in turn.get('tool_calls') or []:
            name = (call.get('function') or {}).get('name', '')
            try:
                args = sg_parse_arguments((call.get('function') or {}).get('arguments'))  # noqa: F821 (swegym namespace)
            except ValueError:
                continue
            if name in D35_FILE_TOOLS:
                target = str(args.get('filepath', '')).strip()
                for prefix in ('/testbed/', './'):
                    target = target[len(prefix):] if target.startswith(prefix) else target
                read = read or target == path
            elif name == 'run_command':
                command = str(args.get('command', ''))
                read = read or path in command or short in command or bool(base_re and base_re.search(command))
    return {'ref_modified': path in changed, 'ref_read': read or path in changed, 'files_changed': len(changed)}


def d35_jobs(tasks: list, samples: int, seed=None) -> list:
    """(task, arm, sample): the runs of one task together, both arms of the same sample next to each other, so they run
    at the same time. With a seed the task order is a fixed shuffle, so a session cut short loses tasks from every
    repository instead of the last repository in the list."""
    order = list(tasks)
    if seed is not None:
        random.Random(seed).shuffle(order)
    return [(t, arm, k) for t in order for k in range(samples) for arm in D35_ARMS]


def d35_user_sha(issue: str, hint) -> str:
    return hashlib.sha256(sg_user_message(issue, hint).encode()).hexdigest()  # noqa: F821 (swegym namespace)


def d35_prompt_ok(traj: dict, issue: str, hint_path: str) -> bool:
    """The run sent exactly its arm's first user message: arm A the G10 message with no hint, arm B that message plus
    the hint sentence. A run that never reached the model (no user_sha256) passes."""
    if not traj.get('user_sha256'):
        return True
    return traj['user_sha256'] == d35_user_sha(issue, None if traj['arm'] == 'A' else hint_path)


def d35_prompt_check(trajs: list, issues: dict, hints: dict) -> dict:
    """d35_prompt_ok over all runs: how many were checked and which sent the wrong first message."""
    started = [t for t in trajs if t.get('user_sha256')]
    mismatches = [f"{t['instance_id']} {t['arm']}#{t.get('sample')}" for t in started
                  if not d35_prompt_ok(t, issues[t['instance_id']], hints[t['instance_id']])]
    return {'checked': len(started), 'mismatches': mismatches}


def d35_retry_kind(traj: dict):
    """'rerun' when the rollout itself failed for infrastructure reasons (same input and seed, once), 'regrade' when
    only the grader failed (the saved diff is graded again), None otherwise: model failures, a grading timeout of a
    valid environment, and runs not started for lack of session time are kept as they are (EXPERIMENTS.md, v2 clause 5)."""
    if traj['verified'] or traj['stop'] == 'deadline_skip':
        return None
    if traj['stop'] == 'infra_error':
        return 'rerun'
    return 'regrade' if (traj.get('grade') or {}).get('infra_error') else None


def d35_row(task: dict, trajs: list, control: dict, samples: int) -> dict:
    """Per-task line of the paired table: passes per arm, arm-A runs that modified / read the reference file, empty
    patches, runs that sent the wrong first message, and whether the task enters the table (every planned run of
    both arms verified, offline control valid). trajs: the final record of each run of this task (a full trajectory
    or its D35_TRAJ log line)."""
    arm = {a: sorted((t for t in trajs if t['arm'] == a), key=lambda t: t['sample']) for a in D35_ARMS}
    return {'instance_id': task['instance_id'], 'repo': task['repo'], 'hint_path': task['hint_path'],
            'a_rewards': [t['reward'] for t in arm['A']], 'b_rewards': [t['reward'] for t in arm['B']],
            'a_pass': sum(t['reward'] for t in arm['A']), 'b_pass': sum(t['reward'] for t in arm['B']),
            'a_ref_modified': sum(bool(t['ref_modified']) for t in arm['A']),
            'a_ref_read': sum(bool(t['ref_read']) for t in arm['A']),
            'b_ref_modified': sum(bool(t['ref_modified']) for t in arm['B']),
            'a_empty': sum(bool(t['empty']) for t in arm['A']), 'b_empty': sum(bool(t['empty']) for t in arm['B']),
            'prompt_mismatches': sum(t['prompt_ok'] is False for t in trajs),
            'verified': sum(bool(t['verified']) for t in trajs), 'control_offline': control.get('verdict'),
            'complete': (all(len(arm[a]) == samples for a in D35_ARMS) and all(t['verified'] for t in trajs)
                         and control.get('verdict') == 'valid')}


def d35_rows(tasks: list, trajs: list, controls: dict, samples: int) -> list:
    """One row per planned task, in the given order. trajs may hold several records of one run (a first attempt and its
    rerun or regrade, each with the same 'id'); the last one counts. A task with no runs or no control is incomplete."""
    last = {}
    for t in trajs:
        last[t.get('id') or (t['instance_id'], t['arm'], t['sample'])] = t
    by_task = {}
    for t in last.values():
        by_task.setdefault(t['instance_id'], []).append(t)
    return [d35_row(task, by_task.get(task['instance_id'], []), controls.get(task['instance_id']) or {}, samples)
            for task in tasks]


def d35_sign_p(b: int, c: int) -> float:
    """One-sided exact sign test on discordant tasks: P(at least b of b + c favour B | no difference)."""
    n = b + c
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0


def d35_decide(rows: list, min_pass: int = 1, go_min: int = 5, alpha: float = 0.05, unsuitable_max: int = 2,
               min_tasks: int = D35_MIN_TASKS) -> dict:
    """The pre-registered rule. rows: one per planned task with a_pass / b_pass and a_rewards / b_rewards (passes out
    of the fixed samples per arm), a_ref_modified (arm-A runs whose diff touched the reference file), prompt_mismatches
    and complete (both arms have every sample verified and the offline control is valid). A task counts as solved by an
    arm with at least `min_pass` passes (primary 1, robustness 2). In order:
    invalid: any run sent the wrong first message for its arm (the comparison is void).
    insufficient: fewer than `min_tasks` complete tasks (no conclusion, whatever the counts).
    go: at least `go_min` tasks solved only by B and a one-sided sign test p <= alpha; go_not_localization when fewer
    than half of those tasks are ones where arm A never modified the reference file.
    not_suitable: B solves at most `unsuitable_max` tasks. Anything else is undecided."""
    used = [r for r in rows if r['complete']]
    mismatches = sum(r.get('prompt_mismatches', 0) for r in rows)
    a_runs = sum(len(r['a_rewards']) for r in used)
    b_runs = sum(len(r['b_rewards']) for r in used)
    a = [r['a_pass'] >= min_pass for r in used]
    b = [r['b_pass'] >= min_pass for r in used]
    b_only = [r for r, x, y in zip(used, a, b) if y and not x]
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    never = sum(1 for r in b_only if r['a_ref_modified'] == 0)
    p = d35_sign_p(len(b_only), a_only)
    if mismatches:
        decision = 'invalid'
    elif len(used) < min_tasks:
        decision = 'insufficient'
    elif len(b_only) >= go_min and p <= alpha:
        decision = 'go' if never >= math.ceil(len(b_only) / 2) else 'go_not_localization'
    elif sum(b) <= unsuitable_max:
        decision = 'not_suitable'
    else:
        decision = 'undecided'
    return {'min_pass': min_pass, 'tasks': len(used), 'excluded_incomplete': len(rows) - len(used),
            'both': sum(1 for x, y in zip(a, b) if x and y), 'a_only': a_only, 'b_only': len(b_only),
            'neither': sum(1 for x, y in zip(a, b) if not x and not y), 'a_solved': sum(a), 'b_solved': sum(b),
            'sign_p': p, 'b_only_a_never_modified': never, 'a_runs': a_runs, 'b_runs': b_runs,
            'a_run_rate': sum(sum(r['a_rewards']) for r in used) / a_runs if a_runs else None,
            'b_run_rate': sum(sum(r['b_rewards']) for r in used) / b_runs if b_runs else None,
            'prompt_mismatches': mismatches, 'decision': decision}
