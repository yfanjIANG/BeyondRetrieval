"""Offline tests for posttraining/swegym/agent.py and traj.py: the multi-turn loop on a toy repository with a scripted
model, limits and stop reasons, observation truncation, graded diff scope, token bookkeeping, loss spans and weights."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posttraining' / 'swegym'))
from load import sg_namespace  # noqa: E402
from test_swegym_grade import toy_task  # noqa: E402

NS = sg_namespace()


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


def call(name, **args):
    return {'id': f'call_{name}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


class ScriptedClient:
    """Replies from a script; prompt ids grow as prompt + action + a fake tool turn, like a consistent template."""

    def __init__(self, script, consistent=True):
        self.script, self.consistent, self.requests = list(script), consistent, []
        self.prompt = [1, 2, 3]

    def chat(self, messages, tools, max_tokens, seed):
        self.requests.append({'messages': json.loads(json.dumps(messages)), 'max_tokens': max_tokens, 'seed': seed})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        content, calls, n_tokens, finish = item
        action = list(range(100 + len(self.requests) * 10, 100 + len(self.requests) * 10 + n_tokens))
        prompt = list(self.prompt)
        self.prompt = prompt + action + ([7, 7] if self.consistent else [9]) if self.consistent else [5] + prompt
        return {'message': {'role': 'assistant', 'content': content, 'tool_calls': calls}, 'prompt_token_ids': prompt,
                'token_ids': action, 'logprobs': [-0.5] * n_tokens, 'finish_reason': finish}


FIX = call('edit_file', filepath='pkg/calc.py', old_string='return a - b', new_string='return a + b')


def run(tmp_path, script, hint=None, **limits):
    root = tmp_path / 'root'
    task = toy_task(root, NS)
    box = NS['SgSandbox'](root, mode='local')
    client = ScriptedClient(script)
    lim = NS['SgLimits'](**{'observation_tokens': 400, **limits})
    traj = NS['sg_rollout'](task['problem_statement'] if 'problem_statement' in task else 'add() subtracts', box,
                            client, lim, seed=7, policy={'name': 'base'}, truncate=NS['SgTruncator'](CharTokenizer(),
                                                                                                  lim.observation_tokens),
                            **({'hint': hint} if hint is not None else {}))
    return task, root, traj, client


def test_without_a_hint_the_user_message_is_the_g10_message(tmp_path):
    import hashlib
    _, _, traj, client = run(tmp_path, [('DONE: nothing', [], 3, 'stop')])
    expected = NS['SG_USER'].format(issue='add() subtracts')
    assert client.requests[0]['messages'][1]['content'] == expected
    assert NS['sg_user_message']('add() subtracts') == expected
    assert traj['hint'] is None and traj['user_sha256'] == hashlib.sha256(expected.encode()).hexdigest()


def test_a_hint_adds_exactly_one_sentence_naming_the_file(tmp_path):
    import hashlib
    _, _, traj, client = run(tmp_path, [('DONE: nothing', [], 3, 'stop')], hint='pkg/calc.py')
    plain = NS['SG_USER'].format(issue='add() subtracts')
    sent = client.requests[0]['messages'][1]['content']
    assert sent == plain + '\n\nThe reference fix modifies /testbed/pkg/calc.py.'
    assert traj['hint'] == 'pkg/calc.py' and traj['user_sha256'] == hashlib.sha256(sent.encode()).hexdigest()
    assert traj['user_sha256'] != hashlib.sha256(plain.encode()).hexdigest()
    assert client.requests[0]['messages'][0]['content'] == NS['sg_system_prompt'](NS['SgLimits'](observation_tokens=400))


def test_loop_fixes_the_toy_task_and_records_every_turn(tmp_path):
    script = [('', [call('read_file', filepath='pkg/calc.py')], 12, 'tool_calls'),
              ('', [FIX], 20, 'tool_calls'),
              ('', [call('run_command', command='python -c "from pkg.calc import add; print(add(2, 3))"')], 15,
               'tool_calls'),
              ('DONE: fixed add', [], 6, 'stop')]
    task, root, traj, client = run(tmp_path, script)
    assert traj['stop'] == 'model_stop' and traj['tool_calls'] == 3 and len(traj['turns']) == 4
    assert traj['new_tokens'] == 12 + 20 + 15 + 6
    assert '+    return a + b' in traj['diff'] and traj['dropped_paths'] == []
    obs = traj['turns'][2]['observations'][0]
    assert obs['name'] == 'run_command' and '5' in json.loads(obs['raw'])['stdout']
    assert [r['seed'] for r in client.requests] == [7000, 7001, 7002, 7003]
    assert [r['max_tokens'] for r in client.requests] == [4096, 4084, 4064, 4049]
    tool_msgs = [m for m in client.requests[-1]['messages'] if m['role'] == 'tool']
    assert len(tool_msgs) == 3 and all(m['tool_call_id'] for m in tool_msgs)
    work = tmp_path / 'work'
    work.mkdir()
    graded = NS['sg_grade'](task, traj['diff'], root, work, mode='local', timeout=120, label='model')
    assert not graded['resolved']  # the agent edited the task root in place here; the clone sees the fix twice
    assert graded['apply_error']


def test_graded_diff_is_applied_to_a_clean_root(tmp_path):
    script = [('', [FIX], 20, 'tool_calls'), ('DONE', [], 3, 'stop')]
    root = tmp_path / 'task_root'
    task = toy_task(root, NS)
    run_root = tmp_path / 'run_root'
    NS['sg_clone_root'](root, run_root, owner=None)
    box = NS['SgSandbox'](run_root, mode='local')
    lim = NS['SgLimits']()
    traj = NS['sg_rollout']('add() subtracts', box, ScriptedClient(script), lim, 1, {'name': 'base'},
                            NS['SgTruncator'](CharTokenizer(), lim.observation_tokens))
    work = tmp_path / 'work'
    work.mkdir()
    graded = NS['sg_grade'](task, traj['diff'], root, work, mode='local', timeout=120, label='model')
    assert graded['applied'] and graded['resolved'], graded.get('log', '')[-600:]


def test_tool_call_budget_ends_the_run_and_keeps_the_edit(tmp_path):
    script = [('', [FIX, call('read_file', filepath='pkg/calc.py')], 30, 'tool_calls'),
              ('', [call('run_command', command='true')], 5, 'tool_calls')]
    _, _, traj, client = run(tmp_path, script, max_tool_calls=2)
    assert traj['stop'] == 'max_tool_calls' and traj['tool_calls'] == 2 and len(client.requests) == 1
    assert '+    return a + b' in traj['diff']


def test_token_budget_and_length_stop(tmp_path):
    script = [('', [call('read_file', filepath='pkg/calc.py')], 50, 'tool_calls'), ('partial', [], 60, 'length')]
    _, _, traj, client = run(tmp_path, script, max_new_tokens=110)
    assert traj['stop'] == 'max_new_tokens' and client.requests[1]['max_tokens'] == 60
    assert traj['diff'] == ''


def test_bad_arguments_unknown_tool_and_infra_stop(tmp_path):
    bad = {'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"filepath": '}}
    script = [('', [bad, call('delete_repo')], 8, 'tool_calls'), RuntimeError('HTTP 500: engine dead')]
    _, _, traj, client = run(tmp_path, script)
    first = traj['turns'][0]
    assert [json.loads(o['raw'])['error_type'] for o in first['observations']] == ['InvalidArguments', 'UnknownTool']
    assert first['repaired_arguments'] == 1
    sent = client.requests[1]['messages'][2]['tool_calls'][0]['function']['arguments']
    assert json.loads(sent) == {'raw_arguments': '{"filepath": '}
    assert traj['stop'] == 'infra_error' and 'engine dead' in traj['infra_error']


def test_observation_truncation_keeps_head_and_tail(tmp_path):
    script = [('', [call('run_command', command="python -c \"print('A' * 3000 + 'Z' * 3000)\"")], 9,
               'tool_calls'), ('DONE', [], 2, 'stop')]
    _, _, traj, client = run(tmp_path, script, observation_tokens=300)
    obs = traj['turns'][0]['observations'][0]
    assert obs['truncated'] and obs['tokens'] > 6000 and len(obs['shown']) < 400
    assert 'tokens truncated' in obs['shown'] and obs['shown'].rstrip().endswith('"}')
    assert client.requests[1]['messages'][-1]['content'] == obs['shown']


def test_test_file_edits_are_not_graded(tmp_path):
    edit_test = call('write_file', filepath='tests/test_calc.py', content='def test_small():\n    pass\n')
    script = [('', [FIX, edit_test], 30, 'tool_calls'), ('DONE', [], 2, 'stop')]
    _, _, traj, _ = run(tmp_path, script)
    assert traj['dropped_paths'] == ['tests/test_calc.py']
    assert 'tests/test_calc.py' in traj['diff_full'] and 'tests/test_calc.py' not in traj['diff']


def test_paths_outside_the_repository_are_refused(tmp_path):
    script = [('', [call('read_file', filepath='../../etc/passwd'), call('write_file', filepath='/tmp/../../x',
                                                                          content='x')], 9, 'tool_calls'),
              ('DONE', [], 2, 'stop')]
    _, _, traj, _ = run(tmp_path, script)
    kinds = [json.loads(o['raw'])['error_type'] for o in traj['turns'][0]['observations']]
    assert kinds == ['FileReadError', 'FileWriteError']


def traj_from(client_script):
    client = ScriptedClient(client_script)
    turns = []
    for _ in client_script:
        r = client.chat([], [], 100, 0)
        turns.append({'prompt_token_ids': r['prompt_token_ids'], 'token_ids': r['token_ids']})
    return {'turns': turns}


def test_merged_sequence_spans_cover_actions_only():
    traj = traj_from([('', [], 3, 'tool_calls'), ('', [], 2, 'tool_calls'), ('', [], 4, 'stop')])
    ids, spans = NS['sg_merged'](traj)
    last = traj['turns'][-1]
    assert ids == last['prompt_token_ids'] + last['token_ids']
    assert [ids[s:e] for s, e in spans] == [t['token_ids'] for t in traj['turns']]
    assert NS['sg_prefix_checks'](traj) == [True, True]
    broken = {'turns': [traj['turns'][0], {'prompt_token_ids': [9, 9], 'token_ids': [1]}]}
    assert NS['sg_merged'](broken) is None and NS['sg_prefix_checks'](broken) == [False]


def test_loss_weights_follow_the_frozen_rule():
    def t(reward, n):
        return {'reward': reward, 'turns': [{'prompt_token_ids': [1], 'token_ids': list(range(n))}]}

    groups = [[t(1, 10), t(0, 20), t(0, 5), t(0, 5)], [t(0, 3)] * 4, [t(1, 4)] * 4]
    weights = NS['sg_loss_weights'](groups)
    assert {(g, i) for g, i, _ in weights} == {(0, 0), (0, 1), (0, 2), (0, 3)}
    w = {i: x for _, i, x in weights}
    assert w[0] == pytest.approx(0.75 / (10 * 4 * 1)) and w[1] == pytest.approx(-0.25 / (20 * 4 * 1))


def test_span_nll_matches_per_turn_teacher_forcing():
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    hf = transformers.LlamaForCausalLM(config)

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = hf
            self.base_model = type('B', (), {'model': hf})()

    model = Wrapped()
    nll_spans = NS['sg_span_nll_factory'](model, softcap=None, chunk=3)
    traj = traj_from([('', [], 5, 'tool_calls'), ('', [], 4, 'tool_calls'), ('', [], 6, 'stop')])
    merged_ids, spans = NS['sg_merged'](traj)
    merged = nll_spans(merged_ids, spans)
    merged.backward()
    g_merged = torch.cat([p.grad.flatten().clone() for p in hf.parameters()])
    hf.zero_grad()
    per_turn = 0.0
    for prompt, action in NS['sg_turn_examples'](traj):
        loss = nll_spans(prompt + action, [(len(prompt), len(prompt) + len(action))])
        loss.backward()
        per_turn += float(loss)
    g_turns = torch.cat([p.grad.flatten() for p in hf.parameters()])
    assert float(merged) == pytest.approx(per_turn, rel=1e-5)
    assert torch.allclose(g_merged, g_turns, atol=1e-5)
    # tokens outside spans carry no loss: changing a tool-output id leaves the action loss of turn 0 unchanged
    prompt, action = NS['sg_turn_examples'](traj)[0]
    base = float(nll_spans(prompt + action + [7, 7], [(len(prompt), len(prompt) + len(action))]))
    other = float(nll_spans(prompt + action + [8, 8], [(len(prompt), len(prompt) + len(action))]))
    assert base == pytest.approx(other)


def test_failed_final_diff_is_an_infra_stop_that_keeps_turns(tmp_path):
    script = [('', [FIX, call('run_command', command='rm -rf .git')], 20, 'tool_calls'), ('DONE', [], 2, 'stop')]
    _, _, traj, _ = run(tmp_path, script)
    assert traj['stop'] == 'infra_error' and traj['stop_before_diff'] == 'model_stop'
    assert 'final diff failed' in traj['infra_error'] and len(traj['turns']) == 2


def test_read_file_refuses_a_fifo(tmp_path):
    import os
    script = [('', [call('run_command', command='mkfifo pipe'), call('read_file', filepath='pipe'),
                    call('edit_file', filepath='pipe', old_string='a', new_string='b')], 9, 'tool_calls'),
              ('DONE', [], 2, 'stop')]
    _, root, traj, _ = run(tmp_path, script)
    kinds = [json.loads(o['raw'])['status'] for o in traj['turns'][0]['observations']]
    assert kinds == ['ok', 'error', 'error'] and os.path.exists(root / 'testbed' / 'pipe')
