# The G10 multi-turn agent: A28's tools (run_command, read_file, edit_file, write_file; no submit tool, the run ends
# when a reply has no tool call) on a chrooted SWE-Gym task root, served by vLLM's chat API with Gemma 4 native tool
# calling. Every turn keeps the exact prompt token ids vLLM rendered, the generated token ids and their sampling
# log-probabilities, the tool calls, each tool's raw output and the token-truncated text the model actually saw, the
# policy version and timings. Limits (tool calls, new tokens, wall clock) are frozen in SgLimits; reaching one ends the
# run and the working tree is graded as it is. Tool behaviour follows swegemma 0.2.11 (JSON status responses, read_file
# capped at 150 lines / 10,000 characters, edit_file through adk_eval_core's matcher when it is installed).
import dataclasses
import hashlib
import threading

SG_TOOLS = [
    {'type': 'function', 'function': {
        'name': 'run_command', 'description': 'Execute a shell command in the repository (working directory /testbed). '
        'Use it to search (git grep, find), run Python, and run targeted tests. No network access.',
        'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}},
    {'type': 'function', 'function': {
        'name': 'read_file', 'description': 'Read a file of the repository, optionally lines start_line..end_line '
        '(1-indexed, inclusive). At most 150 lines are returned per call.',
        'parameters': {'type': 'object', 'properties': {'filepath': {'type': 'string'},
                                                         'start_line': {'type': 'integer'},
                                                         'end_line': {'type': 'integer'}},
                       'required': ['filepath']}}},
    {'type': 'function', 'function': {
        'name': 'edit_file', 'description': 'Replace one contiguous block of text in an existing file. old_string '
        'must match exactly one location; include 2-4 lines of surrounding context.',
        'parameters': {'type': 'object', 'properties': {'filepath': {'type': 'string'},
                                                         'old_string': {'type': 'string'},
                                                         'new_string': {'type': 'string'}},
                       'required': ['filepath', 'old_string', 'new_string']}}},
    {'type': 'function', 'function': {
        'name': 'write_file', 'description': 'Create or overwrite a file with the given full content.',
        'parameters': {'type': 'object', 'properties': {'filepath': {'type': 'string'},
                                                         'content': {'type': 'string'}},
                       'required': ['filepath', 'content']}}},
]


@dataclasses.dataclass(frozen=True)
class SgLimits:
    max_tool_calls: int = 8
    max_new_tokens: int = 4096
    wall_seconds: float = 300.0
    command_timeout: float = 120.0
    observation_tokens: int = 1536
    max_model_len: int = 32768
    temperature: float = 1.0
    top_p: float = 1.0
    thinking: bool = False
    raw_output_chars: int = 200_000


SG_SYSTEM = """You are an expert autonomous software engineer. Resolve the issue in the repository at /testbed with a fast, minimal and precise fix to the source code.

## Workflow
1. Find the target code: take file names, functions, classes and error messages from the issue. If no path is given, search for the most specific identifier with `git grep -n "text" -- '*.py' | head -20`. Read only the relevant lines.
2. Edit the source files directly with `edit_file` or `write_file`. Keep error strings, exception types and API signatures exactly as the issue specifies.
3. Check the fix with one targeted test or a short reproduction script, for example `python -m pytest tests/test_x.py -k name -x -q`. Never run the full test suite. Existing tests may be broken; do not repair them.
4. Finish: when your check passes, reply with one line `DONE: <what you changed>` and no tool call. Your working tree is graded as it is when you stop.

## Rules
- Never modify, create or delete test files (`test_*.py`, `*_test.py`, `conftest.py`, anything under `tests/`) or test configuration; such changes are discarded before grading.
- Stay inside /testbed. All dependencies are installed and there is no network access.
- Do not refactor or reformat unrelated code. Every task needs a concrete source edit.

## Budget: {calls} tool calls, {tokens} generated tokens, {seconds} seconds
When any of these runs out, the working tree is graded as it is, so an edit made in time always counts. Edit a source file by your {edit_by}th tool call at the latest."""

SG_USER = """<issue>
{issue}
</issue>

The repository is checked out at /testbed at the commit where this issue was reported. Resolve the issue by editing the source code."""


SG_HINT = 'The reference fix modifies /testbed/{path}.'  # D35 arm B only: one sentence, the file and nothing else


def sg_user_message(issue: str, hint: str | None = None) -> str:
    """The first user message. Without a hint it is exactly G10's; with one (a repository-relative path) it gains one
    sentence naming the file the reference fix modifies."""
    message = SG_USER.format(issue=issue)
    return message if hint is None else message + '\n\n' + SG_HINT.format(path=hint)


def sg_system_prompt(limits: SgLimits) -> str:
    return SG_SYSTEM.format(calls=limits.max_tool_calls, tokens=limits.max_new_tokens, seconds=int(limits.wall_seconds),
                            edit_by=max(1, limits.max_tool_calls // 2 + 1))


def sg_ok(**fields) -> str:
    return json.dumps({'status': 'ok', **fields}, ensure_ascii=False)


def sg_error(kind: str, message: str) -> str:
    return json.dumps({'status': 'error', 'error_type': kind, 'error_message': message}, ensure_ascii=False)


def sg_replace(content: str, old: str, new: str, path: str) -> str:
    """swegemma's edit rule: adk_eval_core's tiered matcher when installed, else exact unique match."""
    if not old:
        raise ValueError('old_string cannot be empty.')
    try:
        from adk_eval_core.editing import apply_replacement as core_replace
    except ImportError:
        core_replace = None
    if core_replace is not None:
        result = core_replace(content, old, new, allow_multiple=False)
        if result.error_message:
            if result.occurrences > 1:
                raise ValueError(f'Target string occurs {result.occurrences} times in {path}. '
                                 'Please provide more surrounding context.')
            raise ValueError(result.error_message)
        return result.new_content
    count = content.count(old)
    if count != 1:
        raise ValueError(f'Target string occurs {count} times in {path}.' + (
            ' Please provide more surrounding context.' if count else ''))
    return content.replace(old, new, 1)


class SgTools:
    """Executes tool calls in one sandbox; every call returns the JSON text the model sees (before truncation)."""

    def __init__(self, sandbox, limits: SgLimits, deadline: float):
        self.box, self.limits, self.deadline = sandbox, limits, deadline

    def call(self, name: str, args: dict) -> str:
        handler = getattr(self, f'tool_{name}', None) if name in {t['function']['name'] for t in SG_TOOLS} else None
        if handler is None:
            return sg_error('UnknownTool', f'No tool named {name!r}. Tools: run_command, read_file, edit_file, '
                                           'write_file.')
        try:
            return handler(**args)
        except TypeError as error:
            return sg_error('InvalidArguments', str(error))

    def tool_run_command(self, command: str) -> str:
        timeout = max(5.0, min(self.limits.command_timeout, self.deadline - time.monotonic()))
        result = self.box.run(str(command), timeout=timeout)
        if result['timed_out']:
            return sg_error('TimeoutExceeded', f'Command timed out after {int(timeout)} seconds')
        cap = 100_000  # characters per stream before JSON; the model sees at most observation_tokens anyway
        fields = {'exit_code': result['exit_code'], 'stdout': result['stdout'][:cap], 'stderr': result['stderr'][:cap]}
        if len(result['stdout']) > cap or len(result['stderr']) > cap:
            fields['output_chars'] = [len(result['stdout']), len(result['stderr'])]
        if result['exit_code'] != 0:
            return json.dumps({'status': 'error', 'error_type': 'CommandError', **fields}, ensure_ascii=False)
        return sg_ok(**fields)

    def tool_read_file(self, filepath: str, start_line=None, end_line=None) -> str:
        try:
            path = self.box.resolve(str(filepath))
            if not path.is_file():  # also refuses FIFOs, which would block this thread
                raise FileNotFoundError(f"File '{filepath}' not found in workspace.")
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
            start = max(1, int(start_line)) if start_line not in (None, '') else 1
            end = min(len(lines), int(end_line)) if end_line not in (None, '') else len(lines)
            if lines and start > end:
                return sg_error('ValueError', f'start_line ({start}) cannot be greater than end_line ({end})')
            truncated = end - start + 1 > 150
            end = start + 149 if truncated else end
            snippet = '\n'.join(lines[start - 1:end])
            if len(snippet) > 10_000:
                snippet, truncated = snippet[:10_000], True
            return sg_ok(filepath=filepath, content=snippet, start_line=start, end_line=end, total_lines=len(lines),
                         is_truncated=truncated)
        except (OSError, ValueError) as error:
            return sg_error('FileReadError', str(error))

    def tool_edit_file(self, filepath: str, old_string: str, new_string: str, allow_multiple=False) -> str:
        try:
            path = self.box.resolve(str(filepath))
            if not path.is_file():
                raise FileNotFoundError(f"File '{filepath}' not found in workspace.")
            content = path.read_text(encoding='utf-8', errors='replace')
            if not content:
                raise ValueError(f"File '{filepath}' is empty. Use write_file to populate it.")
            updated = sg_replace(content, str(old_string), str(new_string), str(filepath))
            path.write_text(updated, encoding='utf-8')
            return sg_ok(filepath=filepath, message='edit applied')
        except (OSError, ValueError) as error:
            return sg_error('FileEditError', str(error))

    def tool_write_file(self, filepath: str, content: str) -> str:
        try:
            path = self.box.resolve(str(filepath))
            if path.exists() and not path.is_file():
                raise IsADirectoryError(f"'{filepath}' exists and is not a regular file.")
            missing = [p for p in reversed(path.parents) if p != self.box.workdir and
                       str(p).startswith(str(self.box.workdir)) and not p.exists()]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content), encoding='utf-8')
            for created in missing + [path]:  # new directories and the file belong to the agent's user
                self.box.chown(created)
            return sg_ok(filepath=filepath, size=len(str(content)))
        except (OSError, ValueError) as error:
            return sg_error('FileWriteError', str(error))


class SgTruncator:
    """Cuts a tool output to at most `limit` tokens, keeping the first 60% and the last 40% of the token budget."""

    def __init__(self, tokenizer, limit: int):
        self.tok, self.limit, self.lock = tokenizer, limit, threading.Lock()

    def __call__(self, text: str) -> tuple:
        with self.lock:
            ids = self.tok.encode(text, add_special_tokens=False)
            if len(ids) <= self.limit:
                return text, {'tokens': len(ids), 'truncated': False}
            head, tail = int(self.limit * 0.6), self.limit - int(self.limit * 0.6)
            cut = len(ids) - head - tail
            shown = (self.tok.decode(ids[:head]) + f'\n[... {cut} tokens truncated ...]\n'
                     + self.tok.decode(ids[-tail:]))
        return shown, {'tokens': len(ids), 'truncated': True, 'cut_tokens': cut}


def sg_parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    parsed = json.loads(raw or '{}')
    if not isinstance(parsed, dict):
        raise ValueError('arguments are not a JSON object')
    return parsed


def sg_history_calls(tool_calls: list) -> tuple:
    """(tool calls for the next request, number repaired). vLLM json-decodes every history call's arguments before it
    renders the template, so arguments that are not a JSON object are sent back as {"raw_arguments": text}."""
    out, repaired = [], 0
    for call in tool_calls:
        function = dict(call.get('function') or {})
        try:
            sg_parse_arguments(function.get('arguments'))
        except ValueError:
            function['arguments'] = json.dumps({'raw_arguments': str(function.get('arguments'))[:4000]})
            repaired += 1
        out.append({**call, 'function': function})
    return out, repaired


def sg_final_diff(sandbox) -> tuple:
    """(full diff, graded diff, dropped protected paths) of the working tree against the base commit."""
    result = sandbox.run('git add -A && git diff --cached --binary HEAD', timeout=120)
    if result['timed_out'] or result['exit_code'] != 0:  # an infrastructure failure, never an empty model patch
        raise RuntimeError(f"final diff failed (exit {result['exit_code']}): {result['stderr'][-300:]}")
    full = result['stdout']
    kept, dropped = sg_filter_patch(full)
    return full, kept, dropped


def sg_rollout(issue: str, sandbox, client, limits: SgLimits, seed: int, policy: dict, truncate,
               hint: str | None = None) -> dict:
    """One trajectory. client.chat(messages, tools, max_tokens, seed) returns {'message', 'prompt_token_ids',
    'token_ids', 'logprobs', 'finish_reason'} or raises; a raised error ends the run as an infrastructure stop."""
    started = time.monotonic()
    deadline = started + limits.wall_seconds
    tools = SgTools(sandbox, limits, deadline)
    messages = [{'role': 'system', 'content': sg_system_prompt(limits)},
                {'role': 'user', 'content': sg_user_message(issue, hint)}]
    turns, calls, new_tokens, stop, infra = [], 0, 0, None, ''
    model_seconds = tool_seconds = 0.0
    while stop is None:
        budget = limits.max_new_tokens - new_tokens
        if calls >= limits.max_tool_calls:
            stop = 'max_tool_calls'
            break
        if budget <= 0:
            stop = 'max_new_tokens'
            break
        if time.monotonic() >= deadline:
            stop = 'wall_time'
            break
        t0 = time.monotonic()
        try:
            reply = client.chat(messages, SG_TOOLS, max_tokens=budget, seed=seed * 1000 + len(turns))
        except Exception as error:  # server or transport failure: an infrastructure stop, never a model failure
            text = repr(error)
            stop = 'context_limit' if 'maximum context length' in text or 'max_model_len' in text else 'infra_error'
            infra = text[:500]
            break
        model_seconds += time.monotonic() - t0
        message = reply['message']
        tool_calls = message.get('tool_calls') or []
        turn = {'index': len(turns), 'prompt_token_ids': reply['prompt_token_ids'], 'token_ids': reply['token_ids'],
                'logprobs': reply.get('logprobs'), 'finish_reason': reply['finish_reason'],
                'content': message.get('content') or '', 'tool_calls': tool_calls, 'observations': [],
                'generate_seconds': round(time.monotonic() - t0, 2), 'policy': policy['name']}
        turns.append(turn)
        new_tokens += len(reply['token_ids'] or [])
        history_calls, turn['repaired_arguments'] = sg_history_calls(tool_calls)
        messages.append({'role': 'assistant', 'content': message.get('content') or '',
                         **({'tool_calls': history_calls} if tool_calls else {})})
        if reply['finish_reason'] == 'length':
            stop = 'max_new_tokens'
            break
        if not tool_calls:
            stop = 'model_stop'
            break
        if time.monotonic() >= deadline:
            stop = 'wall_time'
            turn['executed'] = False
            break
        for call in tool_calls:
            name = call.get('function', {}).get('name', '')
            t1 = time.monotonic()
            if calls >= limits.max_tool_calls:
                raw = sg_error('BudgetExhausted', 'Tool-call budget exhausted; this call was not executed.')
            else:
                calls += 1
                try:
                    raw = tools.call(name, sg_parse_arguments(call.get('function', {}).get('arguments')))
                except ValueError as error:  # json.JSONDecodeError included
                    raw = sg_error('InvalidArguments', f'arguments are not valid JSON: {error}')
            shown, info = truncate(raw)
            tool_seconds += time.monotonic() - t1
            turn['observations'].append({'name': name, 'raw': raw[:limits.raw_output_chars], 'raw_chars': len(raw),
                                         'shown': shown, **info, 'seconds': round(time.monotonic() - t1, 2)})
            messages.append({'role': 'tool', 'tool_call_id': call.get('id', ''), 'name': name, 'content': shown})
    stop_reason = stop
    try:
        full, graded, dropped = sg_final_diff(sandbox)
    except RuntimeError as error:  # the run keeps its turns; it is excluded as an infrastructure stop
        full, graded, dropped, stop = '', '', [], 'infra_error'
        infra = (f'{infra} ' if infra else '') + str(error)[:400]
    sandbox.kill_all()  # processes the agent left in the background
    return {'stop': stop, 'stop_before_diff': stop_reason, 'infra_error': infra, 'turns': turns, 'tool_calls': calls, 'new_tokens': new_tokens,
            'seed': seed, 'policy': policy, 'limits': dataclasses.asdict(limits), 'hint': hint,
            'user_sha256': hashlib.sha256(messages[1]['content'].encode()).hexdigest(),
            'wall_seconds': round(time.monotonic() - started, 2), 'model_seconds': round(model_seconds, 2),
            'tool_seconds': round(tool_seconds, 2), 'diff_full': full, 'diff': graded, 'dropped_paths': dropped,
            'max_turn_tokens': max((len(t['prompt_token_ids'] or []) + len(t['token_ids'] or []) for t in turns),
                                   default=0)}


class SgVllmClient:
    """client.chat on an RlServer (posttraining/cells/grpo_gpu.py): native tool calling, thinking per limits, the
    rendered prompt ids and generated ids returned by vLLM (return_token_ids), sampled-token log-probabilities."""

    def __init__(self, server, model: str, limits: SgLimits):
        self.server, self.model, self.limits = server, model, limits

    def chat(self, messages, tools, max_tokens, seed):
        import urllib.error
        try:
            body = self.server.post('/chat/completions', {
                'model': self.model, 'messages': messages, 'tools': tools, 'tool_choice': 'auto',
                'temperature': self.limits.temperature, 'top_p': self.limits.top_p, 'max_tokens': int(max_tokens),
                'seed': int(seed), 'logprobs': True, 'return_token_ids': True,
                'chat_template_kwargs': {'enable_thinking': self.limits.thinking}}, timeout=900)
        except urllib.error.HTTPError as error:  # keep vLLM's message (e.g. the context-length check)
            detail = error.read().decode('utf-8', errors='replace')[:800]
            raise RuntimeError(f'HTTP {error.code}: {detail}') from None
        if not isinstance(body, dict) or 'choices' not in body:
            raise RuntimeError(f'unexpected response: {str(body)[:300]}')
        choice = body['choices'][0]
        logprobs = [t['logprob'] for t in ((choice.get('logprobs') or {}).get('content') or [])]
        return {'message': choice['message'], 'prompt_token_ids': body.get('prompt_token_ids'),
                'token_ids': choice.get('token_ids'), 'logprobs': logprobs, 'finish_reason': choice['finish_reason']}
