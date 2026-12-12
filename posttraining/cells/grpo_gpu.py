# GPU-side helpers for the GRPO line's notebooks (G5, D27, R01, R02, D28; posttraining/README.md): vLLM through the
# scorer's VllmServer with adapters loaded and unloaded at runtime, single-turn sampling and outcome classification,
# the bf16 E4B LoRA trainer with G2's chunked loss (final_logit_softcapping included), adapters saved in the key layout
# vLLM loaded in G1, and concurrent grading on the dev evaluation path. The notebook builder puts this after
# scripts/oracle_hint.py, posttraining/cells/st_task.py and the controls cell (make_control_evaluator); DATA_DIR comes
# from the setup cell.
import concurrent.futures
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

RL_PROMPT_LIMIT = 12288  # T16 / D28 prompt cap in E4B tokens (ST_PROMPT_TOKEN_LIMIT)
RL_SAMPLING = {'thinking': True, 'max_tokens': 8192}  # G6's choice, as in every stage config; the builder writes the config's value here
RL_MAX_MODEL_LEN = RL_PROMPT_LIMIT + RL_SAMPLING['max_tokens']
RL_TRAIN_GRADE_TIMEOUT = 180  # verification seconds for training rewards (D27, R02); ENV-06's slowest reference: 114 s
RL_RANK = RL_ALPHA = 16  # scale 1.0; Gluzdov's kit warns that scale 2.0 repeated commands
RL_TEXT_PROJ = r'^(?!.*(vision|audio)).*layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$'
RL_ADAPTER_KEY = re.compile(r'layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_([AB])\.weight$')


def rl_model_path(model_name):
    # The attached model's directory; the mount path differs between attach methods (G1).
    path = Path(f'/kaggle/input/models/google/gemma-4/other/{model_name}/2')
    if path.is_dir():
        return path
    found = sorted(p for p in Path('/kaggle/input').glob(f'**/{model_name}/2') if p.is_dir())
    assert found, f'attach the model input {model_name} V2'
    return found[0]


class RlServer:
    # vLLM through adk_submission.VllmServer. VllmServer adds --enable-lora only when an adapter is mounted at start,
    # so the LoRA flags go through extra_args and every adapter is loaded at runtime (/v1/load_lora_adapter).

    def __init__(self, model_path, memory, max_loras=2, max_model_len=None, sleep_mode=False):
        # sleep_mode: vLLM's sleep endpoints (dev mode), so a training step can use the GPU memory vLLM holds.
        from adk_submission import VllmConfig, VllmServer
        os.environ['VLLM_ALLOW_RUNTIME_LORA_UPDATING'] = 'True'
        if sleep_mode:
            os.environ['VLLM_SERVER_DEV_MODE'] = '1'
        self.config = VllmConfig(
            model=str(model_path), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
            max_model_len=max_model_len or RL_MAX_MODEL_LEN, dtype='bfloat16', gpu_memory_utilization=memory,
            enable_auto_tool_choice=True, enable_lora=False, scheduler_reserve_full_isl=False, tensor_parallel_size=4,
            startup_timeout=60 * 20,
            extra_args=['--enable-lora', '--max-loras', str(max_loras), '--max-lora-rank', str(RL_RANK)]
            + (['--enable-sleep-mode'] if sleep_mode else []))
        self.server = VllmServer(self.config)
        if sleep_mode:  # vLLM's sleep-mode allocator rejects expandable segments; the trainer process keeps them
            build_env = self.server.build_env

            def env_without_expandable_segments():
                env = build_env()
                env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
                return env

            self.server.build_env = env_without_expandable_segments
        self.base_url = self.base_model = None

    def start(self):
        self.server.start()
        self.base_url = self.server.base_url
        self.base_model = self.models()[0]
        return self

    def _root_post(self, path):
        # POST to a server endpoint outside /v1 (the sleep endpoints); returns seconds taken.
        started = time.monotonic()
        root = self.base_url[:-len('/v1')] if self.base_url.endswith('/v1') else self.base_url
        with urllib.request.urlopen(urllib.request.Request(root + path, data=b'', method='POST'), timeout=900):
            pass
        return round(time.monotonic() - started, 2)

    def sleep(self):
        # Level 1: weights offloaded to CPU memory, KV cache dropped. Needs sleep_mode. Seconds taken.
        return self._root_post('/sleep?level=1')

    def wake(self):
        # Reverses sleep(); call torch.cuda.empty_cache() in the trainer first so vLLM can allocate again.
        return self._root_post('/wake_up')

    def stop(self):
        # VllmServer.stop signals the API server process only; kill engine or worker processes that outlive it, since
        # they would keep their GPU memory (matters when the server is restarted in the same session).
        survivors = self._children()
        self.server.stop()
        if survivors:
            import psutil
            for child in survivors:
                try:
                    child.kill()
                except psutil.NoSuchProcess:  # exited with its parent
                    continue

    def _children(self):
        process = getattr(self.server, 'process', None)
        if process is None or process.poll() is not None:
            return []
        try:
            import psutil
        except ImportError:
            return []
        try:
            return psutil.Process(process.pid).children(recursive=True)
        except psutil.Error:
            return []

    def post(self, path, payload, timeout=900):
        request = urllib.request.Request(f'{self.base_url}{path}', data=json.dumps(payload).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode('utf-8', errors='replace')
        return json.loads(body) if body.lstrip().startswith('{') else body

    def models(self):
        with urllib.request.urlopen(f'{self.base_url}/models', timeout=60) as response:
            return [m['id'] for m in json.loads(response.read())['data']]

    def load(self, name, path):
        # Seconds to load an adapter under a new name (reusing a name may serve vLLM's cached copy).
        started = time.monotonic()
        self.post('/load_lora_adapter', {'lora_name': name, 'lora_path': str(path)})
        return round(time.monotonic() - started, 2)

    def unload(self, name):
        self.post('/unload_lora_adapter', {'lora_name': name})

    def chat(self, prompt, model=None, max_tokens=None, temperature=1.0, thinking=None):
        # One sample: final answer (reasoning stripped by the gemma4 parser), finish reason and token counts.
        # max_tokens and thinking default to RL_SAMPLING.
        body = self.post('/chat/completions', {
            'model': model or self.base_model, 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': temperature, 'top_p': 1.0, 'max_tokens': max_tokens or RL_SAMPLING['max_tokens'],
            'logprobs': True,
            'chat_template_kwargs': {'enable_thinking': RL_SAMPLING['thinking'] if thinking is None else thinking}})
        choice, usage = body['choices'][0], body.get('usage') or {}
        message = choice['message']
        token_logprobs = [t['logprob'] for t in ((choice.get('logprobs') or {}).get('content') or [])]
        return {'content': message.get('content') or '', 'finish_reason': choice.get('finish_reason'),
                'reasoning_chars': len(message.get('reasoning_content') or message.get('reasoning') or ''),
                'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
                'mean_logprob': sum(token_logprobs) / len(token_logprobs) if token_logprobs else None}

    def chat_n(self, prompt, n, model=None, max_tokens=None, temperature=1.0, token_ids=True, thinking=None):
        # n samples of one prompt in one request (the prompt is prefilled once). With token_ids, vLLM's
        # return_token_ids adds the prompt's and each sample's token ids (G5: available), which R01/R02 train on
        # (thinking included when on). max_tokens and thinking default to RL_SAMPLING.
        payload = {'model': model or self.base_model, 'messages': [{'role': 'user', 'content': prompt}], 'n': n,
                   'temperature': temperature, 'top_p': 1.0, 'max_tokens': max_tokens or RL_SAMPLING['max_tokens'],
                   'chat_template_kwargs': {'enable_thinking': RL_SAMPLING['thinking'] if thinking is None
                                            else thinking}}
        if token_ids:
            payload['return_token_ids'] = True
        body = self.post('/chat/completions', payload, timeout=1800)
        out = []
        for choice in body['choices']:
            message = choice['message']
            out.append({'content': message.get('content') or '', 'finish_reason': choice.get('finish_reason'),
                        'reasoning_chars': len(message.get('reasoning_content') or message.get('reasoning') or ''),
                        'token_ids': choice.get('token_ids')})
        return {'prompt_token_ids': body.get('prompt_token_ids'), 'samples': out,
                'completion_tokens': (body.get('usage') or {}).get('completion_tokens')}

    def top20(self, model, prompt='Complete this Python expression with the numeric result only: len([1, 2, 3]) ='):
        # First-token top-20 log probabilities at temperature 0, thinking off (G1's probe).
        body = self.post('/chat/completions', {
            'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 42,
            'max_tokens': 8, 'logprobs': True, 'top_logprobs': 20, 'chat_template_kwargs': {'enable_thinking': False}})
        return {t['token']: t['logprob'] for t in body['choices'][0]['logprobs']['content'][0]['top_logprobs']}


def rl_effect(ref, other):
    # G1's effect size between two top-20 maps: the largest shift of a shared token, or a lower bound on the drop of
    # a reference token that left the other's top 20.
    common = ref.keys() & other.keys()
    aligned = max((abs(ref[t] - other[t]) for t in common), default=0.0)
    cutoff = min(other.values()) if other else 0.0
    dropped = max((max(0.0, ref[t] - cutoff) for t in ref.keys() - other.keys()), default=0.0)
    return max(aligned, dropped)


def rl_context(task, snapshots_dir):
    # (context, prompt) for a task whose patch is its source-only reference: the workspace is rebuilt as swegemma
    # does and the round-trip must pass.
    from swegemma.deduplication import reconstruct_snapshot, resolve_task_snapshot_paths
    snapshot, base_snapshot, patch_path = resolve_task_snapshot_paths(snapshots_dir, task.instance_id, task.repo)
    workdir = Path(tempfile.mkdtemp(prefix='rl_ws_'))
    try:
        assert reconstruct_snapshot(base_snapshot or snapshot, patch_path, workdir), task.instance_id

        def read_base(path, root=workdir):
            direct = root / path
            if direct.is_file():
                return direct.read_bytes().decode('utf-8', errors='replace')
            nested = [p for p in root.glob(f'*/{path}') if p.is_file()]
            return nested[0].read_bytes().decode('utf-8', errors='replace') if len(nested) == 1 else None

        result = st_roundtrip(task.patch or '', read_base)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    assert result['ok'], f"{task.instance_id}: {result['reason']}"
    return result['context'], st_prompt(task.problem_statement, result['context'])


def rl_classify(sample, context):
    # (outcome, patch): 'truncated' when the reply hit max_tokens (never parsed), 'parse_fail', 'apply_fail',
    # 'no_change', or 'applied' with the source patch to grade. Only 'applied' can earn reward 1.
    if sample['finish_reason'] == 'length':
        return 'truncated', ''
    try:
        edits = st_parse_edits(sample['content'], {e['file'] for e in context})
    except ValueError:
        return 'parse_fail', ''
    try:
        after = st_apply_edits(edits, context)
    except ValueError:
        return 'apply_fail', ''
    if not after:
        return 'no_change', ''
    return 'applied', st_patch({e['file']: e['base'] for e in context}, after)


def rl_synthetic_adapter(model_path, out_dir, seed, model_name):
    # An untrained rank-16 adapter on every language-model projection (G1's method); B ~ N(0, 1) changes outputs.
    import torch
    from safetensors import safe_open
    pattern = re.compile(r'^model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.'
                         r'(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight_shape$')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    tensors, kinds = {}, set()
    for shard in sorted(Path(model_path).glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as source:
            for name in sorted(source.keys()):
                match = pattern.match(name)
                if not match:
                    continue
                out_features, in_features = source.get_tensor(name).tolist()
                prefix = 'base_model.model.' + name.removesuffix('.weight_shape')
                tensors[prefix + '.lora_A.weight'] = (torch.randn(RL_RANK, in_features, generator=generator)
                                                      * 0.02).to(torch.bfloat16)
                tensors[prefix + '.lora_B.weight'] = torch.randn(out_features, RL_RANK,
                                                                 generator=generator).to(torch.bfloat16)
                kinds.add(match.group(3))
    assert tensors, 'no language-model projection shapes in the model safetensors'
    return rl_write_adapter(tensors, kinds, out_dir, model_name)


def rl_write_adapter(tensors, kinds, out_dir, model_name):
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    save_file(tensors, str(out_dir / 'adapter_model.safetensors'))
    (out_dir / 'adapter_config.json').write_text(json.dumps({
        'base_model_name_or_path': f'google/{model_name}', 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
        'r': RL_RANK, 'lora_alpha': RL_ALPHA, 'lora_dropout': 0.0, 'bias': 'none', 'inference_mode': True,
        'target_modules': sorted(kinds), 'fan_in_fan_out': False, 'modules_to_save': None}, indent=2) + '\n')
    return out_dir


def rl_adapter_state(peft_state):
    # PEFT state dict -> the key layout vLLM loaded in G1 (G2's renaming), bf16 on CPU.
    import torch
    state = {}
    for key, value in peft_state.items():
        m = RL_ADAPTER_KEY.search(key)
        assert m, key
        state[f'base_model.model.model.language_model.layers.{m[1]}.{m[2]}.{m[3]}.lora_{m[4]}.weight'] = (
            value.detach().to(torch.bfloat16).cpu().contiguous())
    return state


def rl_save_adapter(model, out_dir, model_name):
    from peft import get_peft_model_state_dict
    state = rl_adapter_state(get_peft_model_state_dict(model))
    return rl_write_adapter(state, {k.split('.')[-3] for k in state}, out_dir, model_name)


def rl_gpu_memory():
    # Per-GPU free, allocated and peak-allocated GiB of this process (G6 records it, also when an item fails).
    import torch
    gib = lambda b: round(b / 2 ** 30, 2)  # noqa: E731
    return [{'free': gib(torch.cuda.mem_get_info(i)[0]), 'allocated': gib(torch.cuda.memory_allocated(i)),
             'peak': gib(torch.cuda.max_memory_allocated(i))} for i in range(torch.cuda.device_count())]


def rl_load_trainer(model_path, max_memory):
    # (peft model, nll function) for the decompressed bf16 E4B with LoRA on the text projections (G2's loading).
    # nll(ids, start) sums the NLL of ids[start:] given ids[:start] and the earlier targets, chunked like G2.
    # G2 trained 16k-token sequences with about 19 GiB per GPU. G6 trained while vLLM slept (RlServer.sleep, about
    # 12 GiB free per GPU after loading) but in eval mode; G7 passed in training mode (20,480 tokens), and R02 trains
    # while vLLM sleeps.
    import peft.import_utils
    import peft.tuners.lora.torchao
    import torch
    import torch.nn.functional as F
    import transformers
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    peft.import_utils.is_torchao_available = lambda: False  # PEFT 0.19 vs Kaggle's torchao 0.10 (G2 Version 32)
    peft.tuners.lora.torchao.is_torchao_available = lambda: False
    kwargs = {'torch_dtype': torch.bfloat16, 'device_map': 'auto', 'max_memory': max_memory,
              'quantization_config': transformers.CompressedTensorsConfig(run_compressed=False)}
    model, errors = None, []
    for name in ('AutoModelForImageTextToText', 'AutoModelForCausalLM'):
        try:
            model = getattr(transformers, name).from_pretrained(model_path, **kwargs)
            break
        except (OSError, ValueError, TypeError) as error:
            errors.append(f'{name}: {error!r}'[:600])
    assert model is not None, errors
    model = get_peft_model(model, LoraConfig(r=RL_RANK, lora_alpha=RL_ALPHA, lora_dropout=0.0, bias='none',
                                             task_type='CAUSAL_LM', target_modules=RL_TEXT_PROJ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    # from_pretrained returns eval mode, where HF skips checkpointing: G5's and G6's co-location items never called
    # train() (G2, R01 and R02 do) and kept every layer's activations (16,384 tokens: 12 GiB on one GPU, OOM).
    model.train()
    hf = model.base_model.model
    # gradient_checkpointing_enable also hooks the input embeddings to require grad, which only reentrant
    # checkpointing needs; the hooks keep an unused graph (about 2 GiB at 20k tokens). Non-reentrant checkpointing
    # gives the LoRA weights the same gradients without them (checked locally before G7).
    if getattr(hf, '_require_grads_hooks', None) or hasattr(hf, '_require_grads_hook'):
        hf.disable_input_require_grads()
    softcap = getattr(getattr(hf.config, 'text_config', hf.config), 'final_logit_softcapping', None)
    lm_head = hf.get_output_embeddings()
    first_device = next(model.parameters()).device

    def chunk_nll(h, targets):
        logits = lm_head(h)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits.float(), targets, reduction='sum')

    def nll(ids, start, chunk=1024):
        hidden = hf.model(input_ids=torch.tensor([ids], device=first_device), use_cache=False).last_hidden_state[0]
        total = 0.0
        for i in range(start, len(ids), chunk):
            end = min(i + chunk, len(ids))
            pos = torch.arange(i - 1, end - 1, device=hidden.device)
            tgt = torch.tensor(ids[i:end], device=lm_head.weight.device)
            total = total + checkpoint(chunk_nll, hidden[pos].to(lm_head.weight.device), tgt, use_reentrant=False)
        return total

    def per_token(ids, start, chunk=1024):
        # Per-token log-probabilities of ids[start:] without gradients (the KL probe; wrap in disable_adapter() for
        # the base model).
        with torch.no_grad():
            hidden = hf.model(input_ids=torch.tensor([ids], device=first_device), use_cache=False).last_hidden_state[0]
            out = []
            for i in range(start, len(ids), chunk):
                end = min(i + chunk, len(ids))
                logits = lm_head(hidden[torch.arange(i - 1, end - 1, device=hidden.device)].to(lm_head.weight.device))
                if softcap:
                    logits = torch.tanh(logits / softcap) * softcap
                tgt = torch.tensor(ids[i:end], device=lm_head.weight.device)
                out += (-F.cross_entropy(logits.float(), tgt, reduction='none')).tolist()
        return out

    nll.per_token = per_token
    return model, nll


def rl_set_timeout(evaluator, seconds):
    # Override a swegemma Evaluator's test-run timeout. verify_task reads EvalConfig.harness (a frozen HarnessLimits);
    # the flat field is set too, since dataclasses.replace on the config (ood45_setup's per-repo copy) rebuilds harness
    # from it.
    import dataclasses
    harness = evaluator.config.harness
    object.__setattr__(evaluator.config, 'harness', dataclasses.replace(harness, verification_timeout_seconds=seconds))
    object.__setattr__(evaluator.config, 'verification_timeout_seconds', seconds)
    return evaluator


def rl_grade(jobs, parallel, out_dir, factory=None, timeout=None):
    # Grade (task, mode) jobs on the dev evaluation path, up to `parallel` at once; mode 'reference_patch' grades
    # task.patch, 'empty_patch' grades nothing. factory(mode, results_dir) builds the evaluator (default
    # make_control_evaluator; OOD-45 wraps it per repository). timeout overrides the test-run timeout (default: the
    # dev path's VERIFICATION_TIMEOUT_SECONDS; training rewards use RL_TRAIN_GRADE_TIMEOUT so one hanging test does not
    # hold a step for 300 s, as rich_4006's empty patch did in G5). Rows in job order; an evaluator error is a row.
    import asyncio
    factory = factory or make_control_evaluator

    async def one(index, task, mode, gate):
        async with gate:
            started = time.monotonic()
            try:
                evaluator = factory(mode, Path(out_dir) / f'{index:04d}')
                if timeout:
                    rl_set_timeout(evaluator, timeout)
                result = await evaluator.evaluate_task(task=task, task_index=index + 1, total_tasks=len(jobs))
                return {'id': task.instance_id, 'mode': mode, 'resolved': bool(result.resolved),
                        'error': (result.error or '')[:300], 'wall_seconds': round(time.monotonic() - started, 1)}
            except Exception as error:  # one failed grading is a recorded zero, not a crashed batch
                return {'id': task.instance_id, 'mode': mode, 'resolved': False, 'error': repr(error)[:300],
                        'wall_seconds': round(time.monotonic() - started, 1)}

    async def run():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=32))
        gate = asyncio.Semaphore(parallel)
        return await asyncio.gather(*(one(i, task, mode, gate) for i, (task, mode) in enumerate(jobs)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:  # Jupyter already runs an event loop
        return pool.submit(lambda: asyncio.run(run())).result()
