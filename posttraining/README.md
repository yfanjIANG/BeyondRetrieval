# Post-training follow-up: single-turn patch writing

This follow-up came after the paper and is not part of it. On the tasks 31B solves, the paper finds that E4B edits a file of 31B's passing patch in 89% of runs, yet 12 of its 20 first-run failures miss lines 31B changed. Here we train E4B on that step alone, writing the patch once the location is given, and ask whether its pass rate rises on repositories it never saw. We compare three methods: supervised fine-tuning on 31B's trajectories, rejection-sampling fine-tuning on E4B's own passing samples, and GRPO with an execution reward. None of them raised the pass rate: SFT on 31B's trajectories lowered it, and RFT and GRPO made no detectable difference. A second step was to train inside the multi-turn agent on SWE-Gym tasks. Two probes ended it before any training run ([below](#multi-turn-probes-on-swe-gym-g10-d35)).

## Task

- **Prompt.** The issue, plus the base-commit code of every source file the reference fix changes. A file up to 400 lines is shown whole. Longer files show their import header and each enclosing `def` or `class` found by [`scripts/oracle_hint.py`](../scripts/oracle_hint.py).
- **Answer.** SEARCH/REPLACE blocks. Each SEARCH text must match whole lines exactly once. The edits are turned into a git diff and graded by the task's hidden tests on the development evaluation path. The test timeout is 180 s for training rewards (D27, R02) and the path's default 300 s for the OOD-45 evaluations (D28, D30). The reward is 1 if the tests pass and 0 otherwise.
- **Sampling.** Thinking is on and the temperature is 1.0 everywhere. The output limit is 8,192 tokens, except in the KL probe (1,024).
- **Not submittable.** The prompt uses the location of the reference fix, so this format can't be submitted. It isolates patch writing from search.

## Data

- **T16.** 102 public tasks that pass the grading controls and a round trip through the SEARCH/REPLACE format, need no new file and fit in 12,288 prompt tokens. They are split by the SHA-1 of the instance id into 86 training and 16 held-out tasks, frozen before any sampling ([`configs/t16.json`](configs/t16.json)).
- **D27 (base sampling).** Base E4B answers every T16 task 8 times. Training tasks average a pass rate of 0.278. The 31 training tasks with 0 < p̂ < 1 (FastAPI 16, rich 10, requests 5) form the GRPO pool. The other 55 always or never pass, so their samples carry no group signal.
- **Evaluation.** OOD-45, the paper's development set: fixes from 16 repositories that no training task comes from. 43 of its 44 tasks pass the round trip (`cachetools_424` does not), leaving 15 repositories. Each arm answers each task 8 times.

## Methods

All three methods train a LoRA adapter (rank 16, alpha 16) on the attention and MLP projections (q, k, v, o, gate, up, down) of E4B. The trainer decompresses the QAT w4a16 checkpoint to bf16.

| Arm | Training data | Recipe |
| --- | --- | --- |
| SFT-31B (A24) | 31B's multi-turn agent trajectories from a public kit | Cross-entropy on assistant tokens, AdamW at lr 1e-4 ([`g2_lib.py`](g2_lib.py)). The 60-minute budget stopped it after 36 optimizer steps of 4 sequences, 144 of the 475 planned sequences. Held-out loss fell from 0.667 to 0.568 ([log](results/a24_g2_log.txt)). |
| RFT (R01) | 66 passing D27 samples from 42 training tasks, at most 2 distinct patches per task | The same loss on response tokens, trained on the exact tokens vLLM generated. lr 1e-4 with warmup, then linear decay to 10%. 2 epochs, 34 steps. |
| GRPO (R02) | On-policy samples from the 31-task pool | See below. |

**GRPO.** Each step works as follows:
1. Draw 8 pool tasks and take 8 samples of each from the current adapter.
2. Compute each sample's advantage as its reward minus the group mean, with no division by the group's standard deviation (as in Dr. GRPO).
3. Drop groups whose 8 rewards are all equal. If fewer than 4 groups remain, draw 8 more tasks once (DAPO's dynamic sampling).
4. The loss is −Σ A · log π(token) over each response's generated tokens, divided by the constant 8,192 × 64.
5. Take one AdamW step per batch (lr 2e-5, gradient clip 1.0). Sampling and update therefore use the same policy, so the importance ratio is 1 up to numerical differences between vLLM's w4a16 kernels and the trainer's bf16 weights, and no ratio clipping is applied.

The KL coefficient is 0. Every 5 steps, KL to the base model is estimated with k3 on fresh responses to 8 randomly drawn pool tasks (2 responses each, at most 1,024 tokens), and pre-registered stop rules (`grpo_lib.stop_reason`) are checked after every step. The run was 20 steps, a size chosen after the feasibility runs (G5–G7) and D27.

**Engineering.** Everything runs on Kaggle's 4 × L4 under a 30 GPU-hour weekly quota.
- vLLM serves E4B with the current adapter loaded at runtime.
- vLLM goes into sleep mode while the trainer uses the GPUs, then wakes and loads the new adapter.
- After every wake, the base model's first-token top-20 log-probabilities on a fixed probe are compared with a reference, with a limit of 0.05 nat. This catches a wake that corrupts the served weights.
- Training reads the token ids vLLM returned, so the trained tokens are exactly the sampled ones.
- R02 took 7.3 hours. In the tenth step, for example, generation took 372 s, grading 186 s and training 939 s.

## Results

Per-task pass rates on OOD-45, 43 tasks × 8 samples per arm. Arms are compared only within a session. The pre-registered rule takes a 95% paired bootstrap interval over tasks: above 0 means improvement, below 0 means regression, and anything else means no detectable improvement.

| Session | Arm | Mean pass rate | Difference from base | 95% interval | Verdict |
| --- | --- | --- | --- | --- | --- |
| D28 | base | 0.503 | | | |
| D28 | SFT-31B | 0.416 | −8.7 pp | [−16.0, −1.5] | regression |
| D28 | RFT | 0.477 | −2.6 pp | [−7.6, +2.3] | no detectable improvement |
| D30 | base | 0.483 | | | |
| D30 | GRPO, step 20 | 0.483 | +0.0 pp | [−5.8, +6.1] | no detectable improvement |
| D30 | GRPO, step 10 | 0.497 | +1.5 pp | [−4.4, +7.3] | no detectable improvement |

Most of SFT-31B's regression comes from format errors. It had 46 parse or apply failures, against 14 for base (`arm_meta` in [`results/d28_pass_rates.json`](results/d28_pass_rates.json)). The adapter was trained on 31B's multi-turn agent trajectories, not on this format.

**R02 training record** ([`results/r02_steps.json`](results/r02_steps.json)):
- **Reward.** Training reward stayed below the base pass rate of the same tasks. Averaged over the 20 steps it was 0.382, against 0.440 expected from the drawn tasks' D27 pass rates. The first step, sampled before any update, scored 0.328 against 0.500. A likely cause, not tested, is selection: the pool keeps tasks that passed between 1 and 7 times out of 8, so a task with a low true rate that passed once by chance enters with an inflated estimate.
- **Reward trend.** The mean training reward rose from 0.341 (first five steps) to 0.450 (last five). Of that rise, 6.6 points come from easier tasks being drawn: the same tasks' D27 pass rates rose from 0.428 to 0.494.
- **Policy change.** The per-token KL to base was 0.00041, 0.00045, 0.00036 and 0.00038 nat after steps 5, 10, 15 and 20, so it did not grow after step 5. Training responses average about 3,800 tokens, which puts the KL per response on the order of 1.5 nat; this extrapolates from probe responses of at most 1,024 tokens. Gradient norms ranged from 0.002 to 0.013. The format failure rate peaked at 23.4%, and no stop rule fired.
- **Held-out reward.** 0.391 at step 10 and 0.422 at step 20, against 0.359 for base in D27. With 16 tasks × 4 samples, the interval half-width is about 10 points.

## What this shows

- After 20 GRPO updates, the per-token KL to base was about 4 × 10⁻⁴ nat and flat from step 5 on, and the pass rate on unseen repositories did not change. The interval rules out a gain larger than about 6 points.
- It does not show that GRPO cannot help here:
  - The learning rate and the number of steps were not varied.
  - The pool has 31 tasks from three repositories.
  - Too little training and an ineffective method cannot be told apart.
- Single-turn patching with the location given is not the agent setting. Only SFT-31B was run inside the agent, where it solved 10/32 tasks against 10/32 for the base model.
- A next run would use hundreds of steps, a larger pool and a learning-rate sweep. It would check that training reward rises on fixed tasks before evaluating on OOD-45.

## Multi-turn probes on SWE-Gym (G10, D35)

The next plan moved training into the agent setting: E4B runs its own tool loop on SWE-Gym tasks, and GRPO is compared with RFT there. Two probes came first, and they stopped the plan before any training run.

**Environment.** Kaggle sessions have no Docker.
- [`swegym/env.py`](swegym/env.py) pulls each SWE-Gym image's layers over the registry HTTP API in a CPU session with Internet, checks their sha256 and saves them as that session's output.
- The GPU session (Internet off) unpacks the layers into one root per task and runs the agent in `chroot` as the image's unprivileged user. `/testbed` holds a single commit of the base snapshot, DNS does not resolve, and every run starts from a fresh copy of the root.
- The chroot has no `/proc`. `psutil` reads it and broke bokeh's tests, so it is removed from the bokeh roots.
- [`swegym/grade.py`](swegym/grade.py) follows the SWE-Gym fork of the SWE-bench harness. It drops any change to tests, test configuration or CI from the final diff, applies the diff in a clean copy and requires every FAIL_TO_PASS and PASS_TO_PASS test to pass.
- Before any run, the empty patch must fail and the reference patch must pass. A task that fails this control is left out, not replaced.

**Agent.** [`swegym/agent.py`](swegym/agent.py) serves E4B through vLLM's chat API with Gemma 4's native tool calling. The tools are `run_command`, `read_file`, `edit_file` and `write_file`. Temperature is 1.0 and thinking is off. A run ends when a reply has no tool call or a limit is reached. Every turn keeps the prompt and generated token ids, so a run can be trained on as sampled.

**Tasks.** [`swegym/select_g10.py`](swegym/select_g10.py) splits the SWE-Gym training set by repository: 7 repositories for training and 4 for development (bokeh, conan, hydra, pydantic). Both probes use development repositories only. Task lists were frozen in a seeded order before any model output. The upstream task payloads are omitted from this snapshot. Use the selection scripts and licensed SWE-Gym inputs to rebuild them.

**G10, base probe.** Base E4B ran 10 development tasks 4 times each.
- With 8 tool calls, 4,096 new tokens and 300 s per run, 34 of 40 runs hit a limit and 1 of 40 passed.
- With 16 calls, 8,192 tokens and 600 s on the same tasks, 0 of 40 passed and 25 of 40 ended with an empty patch.
- The training path worked on the same machine: a backward pass on the longest turn, one AdamW update and loading the new adapter into vLLM.
- With 1 pass in 80 runs, almost no group of 4 runs has mixed rewards, so GRPO would get almost no signal. By the rule fixed before the probe, the GRPO and RFT runs were not started. Logs are in [`../runs/g10/`](../runs/g10/).

**D35, file hint.** Does E4B fix more tasks when it is told which file the reference fix changes?
- The tasks are 30 single-file development tasks that G10 did not use and whose issue does not name the file. 26 passed the controls.
- Arm A gets G10's first message. Arm B gets the same message plus one sentence: "The reference fix modifies /testbed/\<path\>."
- Each arm ran each task 4 times with the same seeds, under G10's second limits. The decision rule was fixed before the run.

| Runs (104 per arm) | A: issue only | B: issue and file |
| --- | --- | --- |
| Pass the hidden tests | 4 | 3 |
| Patch changes the reference file | 19 | 71 |
| Empty patch | 55 | 30 |

- Two tasks were solved by both arms, one by B only and none by A only.
- The pre-registered verdict is "undecided": B solved one task alone, and continuing needed five (one-sided sign test p = 0.5). Under the robustness rule (a task counts as solved with 2 of 4 passes) it is "not suitable", since B solved no task twice.
- Per run, B − A is −1.0 points, with a 95% interval of −3.8 to +1.9 from resampling tasks.
- The hint moved the edits to the right file, but those edits did not pass.

**What the probes show.**
- On these development tasks, base E4B passes about 1 to 4% of agent runs. That is too few for group-relative training at this budget.
- On single-file tasks, naming the file does not raise the pass rate. The failures are wrong edits, not a wrong file.
- They do not show that GRPO or RFT fails in the agent setting, since no training run was made.
- Limits:
  - D35 covers 26 tasks from 4 repositories.
  - The tasks are public, and pretraining may have seen them.
  - The hint names only the file, not the lines or the failing tests.

## Files

| Path | Content |
| --- | --- |
| [`grpo_lib.py`](grpo_lib.py) | Train/held-out split, group advantages, dynamic sampling, loss normalizer, policy-gradient loss, entropy and k3 KL estimates, stop rules, RFT sample selection, paired bootstrap and verdict |
| [`g2_lib.py`](g2_lib.py) | Data packing, masked NLL, learning-rate schedule and adapter key layout for the A24 SFT run. The GRPO notebooks compute the same loss with `chunk_nll` in `cells/grpo_gpu.py`, and the tests check `pg_loss` against `masked_nll`. |
| [`cells/st_task.py`](cells/st_task.py) | Single-turn prompt; SEARCH/REPLACE parsing and application; diff |
| [`cells/grpo_gpu.py`](cells/grpo_gpu.py) | vLLM server with runtime LoRA loading and sleep mode, sampling, outcome classes, LoRA trainer, concurrent grading |
| [`cells/grpo_d27.py`](cells/grpo_d27.py), [`grpo_r01.py`](cells/grpo_r01.py), [`grpo_r02.py`](cells/grpo_r02.py), [`grpo_d28.py`](cells/grpo_d28.py) | One cell per stage: base sampling, RFT, GRPO, evaluation (D30 reuses the D28 cell with other arms) |
| [`configs/`](configs/) | The exact run configurations: task lists, sampling, stage constants. The `intro` fields point to lab notes that are not included, and paths follow the lab layout (`tools/runs/t16.json` is [`configs/t16.json`](configs/t16.json)). |
| [`results/`](results/) | Per-task pass rates with per-arm outcome counts, the R02 step record and the A24 training log, transcribed from the Kaggle logs; `comparisons.json` is written by `recompute.py` |
| [`recompute.py`](recompute.py) | Recomputes the comparisons above from the pass rates and checks each against the value the notebook logged |
| [`results/d27_preference_audit/`](results/d27_preference_audit/README.md) | Whether D27's samples can serve as preference pairs. None of the 25 tasks with both passing and failing patches has a failing patch backed by a test-failure record. Also an index of 414 single-file SWE-bench Verified candidates, not evaluated |
| [`swegym/`](swegym/) | The multi-turn probes. `env.py`: layer pull, task roots, chroot. `grade.py`: grading. `agent.py`: agent loop and the D35 hint. `traj.py`: turns to training records. `select_g10.py`, `select_d35.py`: task freezing. `d35_lib.py`: D35 diagnostics and decision rule. `g10_table.py`, `d35_table.py`: tables from a run log. `common.py`, `load.py`: shared helpers and module loading |
| [`cells/g10_env.py`](cells/g10_env.py), [`g10_probe.py`](cells/g10_probe.py), [`d35_probe.py`](cells/d35_probe.py) | The CPU environment session, the G10 probe with its training-path checks, and the D35 run |
| [`configs/g10_*.json`](configs/), [`configs/d35_*.json`](configs/) | Frozen task lists with image layers and selection records, and the run configurations |
| [`../runs/g10/`](../runs/g10/), [`../runs/d35/`](../runs/d35/) | Probe log lines copied from the Kaggle logs. The D35 file keeps every line except the 208 per-run lines, and its header gives the hash of the copied text |

The cells aren't standalone modules. Each stage ran as one Kaggle notebook: the competition's starter notebook in controls mode, followed by `scripts/oracle_hint.py`, `cells/st_task.py`, the grading-controls cell, `grpo_lib.py`, `cells/grpo_gpu.py` and the stage cell, all in one namespace. A setup cell defines the task records and prompt cap (`ST_RECORDS`, `ST_PROMPT_TOKEN_LIMIT`), and D28 and D30 also run the OOD-45 setup cell (`OOD45_RUN`, `ood45_per_repo`). The notebook builder, the starter notebook and these setup cells are not included. Adapters and raw samples stayed in the Kaggle outputs. The G10 and D35 notebooks put the `swegym/` modules and the frozen task list in the same namespace. The sources rebuild the D35 notebooks and the G10 environment notebook byte for byte. The G10 GPU notebook differs from the one that ran, because D35 later added three things: a `PROBE_STAGE` switch and a root-worker constant to `cells/g10_probe.py`, and the optional hint to `swegym/agent.py`. Without a hint, the first message is unchanged, and a test checks this. Comments that cite `EXPERIMENTS.md` point to the lab notes, which are not included. The task files embed SWE-Gym records (issue text, reference and test patches), which keep their upstream licenses.

## Reproduce

```bash
python3 -I posttraining/recompute.py posttraining/results posttraining/results/comparisons.json
pip install -e ".[test,posttraining]"
pytest tests/test_grpo_lib.py tests/test_g2_lib.py tests/test_st_task.py
python3 -I posttraining/swegym/g10_table.py runs/g10/version54_log_extract.txt
python3 -I posttraining/swegym/d35_table.py runs/d35/version56_log_extract.txt
pytest tests/test_swegym_env.py tests/test_swegym_grade.py tests/test_swegym_agent.py tests/test_g10_table.py tests/test_select_d35.py tests/test_d35.py tests/test_d35_cell.py
```
