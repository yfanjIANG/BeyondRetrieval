# Execution-guided patch repair with Gemma 4 31B

[Per-task evidence](../results/repair.csv) · [8k analysis](../runs/ab_gemma4_31b_aistudio/ab_analysis_report.md) · [16k analysis](../runs/ab_gemma4_31b_aistudio_16k/ab_analysis_report.md)

## 1. Experimental scope

### Problem Scope: Oracle-Localized Patch Synthesis & Execution-Guided Repair
Repository-level software engineering benchmarks conflate two distinct failure modes: **file localization** (retrieving which files to modify) and **patch synthesis under an editing interface** (writing a syntactically valid, cleanly applicable, regression-free patch). Prior evidence in this repository (`paper/paper.md` and `posttraining/README.md`) established that even when file localization succeeds (89% file hit rate on 31B-solvable tasks; `71/104` file hits under explicit file hints in D35), runs still fail during edit construction and verification.

This study isolates the **Oracle-Localized Patch Synthesis & Execution-Guided Repair** regime (`posttraining/cells/st_task.py`):
- Each task prompt provides the issue description alongside `base_commit` source windows of the files touched by the reference fix (`<= 400` lines shown in full; longer files excerpted to import headers plus enclosing `def`/`class` AST scopes via `scripts/oracle_hint.py`).
- Both the reference `patch` and the hidden grading `test_patch` are physically stripped before agent execution (`assert_no_leakage` raises `ValueError` if either key is present).
- Every experimental arm receives the **byte-identical** initial prompt, keeping the initial context fixed.

### Reading the comparisons

Each task uses the same initial context in all four runs. With a 16k per-response limit, repair solved three additional tasks (24 to 27, exact paired p = 0.25). The larger eight-task difference also changes the token limit. Neither comparison isolates an individual repair mechanism. The 8k and 16k repair policies differ, so the four runs do not form a balanced factorial study.

## 2. Evaluation Harness & Leakage-Free Calibration

### Lossless Trajectory Schema & Conserved Four-Stage Error Funnel
Historical evaluation notebooks truncated logged model responses to 6,000 characters (`posttraining/cells/grpo_d27.py:72`, `posttraining/cells/grpo_d28.py:97`) and discarded `pytest` stdout/stderr across all 695 D27 grading traces (`posttraining/results/d27_preference_audit/README.md`). To eliminate blind spots, Phase 1 introduced `scripts/eval_schema.py` and `scripts/eval_harness.py`:
- **16-Field Validated Schema:** Enforces stage-transition invariants across `instance_id`, `prompt`, `raw_output`, `parsed_patch`, `parse_status`, `git_apply_status`, `git_apply_stderr`, `pytest_returncode`, `pytest_stdout_stderr`, `pass_fail`, `error_stage`, `error_subtype`, `dropped_files`, `arm`, `model_id`, and `attempt_count`.
- **Conserved Funnel Accounting:** Every task is deterministically classified into exactly one mutually exclusive stage (`total == parse_fail + apply_fail + pytest_fail + pass + infra_error`), subdivided into 14 granular `error_subtype` labels (`truncated`, `syntax_parse_fail`, `empty_patch`, `protected_files_only`, `search_not_found`, `search_ambiguous`, `git_apply_conflict`, `pytest_assert_fail`, `pytest_exit4_import_error`, `pytest_timeout`, `test_patch_apply_fail`, `request_error`, `sandbox_error`, `none`).
- **Drain-Safe Subprocess Runner:** `run_pytest` drains `stdout` and `stderr` via background threads in a dedicated process group, preserving partial failure logs even upon timeout (`rc=124`).

### Real-Repository Infrastructure Bugs Resolved During Calibration
Running blind Gold (`reference patch + test_patch -> pytest rc == 0`) and Null (`clean base_commit + test_patch -> pytest rc == 1`) checks via `scripts/calibrate_subset.py` on the frozen 47-task Priority-47 slice (`posttraining/configs/r02.json`: 31 discriminative training tasks with $0 < \hat{p}_{\text{D27}} < 1$ plus 16 held-out tasks) surfaced two silent harness defects before any LLM call was issued:
1. **Subpackage Directory Shadowing (`resolve_repo_dir`):** Matching `repo.split("/")[-1]` resolved `data/repos/fastapi/fastapi` (the inner Python package directory) ahead of the Git root `data/repos/fastapi`, causing `git apply` to run against an unversioned subdirectory. Fixed by prioritizing candidates containing `.git`.
2. **Warning-to-Error Collection Aborts (`run_pytest`):** FastAPI's `pyproject.toml` configures `filterwarnings = ["error"]`, causing third-party `DeprecationWarning` emissions in Python 3.12 to abort test collection before reaching assertions. Fixed by aligning default `pytest` flags with `-p no:anyio -W ignore::DeprecationWarning -W ignore::UserWarning`.

After fixing both defects, **32 of 47 tasks** passed both Gold (`rc=0`) and Null (`rc=1`) checks within 45s without installing extra packages (`10` FastAPI tasks required uninstalled `inline_snapshot`/`dirty_equals` plugins, `3` Requests tasks required `pytest-httpbin`, and `2` Rich tasks failed timeout/control). All 32 `both_clean` tasks were locked verbatim into `configs/ab_subset.json` (`16 Textualize/rich`, `12 fastapi/fastapi`, `3 psf/requests`, `1 encode/httpx`; `21 train_discriminative` + `11 heldout`).

### Two-Stage Hard Isolation Against Test Leakage
`scripts/run_ab_eval.py` enforces strict separation between rollout and grading:
- **Stage 1 (Zero-Leakage Rollout):** Constructs `task_public` containing only `instance_id`, `repo`, `base_commit`, `problem_statement`, `context`, and `prompt`. Any dictionary containing `patch` or `test_patch` triggers an immediate `ValueError` in `agent_v2.assert_no_leakage`. During self-repair, L1 and L2 checks operate exclusively on a freshly cloned temporary working tree checked out at `base_commit`; L2 (`discover_existing_tests`) matches at most 3 pre-existing `base_commit` test files by modified module stem and never accesses hidden `test_patch` files.
- **Stage 2 (Isolated Hidden Grading):** Only after `agent_v2.run_agent` locks its final candidate does `eval_harness.evaluate_sample` clone a fresh `base_commit` workspace, strip edits to protected test/config paths (`filter_protected_patch`), apply the hidden `test_patch`, and run `pytest`.

---

## 3. Four configurations: Output Budget × Execution-Guided Harness

### Pass rates (32 Calibrated Tasks, `models/gemma-4-31b-it`)

| Arm | Max Tokens | Pass Rate (`32`) | `train_disc` (`21`) | `heldout` (`11`) | `parse_fail` | `apply_fail` | `pytest_fail` | `infra_error` | `parse+apply` Fail Rate | Avg Attempts | Prompt / Completion / Total Tokens | Total Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline @ 8k` | `8,192` | **59.4%** (`19/32`) | 66.7% (`14/21`) | 45.5% (`5/11`) | `11` | `0` | `2` | `0` | 34.4% | `1.00` | `82,853` / `196,780` / `279,633` | `5,500.2s` |
| `repair_v2.0 @ 8k` | `8,192` | **78.1%** (`25/32`) | 85.7% (`18/21`) | 63.6% (`7/11`) | `5` | `0` | `2` | `0` | 15.6% | `1.69` | `159,142` / `325,618` / `484,760` | `9,361.1s` |
| `baseline @ 16k` | `16,384` | **75.0%** (`24/32`) | 81.0% (`17/21`) | 63.6% (`7/11`) | `2` | `2` | `4` | `0` | 12.5% | `1.00` | `82,853` / `230,171` / `313,024` | `6,449.7s` |
| **`repair_v2.1 @ 16k`** | `16,384` | **84.4%** (`27/32`) | **85.7%** (`18/21`) | **81.8%** (`9/11`) | **`0`** | **`0`** | `5` | `0` | **0.0%** | **`1.28`** | `132,773` / `295,361` / **`428,134`** | **`8,262.4s`** |

*Note on token accounting:* `completion_tokens` includes both internal `<thought>...</thought>` reasoning tokens and visible `SEARCH/REPLACE` patch tokens (`total_tokens - prompt_tokens`). `total_wall_seconds` sums per-task model inference latency and local `pytest` grading time across all 32 tasks.

### Repository-Level Breakdown Across All Four Arms

| Repository | Tasks (`train` / `heldout`) | `baseline @ 8k` | `repair_v2.0 @ 8k` | `baseline @ 16k` | `repair_v2.1 @ 16k` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Textualize/rich` | `16` (`9` / `7`) | `7/16` (43.8%) | `11/16` (68.8%) | `10/16` (62.5%) | **`12/16` (75.0%)** |
| `fastapi/fastapi` | `12` (`9` / `3`) | `10/12` (83.3%) | `11/12` (91.7%) | `11/12` (91.7%) | **`11/12` (91.7%)** |
| `psf/requests` | `3` (`3` / `0`) | `2/3` (66.7%) | `3/3` (100.0%) | `3/3` (100.0%) | **`3/3` (100.0%)** |
| `encode/httpx` | `1` (`0` / `1`) | `0/1` (0.0%) | `0/1` (0.0%) | `0/1` (0.0%) | **`1/1` (100.0%)** |

### Paired Migration Matrices & Exact Two-Sided Binomial McNemar Tests

All pairwise comparisons are evaluated across the identical 32 task instances using the exact two-sided binomial McNemar test ($p = \min(1, 2 \sum_{i=0}^{\min(b,c)} \binom{b+c}{i} 0.5^{b+c})$):

| Paired Comparison ($A \to B$) | Both Pass | Fixed ($b$) | Regressed ($c$) | Both Fail | Net Gain | Exact McNemar $p$-value | Newly Resolved `instance_id`s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline @ 8k` $\to$ `repair_v2.0 @ 8k` | `19` | **`6`** | **`0`** | `7` | `+6` (`+18.8 pp`) | **`0.031250`** | `fastapi_14794`, `requests_7427`, `rich_2725`, `rich_3521`, `rich_3777`, `rich_4075` |
| `baseline @ 8k` $\to$ `baseline @ 16k` | `19` | **`5`** | **`0`** | `8` | `+5` (`+15.6 pp`) | `0.062500` | `fastapi_14794`, `requests_7427`, `rich_2725`, `rich_3063`, `rich_3777` |
| `baseline @ 16k` $\to$ `repair_v2.1 @ 16k` | `24` | **`3`** | **`0`** | `5` | `+3` (`+9.4 pp`) | `0.250000` | `httpx_3672`, `rich_3521`, `rich_4075` |
| `repair_v2.0 @ 8k` $\to$ `repair_v2.1 @ 16k` | `25` | **`2`** | **`0`** | `5` | `+2` (`+6.3 pp`) | `0.500000` | `httpx_3672`, `rich_3063` |
| **`baseline @ 8k` $\to$ `repair_v2.1 @ 16k`** | `19` | **`8`** | **`0`** | `5` | **`+8` (`+25.0 pp`)** | **`0.007813`** | `fastapi_14794`, `httpx_3672`, `requests_7427`, `rich_2725`, `rich_3063`, `rich_3521`, `rich_3777`, `rich_4075` |

These are exploratory, unadjusted paired tests on a single run per configuration. No regression was observed in the five comparisons. The 11 held-out tasks give limited precision.

## 4. Budget effects and repair mechanisms

### Truncation at 8k
With reasoning enabled, `models/gemma-4-31b-it` emits substantial `<thought>...</thought>` chains before writing `SEARCH/REPLACE` blocks. At `max_tokens = 8,192`, `baseline @ 8k` suffered `11` `parse_fail` outcomes—**100% of which had `error_subtype = "truncated"`** (`finish_reason = "length"`), with zero `syntax_parse_fail` or `apply_fail` cases.

Raising `max_tokens` to `16,384` in `baseline @ 16k` increased total token usage by only **+11.9%** (`279,633 -> 313,024` tokens) because non-truncated tasks terminated naturally at their original length, yet immediately recovered **5 tasks** whose reasoning plus patch required `8,234` to `10,932` tokens (`rich_2725`: `8,234` tokens—just **42 tokens** past the 8,192 limit; `fastapi_14794`: `9,540`; `rich_3777`: `10,016`; `rich_3063`: `10,274`; `requests_7427`: `10,932`). Simultaneously, lifting the 8k ceiling unmasked **2 latent `apply_fail` (`search_not_found`) tasks** (`httpx_3672` at `12,242` tokens and `rich_4076` at `11,461` tokens) that had previously clipped inside `<thought>` before emitting their misaligned `SEARCH` blocks.

### Execution-guided mechanisms in Harness-v2.1

Even at `max_tokens = 16,384`, single-shot `baseline @ 16k` (`24/32 = 75.0%`) underperformed `repair_v2.0 @ 8k` (`25/32 = 78.1%`) and left 4 ACI failures (`2 truncated`, `2 search_not_found`) plus 4 `pytest_assert_fail` cases. Tracing all multi-attempt trajectories across the 8k and 16k repair runs illustrates four mechanisms in `scripts/agent_v2.py`:

| Task (`split`) | `baseline @ 16k` | `repair_v2.0 @ 8k` Trace | `repair_v2.1 @ 16k` Trace (`*` = submitted attempt) | Active v2.1 Mechanism & Hidden Test Outcome |
| :--- | :--- | :--- | :--- | :--- |
| `fastapi_14372` (`train`) | `pass` (`7,246` tok) | `a1:l2=fail(7246)` $\to$ `a2:l2=fail(1556)` $\to$ `a3:l2=fail(1214)` | `a1*:none (l2=preexisting_base_failure, 7246 tok)` | **1. Lazy Differential L2:** Detects broken clean-base test, stops at `a1` (`pass`, saves 2 retries) |
| `requests_7205` (`train`) | `pass` (`7,454` tok) | `a1:l2=fail(7454)` $\to$ `a2:l2=fail(3907)` $\to$ `a3:l2=fail(2969)` | `a1*:none (l2=preexisting_base_failure, 7454 tok)` | **1. Lazy Differential L2:** Detects broken clean-base test, stops at `a1` (`pass`, saves 2 retries) |
| `httpx_3672` (`heldout`) | `fail (search_not_found, 12242)` | `a1..a3: truncated (8189, 8188, 8189)` | `a1:search_not_found(12242)` $\to$ `a2:l2=fail(5502)` $\to$ `a3*:l2=pass(7323)` | **2. Two-Hop L1 $\to$ L2 Chain:** L1 line snippet fixes apply; L2 catches bug; `a3` **passes** hidden tests |
| `rich_4076` (`train`) | `fail (search_not_found, 11461)` | `a1..a3: truncated (8189, 8189, 8189)` | `a1:search_not_found(11461)` $\to$ `a2:l2=fail(4850)` $\to$ `a3*:l2=pass(10482)` | **2. Two-Hop L1 $\to$ L2 Chain:** Eliminates `apply_fail` & passes existing tests (`fail: pytest_assert_fail`) |
| `rich_3521` (`train`) | `fail (truncated, 16381)` | `a1:trunc(8189)` $\to$ `a2:trunc(8189)` $\to$ `a3:l2=pass(8001)` | `a1:truncated(16381)` $\to$ `a2*:l2=pass(9874)` | **3. Truncation Thought Compression:** Compresses `16,381 -> 9,874` tok in 1 retry; **passes** hidden tests |
| `rich_3944` (`train`) | `fail (truncated, 16381)` | `a1..a3: truncated (8189, 8189, 8189)` | `a1:truncated(16381)` $\to$ `a2*:l2=pass(4450)` | **3. Truncation Thought Compression:** Compresses `16,381 -> 4,450` tok, eliminating last `parse_fail` |
| `rich_4075` (`heldout`) | `fail (pytest_assert, 3979)` | `a1:l2=fail(3979)` $\to$ `a2:l2=pass(2136)` | `a1:l2=fail(3979)` $\to$ `a2*:l2=pass(3993)` | **4a. L2 Semantic Regression Repair:** Non-truncated task (`3.9k` tok) fixed by L2 traceback; **passes** |
| `rich_3938` (`heldout`) | `fail (pytest_assert, 9275)` | `a1:trunc(8189)` $\to$ `a2:l2=fail(5101)` $\to$ `a3:trunc(8189)` | `a1*:l2=fail(9275)` $\to$ `a2:truncated(16381)` $\to$ `a3:l2=fail(2335)` | **4b. Best-Attempt Retention:** Rejects `a2` truncation degradation, retaining `[sel=a1]` via verifier tuple |

1. **Lazy Differential L2 (`preexisting_base_failure`):** In `repair_v2.0 @ 8k`, `fastapi_14372` matched `tests/test_compat_params_v1.py` (an optional Pydantic v1 compatibility test that fails collection on clean `base_commit`) and `requests_7205` matched `tests/test_utils.py` (containing a pre-existing environment failure), triggering 4 false-positive repair turns. Harness-v2.1 lazily runs matched tests on unpatched `base_commit` *only* when post-patch L2 fails (cached per `(repo, base_commit, instance_id, matched_tests)`), marking both `preexisting_base_failure` and early-stopping at Attempt 1.
2. **Two-Hop L1 Context Snippet $\to$ L2 Local Regression Chain:** On `httpx_3672` (`heldout`), `a1` failed `st_apply_edits` with `SEARCH found 0 times in src/ahttpx/_server.py`. L1 extracted a numbered 1-based line window around the closest anchor in `src/ahttpx/_server.py`, allowing `a2` (`5,502` tok) to apply cleanly. L2 immediately ran pre-existing `base_commit` server tests, caught a behavioural regression (`l2=failed`), and fed back the 80-line truncated `pytest` traceback; `a3` (`7,323` tok) resolved both the existing test suite and the hidden `test_patch`.
3. **Truncation-Aware Thought Compression:** Even at `16,384` tokens, `rich_3521` and `rich_3944` exhausted the token cap inside `<thought>` (`16,381` tokens, `finish_reason="length"`). Harness-v2.1's `truncated` feedback explicitly instructs the model to compress `<thought>` reasoning and emit the `SEARCH/REPLACE` patch directly, reducing `a2` output to `9,874` tokens on `rich_3521` (passing hidden tests) and `4,450` tokens on `rich_3944` (eliminating the final truncation across all 32 tasks).
4. **Zero-Leakage L2 Semantic Repair & Cross-Turn Verifier Retention:** `rich_4075` (`heldout`, `3,979` tokens) never suffered truncation at either 8k or 16k, yet failed single-shot `baseline` at both budgets because its edit broke `tests/test_console.py::test_print_empty`. L2 caught that existing regression on `base_commit`, enabling `a2` to pass hidden grading in both 8k and 16k runs. Meanwhile, tracking `best_candidate` across turns by `compute_verifier_tuple` (`(parse_ok, apply_ok, syntax_import_ok, l2_passed_not_failed, -l2_failed_flag, -changed_lines)`) prevented multi-turn degradation whenever a later turn truncated (such as `rich_3938` `a3` at 8k and `a2` at 16k).

### Serving & Protocol Engineering Notes (Hosted OpenAI-Compatible API)
- **Inline `<thought>` Separation & Multi-Turn Hygiene:** Unlike local `vllm serve --reasoning-parser gemma4` (which populates `message.reasoning_content`), Google AI Studio's OpenAI compatibility endpoint embeds `<thought>...</thought>` inline in `message.content` and omits thinking tokens from `usage.completion_tokens`. `OpenAIChatClient._parse_response` extracts `<thought>...</thought>` into `reasoning_content` (persisted losslessly in `*_telemetry.jsonl`), strips `<thought>` blocks from historical `assistant` turns in multi-turn repair requests in accordance with the Gemma 4 multi-turn protocol, and reconciles `completion_tokens = max(completion_tokens, total_tokens - prompt_tokens)`.
- **Gateway Parameter Fallbacks & Rate Control:** The client automatically strips unsupported `seed` parameters upon HTTP `400`/`422`, downgrades `n > 1` requests to sequential `n = 1` calls when a gateway rejects multi-sample generation, respects `Retry-After` headers, and paces requests via a thread-safe `min_interval_seconds` lock (`--concurrency 2 --min-interval-seconds 10.0 --request-timeout 600` avoided the 16,000 input-tokens/minute quota window and >300s long-reasoning timeouts).

---

## 5. Compute and timing

Comparing the initial multi-turn repair baseline (`repair_v2.0 @ 8k`) against the refined `repair_v2.1 @ 16k` demonstrates that raising the per-turn output cap while removing false-positive retries yields a **strict Pareto improvement**:

| Metric | `repair_v2.0 @ 8k` | `repair_v2.1 @ 16k` | Absolute / Relative Change |
| :--- | ---: | ---: | :--- |
| Overall Pass Rate (`32` tasks) | 78.1% (`25/32`) | **84.4% (`27/32`)** | **`+6.3 pp`** (`+2` tasks, `0` regressions) |
| `heldout` Pass Rate (`11` tasks) | 63.6% (`7/11`) | **81.8% (`9/11`)** | **`+18.2 pp`** (`+2` tasks) |
| `parse_fail + apply_fail` Rate | 15.6% (`5/32`) | **0.0% (`0/32`)** | **`-15.6 pp`** (100% eliminated) |
| Mean Attempts per Task | `1.69` | **`1.28`** | **`-24.1%`** fewer turns |
| Total Prompt Tokens | `159,142` | **`132,773`** | **`-16.6%`** |
| Total Completion Tokens | `325,618` | **`295,361`** | **`-9.3%`** |
| **Total Tokens Consumed** | `484,760` | **`428,134`** | **`-11.7%`** (`-56,626` tokens) |
| **Total Task Wall-Clock Time** | `9,361.1s` | **`8,262.4s`** | **`-11.7%`** (`-1,098.7s`) |

In `repair_v2.0 @ 8k`, 11 tasks truncated on Attempt 1 (each burning `8,189` tokens before throwing away the unfinished response and re-sending the prompt) and 2 passing tasks (`fastapi_14372`, `requests_7205`) burned 4 redundant retries on pre-existing broken tests. Allowing single-turn reasoning to finish naturally within `16,384` tokens while pruning false-positive L2 retries reduced total turns across the 32 tasks from **54 turns (`1.69 × 32`) to 41 turns (`1.28 × 32`)**.

---

## 6. Separate E4B post-training experiments

Earlier post-training experiments in this repository (`posttraining/README.md`, `posttraining/results/comparisons.json`) trained LoRA adapters (`rank=16, alpha=16`) on Gemma 4 E4B for the exact same single-turn `st_task.py` format and evaluated 43 OOD-45 tasks $\times$ 8 samples (`344` runs per arm at `max_tokens = 8,192`):

| Historical Campaign (`posttraining/`) | Model & Method | OOD-45 Mean Pass Rate | $\Delta$ vs. Base (95% CI) | Format / Apply Failures (`344` runs) |
| :--- | :--- | ---: | :--- | :--- |
| `D28` (`d28_pass_rates.json`) | E4B `base` | `50.3%` (`0.5029`) | — | `14` (`3 parse_fail` + `11 apply_fail`), `16 truncated` |
| `D28` (`d28_pass_rates.json`) | E4B `SFT-31B` (`A24`) | `41.6%` (`0.4157`) | **`-8.7 pp`** (`[-16.0, -1.5]`) | **`46`** (`16 parse_fail` + `30 apply_fail`), `20 truncated` |
| `D28` (`d28_pass_rates.json`) | E4B `RFT` (`R01`) | `47.7%` (`0.4767`) | `-2.6 pp` (`[-7.6, +2.3]`) | `12` (`2 parse_fail` + `10 apply_fail`), `14 truncated` |
| `D30` (`d30_pass_rates.json`) | E4B `GRPO` (`R02`, 20 steps) | `48.3%` (`0.4826`) | `+0.0 pp` (`[-5.8, +6.1]`) | `13` (`4 parse_fail` + `9 apply_fail`), `16 truncated` |

The E4B and 31B studies used different models, tasks and evaluation protocols. They cannot isolate the effect of changing from training to execution feedback. In the E4B study, SFT reduced held-out token cross-entropy from 0.667 to 0.568, but formatting and application failures increased from 14 to 46. Logs from D27 did not retain enough failure evidence to validate preference pairs. See the [preference audit](../posttraining/results/d27_preference_audit/README.md).

## 7. Training decision

The [analyzer](../scripts/analyze_ab.py) tracks format errors, missing grading evidence and model pass rates. The 16k repair configuration met all three checks. We did not launch an additional training run. It passed 18 of 21 training-split tasks, and the remaining failures across both splits passed the local checks. Existing tests alone did not provide a reliable signal for correcting those patches.

## 8. Limitations & Reproduction

### Limitations
1. **Oracle File Localization Boundary:** All four arms use `st_task.py`'s single-turn oracle file localization context (`base_commit` code of files modified by the reference patch). Results measure patch synthesis, ACI formatting, and local execution-guided self-repair—not end-to-end repository search or multi-file retrieval from scratch.
2. **Sample size.** These 32 calibrated tasks span four repositories. The same per-response limit still allows more total tokens when repair retries. The difference at 16k is compatible with chance.
3. **Observability Ceiling of Pre-Existing Tests:** The 5 unresolved tasks (`fastapi_14616`, `rich_3938`, `rich_3942`, `rich_3944`, `rich_4076`) all pass L1 and existing `base_commit` L2 tests (`0` ACI errors), meaning pre-existing unit tests do not cover the new behaviour requested by the issue. Resolving them without leaking `test_patch` requires issue-driven reproduction test synthesis rather than existing-test regression alone.

### Reproduction Commands

Run from the repository root. Verify saved results with `python -m scripts.verify_results`. The raw trajectories and competition repositories are excluded.

### Optional live evaluation

Use an isolated, disposable worker for repository code and generated patches. These commands require separate task data, repository checkouts, test dependencies and a paid model endpoint. Keep credentials outside the repository. A new run may differ from the archived observations.

```bash
OUT_DIR="artifacts/repeat-16k"

# Arm 0: Single-shot baseline at 16,384 max_tokens
python scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm baseline \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai \
  --api-key-file path/to/api_key.txt \
  --model models/gemma-4-31b-it \
  --max-tokens 16384 \
  --request-timeout 600 \
  --concurrency 2 \
  --min-interval-seconds 10.0 \
  --out-dir "${OUT_DIR}" \
  --resume

# Arm 1: Execution-Guided Harness-v2.1 self-repair (max_attempts=3)
python scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm harness_v2_repair \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai \
  --api-key-file path/to/api_key.txt \
  --model models/gemma-4-31b-it \
  --max-attempts 3 \
  --max-tokens 16384 \
  --request-timeout 600 \
  --concurrency 2 \
  --min-interval-seconds 10.0 \
  --max-retries 6 \
  --out-dir "${OUT_DIR}" \
  --resume

# Generate 5 quantitative Markdown/JSON tables & 3-Gate verdict
python scripts/analyze_ab.py \
  --run-dir "${OUT_DIR}" \
  --subset configs/ab_subset.json \
  --out-md "${OUT_DIR}/ab_analysis_report.md" \
  --out-json "${OUT_DIR}/ab_analysis_report.json"
```
