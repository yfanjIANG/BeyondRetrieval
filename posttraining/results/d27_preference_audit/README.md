# D27 preference-data audit (2026-11-20)

**Can D27's samples serve as preference pairs?** The training source is version 43 of the Kaggle notebook `jyifan/gemma-4-developer-agent-jyifan`, whose `d27_bundle.zip` has SHA-256 `fc431f3a7ef77f913fd8e5cb712dc659f17c5668b945c98b3b8428146d399f35`. Only the frozen T16 training split is used. The audit reads existing outputs only. It generated no patches and ran no tests.

## Training index

`training_manifest.jsonl` has one line per issue.

**Locating a sample in the bundle.**
- `issue` matches `id` in `samples.jsonl`, and `sample_k` matches `k`. Together they recover the response token ids, the patch and its grading.
- The prompt is in the bundle's `prompt_token_ids.json`, under the issue (`prompt_ref`).
- `grading_indices` point to the four-digit, zero-padded directories under `d27_samples/grading` in that version's output.
- Each patch's SHA-256 is computed on the raw patch string after `strip()`, in UTF-8. Identical patches are listed once, with all their sample numbers.

**Fields.**
- `chosen` holds the passing patches.
- `rejected_candidates` holds patches for the same task that applied, scored reward 0 and have no grading error.
- Strict admission also requires a pytest failure record that can be attributed to that patch, and excludes timeouts, collection failures and environment errors. `eligible_strict` marks a task with at least one negative backed by such direct evidence.
- Strict SFT and DPO would both use the same `chosen` patches of the admitted tasks. DPO would also use the negatives with direct evidence. Do not treat every rejected candidate as a confirmed negative.

**Result: no task passes strict admission.**
- All 695 grading traces in that output were checked. Every one has empty steps and no pytest output.
- The 114 negative samples on 25 tasks reduce to 104 distinct patches.
- In the local runs, no patch with a pytest failure report for the same task matches any of these 104 negatives.
- The 57 distinct passing patches and these candidates form 177 same-task pairs. None is released as a strict training pair.

## New evaluation candidates

`evaluation_candidates.csv` indexes candidates from the official test split of SWE-bench Verified. It holds only the repository, instance id and base commit. The data version is `princeton-nlp/SWE-bench_Verified@c104f840cc67f8b6eec6f759ebc8b2693d585d4a`, and the source parquet has SHA-256 `a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd`.

**Selection.**
- Starting from the 500 tasks, the competition's public tasks, OOD-45, and the development and training repositories of the G10 list were removed.
- The reference change must touch exactly one existing Python source file, with no protected file, new file, deletion or rename.
- Both FAIL_TO_PASS and PASS_TO_PASS must be non-empty.
- The remaining ids, short names, PR and issue paths and base commits were searched in the local experiment records, configurations, archives, notebooks and results. No earlier use was found.

The pool has 414 tasks from 11 repositories. Results on it would measure single-file Python fixes. Pretraining exposure was not checked, and no environment controls were run.

**Before any formal comparison.**
- Fix the sample and its replacement order per repository.
- Give every method D27's single-turn context.
- Fix the set of scored tasks only after checking context length and the empty-patch and reference-patch controls under the same rules.

This list does not authorize running an experiment or looking at held-out results.
