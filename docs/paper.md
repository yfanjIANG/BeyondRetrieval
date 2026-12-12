# Reproducing the paper

Code, agent configurations and evidence for the paper **Beyond Retrieval: Code-Graph Fidelity, Patch Localization, and Evaluation Reliability in Repository-Level Coding Agents** (Yifan Jiang, 2026). I wrote it for the paper track of the Kaggle competition [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent), in which open-weight Gemma 4 models fix bugs in Python repositories and hidden tests grade the patches.

- Paper: [PDF](../paper/beyond_retrieval.pdf), [Markdown source](../paper/paper.md), [Kaggle Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/beyond-retrieval)
- Selected run outputs (patches, traces, per-task reports): Kaggle dataset [Beyond Retrieval: code and evidence](https://www.kaggle.com/datasets/jyifan/beyond-retrieval-code-and-evidence)

## Findings

- The supplied code graph mirrors every edge, labels all of them `calls` and omits async definitions. From 58 reference-patch seeds, it reaches another patch file for 20 seeds and `grep` for 30. A rebuilt graph reaches 40/58 but adds only one task to the union of the original graph and `grep`.
- On the 37 OOD-45 tasks that 31B solves, E4B edits a file of 31B's passing patch in 66/74 runs. Even so, 12 of its 20 first-run failures miss lines 31B changed. A scope hint built from the reference patch leaves solves at 12/32 in both arms.
- Prompted verification is often skipped. The grading controls were valid, yet bare `pytest` calls failed in the agent's own sandbox (24/27 in the first E4B run).
- Two unchanged runs disagree on 11/44 tasks. With one run per arm, a difference needs to be about eight tasks to be detected with 80% power.

## Post-training follow-up

After the paper, we tested whether post-training E4B improves patch writing once the location is given. In this single-turn task, the model sees the issue and the code of the files the reference fix changes, writes SEARCH/REPLACE edits, and the hidden tests give the reward. On 43 OOD-45 tasks from repositories it never trained on, each method changed the pass rate as follows (95% intervals):

- SFT on 31B's agent trajectories: −8.7 points (−16.0 to −1.5).
- RFT on its own passing samples: −2.6 (−7.6 to +2.3).
- 20 steps of GRPO: +0.0 (−5.8 to +6.1).

Over the 20 GRPO updates, the per-token KL to the base model stayed near 4 × 10⁻⁴ nat and did not grow. Two later probes ran the multi-turn agent on SWE-Gym tasks. Base E4B passed 1 of 80 runs. Telling it which file the reference fix changes moved its edits to that file (71 of 104 runs, against 19) but did not raise the pass rate (3 of 104, against 4). Code, configurations, results and limits are in [`posttraining/`](../posttraining/README.md).

## Agent configurations

Each folder in `agents/` is an agent for the competition harness (swegemma 0.2.11, adk_submission 0.2.13). `agent.yaml` names the model, prompt and tools; `eval_config.yaml` sets the per-task budget; `configs/sampling.yaml` sets sampling; `prompts/` holds the system prompts.

| ID | Model | Configuration |
| --- | --- | --- |
| A08 | Gemma 4 31B | Baseline, a byte-identical copy of a public agent ([W. E. Henao](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent)) |
| A18 | Gemma 4 E4B | A08 with the E4B model; nothing else changes |
| A20 | Gemma 4 E4B | A18 with editing rules (`edit_file` only, re-read after a failed edit) and a rule to run the targeted tests before submitting |
| A23 | Gemma 4 E4B | Fixer and reviewer agents in a loop of up to three rounds, 5-minute budget |
| A27 | Gemma 4 E4B | A18's files; at run time `scripts/oracle_hint.py` adds a hint to the task statement that names the files the reference fix changes and the innermost function or class around each change |

## Runs

`Dxx` names a development evaluation on Kaggle. Each `runs/dxx/version*_log_extract.txt` holds the per-task results copied from the log of that notebook version: the outcome of every task, and for most runs also its tool calls and wall time. OOD-45 is the external task set of [R. Stachlewski Palma](https://www.kaggle.com/datasets/rodrigospalma/ood45-bugfix-split); T14 is 20 hard public FastAPI and rich tasks, chosen by `scripts/select_hard_taskset.py` before any agent ran on them.

| Run | Agents | Tasks | Role in the paper |
| --- | --- | --- | --- |
| D13 | A08 | OOD-45, 44 | 31B baseline; its passing patches are the reference for the localization study |
| D14 | A08 | T14, 20 | 31B on the graph-study tasks |
| D18 | A18 | OOD-45, 44 | first E4B run |
| D20 | A18 | OOD-45, 44 | unchanged repeat of D18 (repeatability) |
| D19 | A18, A20, A23 | OOD-45, 44 | paired comparison after the test-launcher fix |
| D23 | A18 | OOD-45, first 32 | A18 replication after the fix (the other arm is not in the paper) |
| D24 | A18, A27 | OOD-45, first 32 | scope-hint comparison |

`runs/graph_tools/` holds offline queries of the supplied code-graph tools on T14.

## Reproducing the numbers

Run the scripts from the repository root. The docstring of each script gives its exact command; most need only the Python standard library. For example:

```sh
python3 -I analysis/graph_task_tests.py results/graph_repair/rows.json /tmp/graph_task_tests.json
cmp /tmp/graph_task_tests.json results/graph_task_tests.json
```

| Paper | Numbers | Script (`analysis/`) | Output (`results/`) |
| --- | --- | --- | --- |
| §2, §3 | issue text names a file to change | `issue_names_file.py` | `issue_names_file.json` |
| §3 | graph fidelity, one-hop reach, rebuilt graph | `graph_repair.py`, `graph_repair_report.py` | `graph_repair/` |
| §3 | task-level sign tests, unions with `grep` | `graph_task_tests.py` | `graph_task_tests.json` |
| §3 | two hops, same-package baseline | `graph_hops.py` | `graph_hops.json` |
| §4 | pass counts, McNemar tests | `recompute_core.py` | `core_numbers.json` |
| §4 | file-level localization | `localization_agreement.py` | `localization_agreement.json` |
| §4 | line coverage of 31B's fix | `hunk_agreement.py` | `hunk_agreement.json` |
| §4 | tokens and steps per task | `generation_asymmetry.py` | `generation_asymmetry.json` |
| §4 | paired differences in D19 and D24 | `d19_paired.py` | `d19_paired.json`, `d24_paired.json` |
| §4 | whether D24 patches stay inside the hinted scopes | `hint_uptake.py` | `hint_uptake.json` |
| §2, §4, Table 1 | table cells; checks, reviewer verdicts, overwrites | `e4b_table_metrics.py`, `d19_mechanisms.py` | `d19_table_metrics.txt`, `d19_mechanisms.json`, `d18_mechanisms.json` |
| §2, §4, §5 | replication, flip composition, wall time against the caps | `review_checks.py` | `review_checks.json` |
| §5 | noise floor and minimum detectable effect | `recompute_core.py`, `runs/d20/analysis/d20_analysis.py` | `core_numbers.json`, `runs/d20/analysis/d20_summary.json` |
| §5 | leaderboard noise | `leaderboard_noise.py` | `leaderboard_noise.json` |
| §2 | decision rules logged before each launch | (from the Git history) | `preregistration.md` |
| Figures 1–4 | | `make_figures.py` | `paper/figures/` |

JSON keys that say `repaired` predate the paper's term "rebuilt"; they were kept so the scripts reading them did not change. `paper/latex/main.tex` is generated from `paper/paper.md` by `analysis/make_latex.py`.

The figures and the run-level analyses under `runs/` need `matplotlib`, `numpy`, `scipy`, `SciencePlots==2.2.2` and `pubfig` (listed in `pyproject.toml`).

### Inputs not in this repository

- **Full run outputs.** `hunk_agreement.py`, `generation_asymmetry.py`, `hint_uptake.py`, the table and mechanism scripts, and part of `issue_names_file.py` and `review_checks.py` read `runs/dxx/bundle/`. If you have access, download the Kaggle dataset above, which stores these folders under the same paths, and copy them into `runs/`. The D14 bundle is not published, so `runs/d14/failure_analysis/extract.py` cannot be re-run; its output `runs.json` is the extract the graph study uses.
- **Competition data.** `graph_repair.py`, `graph_hops.py`, `select_hard_taskset.py`, `runs/graph_tools/extract.py`, `runs/d14/analysis/d14_analysis.py`, `runs/d14/failure_analysis/extract.py` and the T14 part of `issue_names_file.py` read the task list, code graphs and embeddings from `data/public/`, `data/graphs/` and `data/embeddings/`, and clones of the task repositories from `data/repos/<name>/` at the commits in `runs/graph_tools/symbols.json`. `graph_hops.py` and `extract.py` also need swegemma 0.2.11 from the competition.

The Kaggle dataset was packaged before this layout. Its `writeup/draft.md` is `paper/paper.md` here, `writeup/figures/` is `paper/figures/`, its `writeup/scripts/` and `tools/` files are now split between `analysis/` and `scripts/`, `writeup/evidence/` is `results/`, and its `runs/d18/mechanisms.json`, `runs/d19/mechanisms.json` and `runs/d19/table_metrics.txt` are `results/d18_mechanisms.json`, `results/d19_mechanisms.json` and `results/d19_table_metrics.txt`. Other `runs/` paths are the same.
