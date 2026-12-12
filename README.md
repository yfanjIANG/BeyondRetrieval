# Beyond Retrieval

[![Offline checks](https://github.com/yfanjIANG/BeyondRetrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/yfanjIANG/BeyondRetrieval/actions/workflows/ci.yml)
[Paper](paper/beyond_retrieval.pdf) · [Repair study](docs/repair.md) · [Per-task results](results/repair.csv) · [Reproduction guide](docs/paper.md)

**When a coding agent finds the right file, why does its patch still fail?** This repository studies Gemma 4 agents at three points in a repair task. It measures what the code graph retrieves, checks whether a proposed edit actually applies, and tests whether execution feedback helps the model fix a bad edit.

## Run the evidence checks

Python 3.10+ and a checkout are enough. No model weights, API credentials or task downloads are needed.

```sh
git clone https://github.com/yfanjIANG/BeyondRetrieval.git
cd BeyondRetrieval
python3 -m scripts.verify_results
```

The checker recomputes graph statistics from saved seed records, matches 128 repair outcomes to a fixed 32-task manifest and checks pass counts and token totals against the run summaries. It also recomputes paired McNemar tests. It does not generate or regrade patches.

## Execution-guided repair

Gemma 4 31B received the issue and source context from the files changed by the reference fix. The agent could inspect existing tests. The reference patch and grading tests were withheld during generation. The reported scores measure **patch synthesis with file locations supplied**. The 32 tasks passed both reference-patch and empty-patch calibration.

| Policy | Per-response cap | Passed | Held out | Parse or apply failures | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single attempt | 8,192 | 19/32 | 5/11 | 11 | 279,633 |
| Repair v2.0 | 8,192 | 25/32 | 7/11 | 5 | 484,760 |
| Single attempt | 16,384 | 24/32 | 7/11 | 4 | 313,024 |
| Repair v2.1 | 16,384 | **27/32** | **9/11** | **0** | 428,134 |

At the 16k cap, repair solved three additional tasks with no observed regressions. The difference is uncertain (two-sided exact McNemar *p* = 0.25) and cost 36.8% more tokens than a single attempt. All five remaining failures produced applicable edits that failed grading. The 19-to-27 comparison changes both the policy and the cap.

The [repair loop](scripts/agent_v2.py) uses application errors and local test failures to decide what to retry. It compares failures against the unchanged repository and retains the strongest candidate across attempts. The [grader](scripts/eval_harness.py) evaluates the selected patch separately.

## Code graphs and evaluation reliability

The [paper](paper/paper.md) studies repository search separately. Across 58 reference-patch symbols from 16 tasks, the supplied graph reached another changed file for 20 symbols. Text search reached 30 and the rebuilt graph reached 40. The rebuilt graph added only one task beyond the combination of text search and the original graph. Two unchanged E4B runs also disagreed on 11 of 44 tasks.

![Code graph reach and comparisons from the paper](paper/figures/fig2_graph_study.png)

## Explore the experiments

| Question | Implementation | Evidence |
| --- | --- | --- |
| How does the agent repair edits? | [Agent](scripts/agent_v2.py) · [Evaluation](scripts/run_ab_eval.py) | [8k](runs/ab_gemma4_31b_aistudio/ab_analysis_report.md) · [16k](runs/ab_gemma4_31b_aistudio_16k/ab_analysis_report.md) |
| Does rebuilding the graph help? | [Graph reconstruction](analysis/graph_repair.py) · [Task-level tests](analysis/graph_task_tests.py) | [Seed records](results/graph_repair/rows.json) |
| How much do repeated runs vary? | [Agent configurations](agents) · [Paired analysis](analysis/recompute_core.py) | [Run index](docs/paper.md#runs) |
| Did E4B post-training improve patch writing? | [SFT, RFT and GRPO](posttraining/README.md) | [Comparisons](posttraining/results/comparisons.json) |

The E4B experiments used a separate task set and protocol. Their scores cannot establish a head-to-head comparison with the 31B repair study.

## Development

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q -rs
python scripts/eval_harness.py --self-check
```

The self-check exercises all four outcomes in a temporary Git repository. Optional tests use PyTorch or local competition data. See [contributing](CONTRIBUTING.md) for the test boundaries and [reproduction notes](docs/paper.md) for external inputs.

This work began with the Kaggle Gemma 4 Developer Agent paper track. The repair experiments are a follow-up. All reported counts are development evaluations. Code is [MIT licensed](LICENSE) with [separate terms for research artifacts and upstream materials](NOTICE.md).

## Citation

```bibtex
@misc{jiang2026beyondretrieval,
  title        = {Beyond Retrieval: Code-Graph Fidelity, Patch Localization, and Evaluation Reliability in Repository-Level Coding Agents},
  author       = {Jiang, Yifan},
  year         = {2026},
  howpublished = {Kaggle, Gemma 4 Developer Agent competition, paper track}
}
```
