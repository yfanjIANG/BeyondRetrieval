# Beyond Retrieval

**What goes wrong after a coding agent finds the right file?**

[**Explore the 32 issues**](https://yfanjiang.github.io/BeyondRetrieval/) · [Research note (PDF)](study/BeyondRetrieval.pdf) · [Original paper](paper/beyond_retrieval.pdf) · [Task records](results/repair.csv) · [Reproduction guide](docs/paper.md) · [CI](https://github.com/yfanjIANG/BeyondRetrieval/actions/workflows/ci.yml)

On `httpx_3672`, Gemma 4 31B wrote an edit that matched no text in the source file. The second edit applied but failed a local check. The third passed the hidden tests. On `rich_3944` and `rich_4076`, the agent also got past the editing error, only to submit a patch that still failed.

I wanted to know how often those extra attempts paid off. I gave the model the target files up front and ran the same 32 issues under four settings. The reference edits and grading tests stayed hidden.

[![Outcome of each issue under four settings. At 16K, repair recovered three issues without losing an existing pass.](study/overview.png)](https://yfanjiang.github.io/BeyondRetrieval/)

## What changed on the eight misses?

At 16K, four single attempts failed before testing. Repair got all four to run, but only two passed. Of the four that already ran and failed tests, one recovered. **All 24 original passes held up.** The loop spent 36.8% more tokens across the batch. Three wins and zero losses give an exact paired *p* of 0.25.

The 8K comparison recovered six tasks with a different version of the loop. The cap applies to each response, so neither comparison holds total compute fixed.

[Inspect the eight cases](docs/repair.md) · [Read the repair loop](scripts/agent_v2.py) · [Check the grader](scripts/eval_harness.py)

## Can training improve the first attempt?

In a separate study I trained Gemma 4 E4B to write a patch in one turn. The evaluation covered 43 tasks from 15 repositories absent from training, with eight samples per task and model. I compared each checkpoint with the base model run in the same session.

![On unseen repositories, supervision on 31B trajectories lost 8.7 percentage points. Intervals for RFT and both GRPO checkpoints cross zero.](study/transfer.png)

The average hides some turnover. After 20 GRPO steps, the number of passing samples went up on **8 issues**, fell on **12**, and stayed the same on **23**. The differences cancel across 344 samples per arm. Individual changes can reflect sampling noise. [Inspect the paired counts](https://yfanjiang.github.io/BeyondRetrieval/#train).

The largest shift was a drop after fine-tuning on the larger model’s trajectories. After 20 GRPO updates, both arms averaged 48.3%. The interval still spans roughly six points in either direction. [Training protocols and stopping decisions](posttraining/README.md) · [Comparison data](posttraining/results/comparisons.json)

## How this started

The [original paper](paper/paper.md) audited the competition’s code graph. Rebuilding it raised one-hop reach from 20 to 40 of 58 reference symbols, but added just one task beyond the original graph combined with text search. A second finding motivated the patch experiments. On 37 tasks solved by 31B, E4B touched a file from the passing patch in 66 of 74 runs. Yet 12 of its 20 first-run failures missed lines that 31B changed.

## Reproduce the figures

From the repository root, run the checks first. They use Python 3.10+ and saved records. Figure generation additionally needs Matplotlib 3.8+.

```bash
python -m scripts.verify_results
python study/build.py
python study/explorer.py --check
python study/overview.py
```

The first command verifies graph counts, 128 task outcomes, token totals and exact paired tests. The remaining commands rebuild the PDF and figures and verify the explorer against both studies. Run `python study/explorer.py` to refresh its data. Open [the HTML file](docs/index.html) locally or use the [live viewer](https://yfanjiang.github.io/BeyondRetrieval/). [The full protocol](docs/repair-protocol.md) covers live evaluation and external inputs.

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
