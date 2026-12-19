# The eight edits that failed at 16K

[Research note](../study/BeyondRetrieval.pdf) · [All task records](../results/repair.csv) · [Full protocol and commands](repair-protocol.md)

A patch has to clear two hurdles. The harness must turn a response into an edit that applies to the checkout. Then the edited code has to pass grading. A retry can fix the first problem without fixing the second.

## Same prompt, different opportunity to retry

Gemma 4 31B received the issue and source windows for the files changed by the reference fix. The baseline returned one answer. The [repair policy](../scripts/agent_v2.py) could use edit errors and local test feedback, compare failures with the unchanged checkout and retain a candidate across attempts. The [grader](../scripts/eval_harness.py) saw the hidden tests separately.

Of 47 candidate tasks, 32 passed both controls. The reference patch had to pass and the empty patch had to fail. Missing test dependencies and timeouts accounted for the exclusions. The sample includes 21 development cases selected for discrimination and 11 held-out cases. It measures patch synthesis given locations, so it says little about a model’s ability to find those locations.

## Task-by-task comparison

These are all the single-attempt misses at 16,384 tokens per response. The other 24 tasks passed under both policies.

| Task | Single attempt | Repair v2.1 |
| --- | --- | --- |
| httpx_3672 | Edit did not apply | **Passed** |
| rich_3521 | Parse error | **Passed** |
| rich_4075 | Failed tests | **Passed** |
| rich_3944 | Parse error | Failed tests |
| rich_4076 | Edit did not apply | Failed tests |
| fastapi_14616 | Failed tests | Failed tests |
| rich_3938 | Failed tests | Failed tests |
| rich_3942 | Failed tests | Failed tests |

The clearest example of a change in behavior is `rich_4075`. The first patch already applied and the response was well under the cap. A traceback from a local test led to a revised edit that passed hidden grading. In contrast, `rich_3944` moved from a truncated response to a runnable but incorrect patch. Counting only valid edits would give both repairs the same credit.

![Breakdown by final outcome and total tokens for the four policies](../study/repair.png)

## What did the retries cost?

| Cap | Single → repair | Held-out passes | Attempts | Total tokens | Exact paired p |
| --- | --- | --- | --- | --- | --- |
| 8,192 | 19 → 25 | 5 → 7 of 11 | 32 → 54 | 279,633 → 484,760 | 0.03125 |
| 16,384 | 24 → 27 | 7 → 9 of 11 | 32 → 41 | 313,024 → 428,134 | 0.25 |

The comparisons pair outcomes by issue. No baseline pass was lost within either cap. The exact two-sided tests use the discordant pairs only. Both the cap and the policy version changed between rows, so the difference between rows cannot isolate a token-limit effect.

The most useful missing control is a set of independent retries under the same total token allowance as the feedback loop. It would show how much of the observed recovery comes from using the previous failure.

## Check the results

Run `python -m scripts.verify_results` at the repository root. The [8K log summary](../runs/ab_gemma4_31b_aistudio/ab_analysis_report.md) and [16K log summary](../runs/ab_gemma4_31b_aistudio_16k/ab_analysis_report.md) contain the aggregate counts. The [protocol appendix](repair-protocol.md) preserves the original calibration notes, detailed traces and live commands. The [E4B training study](../posttraining/README.md) uses a separate set of repositories and a single-turn protocol.
