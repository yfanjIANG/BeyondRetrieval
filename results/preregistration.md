# Pre-registration record

The decision rules behind the paper's "recorded" or "pre-registered" comparisons, as they stood when each run was
launched. Each rule was written in the project's experiment log (`EXPERIMENTS.md`, kept in Chinese) and committed to
the author's version-controlled repository before the run started. The quotations below are verbatim from the commit
named; the English renderings are ours. Commit hashes refer to that private repository; the Kaggle notebook versions
named in each row carry Kaggle's own timestamps. Times are UTC.

| Run (paper) | Rule committed | Launch | Result committed |
|---|---|---|---|
| D19: A18, A20 (verify rules), A23 (fixer–reviewer), 44 OOD-45 tasks (§3.3, Table 1) | `2ae27f5`, 2026-10-23 00:18 | Kaggle Version 28; "started" committed in `0d3e583`, 2026-10-24 04:30 | `67e4c05`, 2026-10-24 14:20 |
| D23: A18 vs A24 (LoRA), first 32 tasks (§3.3, Table 1) | `46add4b`, 2026-10-25 00:48 (with the offline notebook build) | Kaggle Version 34; "started" committed in `29b4434`, 2026-10-25 00:58 | `bd2e9a8`, 2026-10-25 15:14 |
| D24: A18 vs A27 (oracle hint), first 32 tasks (§3.2, Table 1) | `770e40a`, 2026-10-26 16:14 (with the offline notebook build) | Kaggle Version 35; "launched" committed in `431746f`, 2026-10-26 16:18 | `7499291`, 2026-10-26 19:03 |

For D23 and D24 the rule and the notebook were committed together, and the run was launched from that notebook,
so the rule precedes the launch. The D24 plan was drafted on 2026-10-26 from 15:47 UTC, after the user's request at
15:43 UTC. (The experiment log first gave Version 35's start as "~14:35 UTC"; that was a mislabel, corrected on
2026-10-27 in `EXPERIMENTS.md` and `runs/d24/version35_log_extract.txt` to 16:14–16:18 UTC from these commits.)

## D19 (verify rules and fixer–reviewer loop vs the E4B baseline)

Rule in force at launch (`2ae27f5`, section "D19 修订"; unchanged in `2e1bfa6` and `0d3e583`):

> 1. 主判定：44 题配对，不退步赢 ≥ 6 题，或退 ≤ 2 题赢 ≥ 8 题（无效果时误报约 2–5%）。
> 2. 不退步：通过数 ≥ A18 − 3。
> 3. 时间：每题平均 × 1.15 × 120 ≤ 10 h。
> 4. A23 机制：reviewer 至少运行一次的题 ≥ 35/44；有 `FAIL` 后 fixer 改过代码的题数；空补丁提交 0 次。

English: (1) main rule, 44 paired tasks: at least 6 wins with no loss, or at least 8 wins with at most 2 losses;
(2) no regression: solves ≥ A18 − 3 (= 15); (3) time: mean per task × 1.15 × 120 ≤ 10 h; (4) A23 mechanism: the
reviewer runs at least once on ≥ 35/44 tasks; count of tasks where the fixer edits after a `FAIL`; no empty-patch
submissions. The paper reports rule 1 for both variants. Outcome: A20 5 wins, 6 losses; A23 5 wins, 9 losses; A23 also
fails rule 2 (14 < 15) and rule 4 (the reviewer acts on 21/44 tasks).

History: after the D20 replication the log voided this rule for the earlier single-variant plan (`eb0538e`,
2026-10-21 23:59) and restated it for A20 vs A18 80 minutes later (`4dd1af4`, 2026-10-22 01:19), both before D19. The paper's beta-binomial
power check of the rule (§3.4) was computed afterwards and is not part of the registration.

The 5-minute cap of A23 was also recorded before launch (`2ae27f5`, A23 row: "预算 28 次调用 / 5 分钟 / 240 s /
80 turns"), with the risk noted: "5 分钟可能先截掉 reviewer" (the 5 minutes may cut off the reviewer first).

## D23 (LoRA adapter vs the E4B baseline)

Rule (`46add4b`, section D23): "判定（沿用 D19，预先登记）" (decision, as for D19, registered in advance):

> 1. 明显提升：配对不退步赢 ≥ 6 题，或退步 ≤ 2 题赢 ≥ 8 题；
> 2. 不退步：A24 ≥ A18 − 3；

plus a time rule and a serving check. The log also records, before launch, that the adapter saw only 30% of the
sampled data, so a null result speaks for this adapter, not for LoRA. The paper calls the adapter exploratory for that
reason. Outcome: 10/32 vs 10/32, 1 win, 1 loss.

## D24 (oracle localization hint vs the same-session E4B baseline)

Rule (`770e40a`, section "D24", marked "运行前登记", registered before the run):

> - **判定**（运行前登记）：同配置两次运行在这 32 题上翻转 8 题（D19 对 D23，25%），所以单次配对的 σΔ ≈ √8 = 2.83，MDE(1) = 2.4865 × 2.83 = 7.03 题，取整为 8 题。
>   1. 明显提升：A27 ≥ 同场 A18 + 8；
>   2. 没有可测出的提升：A27 ≤ 同场 A18；
>   3. 其余为不确定。

English: two runs of the same configuration flip 8 of these 32 tasks, so σΔ ≈ √8 = 2.83 and MDE(1) = 2.4865 × 2.83 =
7.03, rounded up to 8. (1) clear gain: A27 ≥ same-session A18 + 8; (2) no detectable gain: A27 ≤ same-session A18;
(3) otherwise inconclusive. The same commit lists, as secondary measures, whether the final patch touches a hinted file
and whether the edits fall inside a hinted function. Outcome: 12/32 vs 12/32 (3 wins, 3 losses), rule 2.

## Analyses defined after the runs (marked exploratory or descriptive in the paper)

- The repaired-graph variants of §3.1, chosen sequentially.
- The scope reconstruction behind hint uptake (`hint_uptake.py`): the uptake measure was registered, the method of
  recovering base-file scopes from truncated reads was written after the run.
- The failure-mode counts of the oracle arm and the D18/D20 flip composition (`review_checks.json`).
- The beta-binomial operating characteristics of the D19 rule (§3.4) and the conditional MDE planning estimates.
