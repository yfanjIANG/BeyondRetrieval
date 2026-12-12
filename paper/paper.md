# Beyond Retrieval

### Code-Graph Fidelity, Patch Localization, and Evaluation Reliability in Repository-Level Coding Agents

## Abstract

We audit the code-graph tools, patch-location agreement and evaluation validity of the Gemma 4 Developer Agent harness. On 20 commits from two repositories, the supplied graph drops relation types, mirrors every edge and omits async definitions. Seeded from 58 reference-patch symbols, it reaches another patch file for 20 seeds, against 30 for `grep`; their union adds eight seeds but no task beyond `grep`. Our rebuilt graph reaches 40/58 seeds alone, yet adds only three seeds and one task to that union, and no agent ran with it. On 37 separate tasks that 31B solves, E4B edits a file of 31B's passing patch in 66/74 runs, but 12 of its 20 first-run failures miss lines 31B changed. Reference-derived scope hints give 12/32 solves in both arms and newly target a hinted scope on only two tasks. Agents often skip prompted verification, grader controls miss runtime failures in the agent's sandbox, and unchanged runs flip 11/44 outcomes. These checks are cheap, and we argue they should precede any claim that a repair aid helps under a fixed budget.

## 1. Introduction

A repository graph can return the right code while the agent still fails to fix the bug. Crediting a graph aid therefore takes three checks: the representation answers the queries it advertises, those queries find what `grep` would not at comparable cost, and the agent turns the results into passing patches.

We run these checks in the Gemma 4 Developer Agent competition, where open-weight models edit repositories under fixed budgets and hidden tests grade the patches. Work on graph-based systems and AST search argues for structural navigation [4–7, 19]. We ask what the usual measurements show once lexical redundancy, edit granularity and feedback validity are examined separately.

We audit and rebuild the supplied graph on hard public tasks, then study patch-location agreement and interventions on a separate development set (Figure 1). Our contributions are:

- **A tool-contract and retrieval audit.** We document silent omissions and ambiguous lookups, rebuild the graph, and measure the seeds and tasks it adds beyond `grep` and the files each query returns.
- **A retrospective patch analysis.** On tasks 31B solves, 12/20 first-run E4B failures miss lines 31B changed, ten inside a file its patch edits. A scope hint rarely changes which scopes the agent edits.
- **An execution and feedback audit.** We check whether agents follow verification instructions, find runtime failures that grading controls cannot see, and measure run-to-run variation.

Scripts, per-task evidence and pre-launch decision rules are released with the paper [25].

![Figure 1](figures/fig1_overview.png)
*Figure 1. The four measurements and their task populations. Top: offline graph diagnostics on T14. Bottom: patch and evaluation evidence on OOD-45. The panels are separate studies, not a causal pipeline, and a correct fix need not match the passing patch we compare against.*

## 2. Setup and Measurement Validity

**Agent and models.** The harness uses swegemma 0.2.11 and adk_submission 0.2.13: one ADK agent with nine tools (six basic, three code-graph), 8 minutes and 28 tool calls per task, 240 s per command, 80 turns, 8,192 output and 4,096 thinking tokens. The 31B baseline is a byte-identical copy of a public agent [20] whose prompt discourages graph tools. E4B changes only the model: Gemma 4 31B (dense, 30.7B parameters) versus E4B (4.5B effective), both QAT w4a16 [18]. The solve-rate gap between them therefore reflects the model, not graph use.

**Task sets.** OOD-45 [21], version 4, supplies 44 usable fixes from 16 Python repositories, merged after Gemma 4's release. The median reference fix changes six source lines; 3/45 span several files. T14 contains 20 hard public FastAPI and rich tasks selected before agent runs by reference-patch size. Its graph study uses 58 changed-symbol seeds from 16 multi-file tasks. On OOD-45, the issue names a file of 31B's passing patch, by path or file name, for 31/37 tasks; on T14 it names a reference file for 0/20. T14 thus tests cross-file retrieval; OOD-45 is mostly single-file repair.

**Measures.** A graph query *reaches* if, seeded from a reference-patch symbol, it returns another source file changed by that patch; cost is the number of other files returned. Task coverage means at least one seed reaches, not that all required files are found. Patch-location agreement measures overlap between an agent's final edits and a passing patch at file or base-line level. Resolution means passing grader tests.

**Controls and runtime.** Empty patches fail and reference patches pass on every compared task, but both controls run in the grading sandbox. The agent's sandbox lacked the task runtime: in the first E4B run, 24/27 bare `pytest` calls failed. Of 30 runs that tested after their last edit, 26 saw a failure; seven still passed grading. We therefore treat pre-fix runs as observational and run interventions with a per-sandbox `pytest` launcher. In that corrected-runtime session, 21/29 final checks passed and 15 of those runs resolved, against 1/8 after a failing check. Solve totals stay at 18/44 across the two sessions, so this association does not show that the launcher helped. Agent-side controls should also run the target tests through the agent's own tool on base and reference-patched code.

**Comparison protocol.** Paired arms share tasks, order and harness within a session unless noted. Candidate decision rules were logged before launch [17]; rules and commit times are in the resource's `preregistration.md` [25]. Graph repairs and patch-overlap analyses are exploratory. We report 95% Wilson or Clopper–Pearson proportion intervals, Wald paired-difference intervals, exact McNemar tests for paired outcomes and task-level sign tests for graph comparisons. Agent wins:losses count discordant solve outcomes; graph wins compare reaching-seed counts within each task.

## 3. Code-Graph Fidelity and Incremental Retrieval

**RQ1:** What does the provided graph represent, and what coverage does it add beyond lexical search?

**Representation audit.** On 20 T14 commits, every one of 18,790 non-containment package edges has a reverse edge, and all are labelled `calls`. Against our source-based `ast` approximation, 59–86% correspond to calls and 11–22% to inheritance; 3–19% match no parsed relation, while imports and non-call references are almost absent (under 1%). With every edge mirrored and labelled `calls`, the labels cannot answer questions about edge direction or type.

FastAPI's async definitions are missing (0/276), yet a query for a missing symbol returns `status: ok`. The organizers acknowledge this and state that no hidden task changes an async function [22], so it cannot explain hidden-set scores. A bare dunder lookup silently picks one class's method, the wrong class in 16/20 cases. Both are tool-contract defects; whether they hurt repair is a separate question.

**Lexical baseline and union.** From the same 58 reference-derived seeds, one neighbor query reaches another patch file for 20, similarity search for 21, and `grep` for 30. For dunder methods, `grep` searches the class name. Neighbor queries beat `grep` on two tasks and lose on seven (sign test p = 0.18), so the seed-level deficit is not significant at the task level. Their union reaches 38/58 seeds, eight more than `grep`, but no task beyond `grep`'s 11/16.

**Diagnostic rebuild.** We rebuild graphs with async nodes, typed directed edges and class-scoped dunder lookup, and query neighbors in both directions. Resolved calls alone reproduce the provided graph's reach seed for seed (20/58). Non-call symbol-reference edges raise reach to 29/58, and letting dunder seeds query their class raises it to 40/58. This variant beats `grep` on eight tasks and loses on none (sign test p = 0.008), though we chose variants sequentially. The gains cannot come from edge types or direction, which no evaluated query uses.

Added to the original graph–`grep` union, the rebuilt graph lifts reach from 38 to 41 seeds and from 11 to 12 tasks, mostly within tasks already covered. Queries return on average 1.47 other files (original), 4.53 (`grep`) and 5.74 (rebuilt); these are measured costs, not matched budgets. Whole-package retrieval reaches 43/58 at 30.59 files, and two-hop queries likewise buy coverage with more files (Fig. 2).

![Figure 2](figures/fig2_graph_study.png)
*Figure 2. Provided graph versus source-based parse; definition coverage and name resolution; retrieval reach versus other files returned. Queries use 58 reference-patch seeds from 16 multi-file T14 tasks. Open markers: two hops. Seed-level Wilson intervals are descriptive; tests in the text use tasks.*

**Scope.** No agent ran with the rebuilt graph. Its seeds come from the reference patch, so this diagnostic uses privileged information and neither estimates nor bounds online utility. On T14, 31B resolves only 2/20 tasks and edits every reference source file in 1/16 multi-file tasks, a stricter measure than the any-file agreement used for OOD-45.

## 4. Patch Localization and Verification

**RQ2:** How closely do E4B edits overlap successful patches, and does a scope-location hint help?

**Scale comparison.** Before the launcher fix, 31B resolves 37/44 tasks and E4B 18/44 and 15/44 in separate sessions; the first E4B–31B comparison has McNemar p = 2×10⁻⁵.

On the 37 tasks 31B solves, E4B edits a source file of 31B's passing patch in 66/74 runs (89%), and 30 runs resolve. All eight runs that miss the file fail, four with empty patches. Most of these fixes are single-file. On the six tasks whose issue names no such file, agreement is still 12/12 runs, though the subgroup is small.

In the first E4B run, 13/17 patches covering every base-file line 31B changed resolve, against 4/14 covering part of them or editing 11–485 lines away; six other runs fail (Fig. 3a). Of its 20 failures, 12 fall short of 31B's changed lines (10 same-file, two other-file), four have full coverage, two overwrite the module and two make no source edit. The association is retrospective and uses one passing patch; four passes without full coverage show that other correct fixes exist.

**Oracle intervention.** On the first 32 tasks, the hint appends the reference patch's files and enclosing scopes (functions/classes, or module level), without line locations. Both arms solve 12/32 (3:3; paired 95% interval −4.8 to +4.8 tasks). Each arm edits a hinted scope in 25 runs, with 23 tasks in common. Only two tasks newly match a hinted scope under the hint, both failing; four of the six discordant outcomes occur where both arms edit a hinted scope. Of 14 hint-arm failures inside a hinted scope, ten edit every hinted scope. Of the two baseline-only matches, one becomes unclassified under the hint and one rewrites the module.

Scopes are matched against parsed or reconstructed base-file context; unplaced regions stay unmatched [25]. The coarse hint barely changes where the agent edits (Fig. 3b). With a wide interval and no line hints, whether finer guidance helps remains open.

![Figure 3](figures/fig3_decoupling.png)
*Figure 3. (a) Final-patch line agreement and grading on 37 OOD-45 tasks 31B solves, first E4B run. (b) The separate 32-task scope-hint comparison: targeting changes on few tasks, and the equal solve totals hide three wins and three losses. Scope counts use any hinted scope, not every scope.*

**RQ3:** Were prompted verification procedures executed, and did they improve outcomes?

Verify rules add two edit rules and ask for verification after editing. In the fixer–reviewer loop, a fixer without `submit_patch` hands off to a reviewer told to run checks before submitting. With the launcher fix, baseline, verify rules and reviewer loop resolve 18, 17 and 14 of 44 tasks (Table 1): differences of −1 (5:6; 95% interval −7.5 to +5.5 tasks) and −4 (5:9; −11.2 to +3.2). Neither meets our logged adoption rule: at least six wins without losses, or eight with at most two.

Verify rules raise the number of runs testing after their last edit from 29 to 37, yet 14 runs submit after a failing check. The reviewer calls a tool in only 21/44 runs, and 23 patches are submitted after a failing check. We therefore tested verification that agents were asked to run and often skipped; enforced verification remains untested. The loop also had a 5-minute cap instead of 8 minutes; it stopped one run, on a task the baseline also fails, and no baseline run reaches five minutes. The shorter budget is still part of the intervention.

*Table 1. Within-session E4B comparisons using the launcher fix. Rows 1–3: D19, 44 tasks; rows 4–5: D24, first 32 tasks. Last two rows: separate pre-fix evaluations D18 and D13, contextual only. D identifies evaluations; A identifies reusable agent configurations. Calls and Time are per-task means; SynErr counts runs with a SyntaxError, not necessarily the final grading failure; Empty counts empty patches.*

Configuration (ID) | Resolved | Calls | Time (s) | SynErr | Empty
---|---|---|---|---|---
E4B baseline, D19 (A18) | 18/44 | 10.2 | 110.5 | 6 | 0
verify rules (A20) | 17/44 | 11.0 | 124.4 | 6 | 1
fixer–reviewer, 5-min (A23) | 14/44 | 12.5 | 148.1 | 6 | 3
oracle hint, D24 (A27) | 12/32 | 7.6 | 103.2 | 4 | 1
baseline, D24 (A18) | 12/32 | 8.5 | 113.7 | 2 | 2
E4B baseline, D18 | 18/44 | 9.7 | 98.9 | 2 | 3
31B baseline, D13 | 37/44 | 17.8 | 236.3 | 5 | 1

## 5. Repeatability and Limits of Interpretation

**RQ4:** How much confidence can these comparisons support?

**Noise model.** With independent outcomes and fixed task success probabilities $p_i$, two unchanged solve totals satisfy $\mathbb{E}[(S_1-S_2)^2]=2\sum_i p_i(1-p_i)=\mathbb{E}[F_\Delta]$, where $F_\Delta$ counts task flips. We estimate $\sigma_\Delta=\sqrt{F_\Delta}$ and $\mathrm{MDE}(r)=(z_{1-\alpha}+z_{1-\beta})\sigma_\Delta/\sqrt{r}$ for $r$ runs per arm and normal quantiles $z$.

**Observed repeatability.** Two unchanged E4B runs before the launcher fix disagree on 11/44 outcomes (25%, 95% CI 15–39%; κ = 0.47; Fig. 4). At one-sided α = 0.05 and 80% power, MDE(1) = 8.2 tasks (6.3–10.4 across the flip-rate interval) and MDE(8) = 2.9. These planning estimates rest on one pre-fix pair. Three corrected-runtime runs on 32 shared tasks flip 8, 10 and 4 outcomes pairwise; the pairs share runs, so we do not refit MDE to them. Under a beta-binomial model fitted to the pre-fix pair, the logged adoption rule fires in 2.1% of null replications and 48.6% under a simulated expected gain of eight tasks from a common logit shift across tasks [25]. A real eight-task gain would fail the rule about half the time, so rejecting an intervention is weak evidence that it does not help.

![Figure 4](figures/fig4_reliability.png)
*Figure 4. (a) Eleven discordant tasks between unchanged pre-fix E4B runs. (b) Conditional normal-approximation MDE from that pair, alongside an external 31B public-submission estimate [24]. Curves are planning references for their own populations, not the measured power of the post-fix interventions.*

The graph audit covers two repositories and uses an approximate static parser. Its rebuild variants are exploratory, its seeds use reference information, and online repair benefits are untested. The localization study uses a different task set, keeps only tasks 31B solves, and examines final patches rather than navigation traces. The oracle study is one paired run in which targeting barely moved. Only E4B's baseline variability is replicated. None of this ranks repair bottlenecks causally.

## 6. Related Work

RepoGraph [4], CodexGraph [5], LocAgent [6], AST search [7] and typed program graphs [19] use code structure for retrieval, navigation or repair. We instead audit the representation and measure what it adds over lexical search, and separate coarse location agreement from line-level edits for a small model under a fixed budget.

SWE-bench [1] supplies test-based evaluation; SWE-agent [2] and Agentless [3] offer different repair interfaces. Benchmark-validity studies [8, 9] ask what a passing test establishes; our runtime audit also asks whether the feedback the agent sees is valid. Trajectory training [10] and small-model SWE studies [11] change the model and complement our audits; the external model comparison [23] uses a different budget and task set. Work on error bars [12], power [13], leaderboard overfitting [14, 15] and agent evaluation [16] informs how we report replication and uncertainty.

## 7. Conclusion

Rebuilding the graph doubles its offline standalone reach (20/58 to 40/58) but adds only one task to the graph–`grep` union. On tasks 31B solves, E4B usually edits a patch file, yet most first-run failures miss changed lines. Grading controls can pass while the agent's test runtime is broken. We recommend reporting retrieval cost and the tasks a tool adds over `grep`, checking whether verification ran, and sizing replications to a stated effect. Online benefits of the rebuilt graph and enforced verification remain untested.

## References


[1] Jimenez et al. SWE-bench. ICLR 2024, arXiv:2310.06770

[2] Yang et al. SWE-agent. NeurIPS 2024, arXiv:2405.15793

[3] Xia et al. Agentless. arXiv:2407.01489

[4] Ouyang et al. RepoGraph. ICLR 2025, arXiv:2410.14684

[5] Liu et al. CodexGraph. arXiv:2408.03910

[6] Chen et al. LocAgent. arXiv:2503.09089

[7] Zhang et al. AutoCodeRover. ISSTA 2024, arXiv:2404.05427

[8] Aleithan et al. SWE-Bench+. arXiv:2410.06992

[9] Wang, Pradel, Liu. Are "Solved Issues" in SWE-bench Really Solved Correctly? arXiv:2503.15223

[10] Pan et al. SWE-Gym. ICML 2025, arXiv:2412.21139

[11] Kon et al. SWE-Protégé. arXiv:2602.22124

[12] Miller. Adding Error Bars to Evals. arXiv:2411.00640

[13] Card et al. With Little Power Comes Great Responsibility. EMNLP 2020

[14] Blum, Hardt. The Ladder. ICML 2015

[15] Roelofs et al. A Meta-Analysis of Overfitting in Machine Learning. NeurIPS 2019

[16] Kapoor et al. Holistic Agent Leaderboard. ICLR 2026, arXiv:2510.11977

[17] Nosek et al. The Preregistration Revolution. PNAS 2018

[18] Gemma Team. Gemma 4 Technical Report. arXiv:2607.02770

[19] Allamanis, Brockschmidt, Khademi. Learning to Represent Programs with Graphs. ICLR 2018, arXiv:1711.00740

Kaggle sources:

[20] W. E. Henao. Gemma 4 Agent: Budget-Fit Single Agent. Kaggle notebook V5. https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent?scriptVersionId=355310852

[21] R. Stachlewski Palma. OOD-45: Leakage-Audited Bug-Fix Tasks for Gemma 4. Kaggle dataset. https://www.kaggle.com/datasets/rodrigospalma/ood45-bugfix-split

[22] E. Markowitz (host). Note on Code Graphs for Async Functions. https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745998

[23] D. Gluzdov. 31B vs 12B vs E4B with the same agent files: a local comparison. https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974

[24] D. Gluzdov. Gemma 4: Public Agent Ideas and Evidence. Kaggle notebook. https://www.kaggle.com/code/dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence?scriptVersionId=360509626

This paper's resource:

[25] Code and evidence. Kaggle dataset. https://www.kaggle.com/datasets/jyifan/beyond-retrieval-code-and-evidence
