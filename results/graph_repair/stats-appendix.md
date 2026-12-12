# Statistics appendix: repaired code graph

All numbers from `summary.json`, `rows.json` and `report_stats.json` in this folder.

## Units and populations

- Unit: one seed symbol, i.e. a class, function or method that the reference patch changes, exists at the base commit, and sits in a task whose patch changes at least one other existing source file.
- **paired_58**: the 58 seeds that are nodes in the original graph (same population as `runs/graph_tools/summary.json` `reach`), so original, grep and repaired results pair symbol by symbol.
- **paired_without_dunder** (39): the same set without dunder methods, for which the grep baseline searches the class name.
- **all_seeds_incl_async** (63): adds the 5 async seeds that the original graph lacks; grep and original results are not paired there.
- Seeds within a task are dependent; task-level counts are reported alongside.

## Outcome and cost

- Reach: one query from the seed returns at least one other source file of the same patch.
- Cost: number of distinct other source files the query returns.
- Chance: for each seed, P(at least one target file among n files drawn at random from the commit's other source files), with n = the query's own file count; summed over seeds = expected reach by chance.

## Results (K = 3 unless noted)

| Query | Reach / 58 | Wilson 95% | Mean files | Chance | vs grep (graph-only : grep-only, exact McNemar p) | vs original (new : lost, p) |
| --- | --- | --- | --- | --- | --- | --- |
| original graph | 20 | 0.24–0.47 | 1.47 | 2.6 | 8 : 18, 0.076 | — |
| grep | 30 | 0.39–0.64 | 4.53 | 6.1 | — | — |
| R1 calls | 20 | 0.24–0.47 | 1.22 | 2.2 | 8 : 18, 0.076 | 0 : 0 |
| R2 + attr | 21 | 0.25–0.49 | 2.57 | 3.2 | 9 : 18, 0.12 | 1 : 0, 1.0 |
| R3 + inherits, imports | 21 | 0.25–0.49 | 2.69 | 3.4 | 9 : 18, 0.12 | 1 : 0, 1.0 |
| R4a + resolved refs | 25 | 0.31–0.56 | 3.36 | 4.5 | 11 : 16, 0.44 | 5 : 0, 0.063 |
| R4 + ambiguous attr refs | 29 | 0.38–0.63 | 3.79 | 5.3 | 11 : 12, 1.0 | 9 : 0, 0.0039 |
| R5 + dunder seeds query their class | 40 | 0.56–0.79 | 5.74 | 8.0 | 11 : 1, 0.0063 | 20 : 0, < 10⁻⁵ |

- Holm-adjusted p vs grep over the six variants (58 seeds): R5 0.038; all others ≥ 0.38.
- Without dunder methods (39): original 18, grep 18, R4 = R5 = 27 (10 : 1 vs grep, p = 0.012, Holm 0.070); R4a 23.
- R5 by K: K = 1 reach 40, 4.33 files, chance 6.4; K = 3 40, 5.74, 8.0; K = 10 40, 5.76, 8.0.
- Task level (16 tasks reached by any seed): original 10, grep 11, R1 10, R2–R4a 11, R4 12, R5 12.
- D14 replay (10 runs that missed a patch file): R5 names a missed file in 6, grep 5, R5-but-not-grep 1.
- Original graph symmetry: 5,962/5,962 (FastAPI) and 12,828/12,828 (rich) non-containment package edges have their reverse.
- Original edges classified by the typed graph (non-containment package pairs in both directions, as in the symmetry check, summed over commits): FastAPI 5,962 — calls forward 29.7%, reversed 29.7%, inherits 21.6%, reference 0.3%, none 18.7%; rich 12,828 — forward 43.1%, reversed 43.1%, inherits 10.8%, reference 0.6%, none 2.5%; imports 0 in both. (Corrected 2026-10-24: the first version kept child-to-parent containment pairs and labelled them "reference".)
- Connectivity of changed symbols (typed edges, no containment): 4/13 tasks fully connected (original 1/13).

## Multiple comparisons and design history

Six variants against grep; Holm adjustment reported. R4a and R5 were added after R1–R4 had been run, R5 to give dunder seeds the same class-level lookup that grep already gets. Treat all results as exploratory.

## Blockers and limits

- No agent run uses the repaired graph; utility for an agent is bounded by the D14 replay only.
- The typed graph is a static, name-based approximation; resolution errors would add or remove edges.
- Two repositories; generality to other codebases is untested here.
