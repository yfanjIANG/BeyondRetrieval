# Repaired code graph on the 20 T14 commits (2026-10-23, offline, no GPU)

Data: the 20 T14 base commits in `data/repos/` (FastAPI 10, rich 10), the competition graphs in `data/graphs/`, and the seed symbols, grep baseline and original-graph results in `runs/graph_tools/symbols.json`. The D14 replay uses `runs/d14/failure_analysis/runs.json`. No new downloads.

Reproduce:
```
python3 -I analysis/graph_repair.py . runs/graph_tools/symbols.json runs/d14/failure_analysis/runs.json results/graph_repair runs/graph_tools/summary.json
uv run --with matplotlib python -I analysis/graph_repair_report.py results/graph_repair
```

## Question

The original audit (`runs/graph_tools/`) found that the provided graph lacks async definitions, misresolves bare dunder names, and reaches other patch files no more often than one `grep`. Does a graph that repairs these defects reach more, and is any gain more than returning more files?

## What we built

From the base-commit source we parse every package-source file (same file rule as the original audit) and build nodes for modules, classes, functions and methods, async included, with the same dotted ids. Edges are typed and directed: `contains`, `calls` (resolved through module scope, imports and `self`/`cls`), `attr` (unresolved `x.name(...)` linked to every method of that name when at most K share it; dunders excluded), `inherits`, `imports`, `refs` (non-call uses of resolvable definitions) and `attr_refs` (the ambiguous attribute form). A query returns all neighbours over the chosen types, both directions. Variants add edge types cumulatively (R1 to R4); R5 also lets a dunder-method seed query its class, which is what the grep baseline already does (it searches the class name for dunder methods). K = 3 is the main setting; K = 1 and 10 are sensitivity checks.

## Findings

1. **The original graph stores every relation in both directions.** All 18,790 non-containment package edges (FastAPI 5,962, rich 12,828, summed over commits) have their reverse in the graph. Edge direction therefore carries no information. The earlier statistic "43.7–50.7% of edges point caller→callee" (`runs/graph_tools/analysis-report.md` §8) is a consequence of this symmetry, not a separate defect.
2. **In typed terms, the original `calls` edges are mostly calls and inheritance** (Figure 2): calls in either direction (FastAPI 59%, rich 86%), inheritance (22%, 11%), non-call references (0.3%, 0.6%), and edges with no relation in our typed graph (19%, 2.5%). No original edge corresponds to an import. (Corrected 2026-10-24: the first version also counted child-to-parent containment pairs, which it labelled "reference"; shares are now over the same 18,790 non-containment package edges as the symmetry check.)
3. **A correctly resolved call graph reproduces the original's reach exactly.** R1 reaches 20/58 seeds, the same 20 as the original graph (0 gained, 0 lost).
4. **References add reach; scoping dunder seeds to their class adds most** (Figure 1). On the 58 paired seeds: R4 (all typed edges) 29/58; R5 40/58 against grep 30/58 (11 vs 1 discordant, exact McNemar p = 0.0063; Holm over six variants p = 0.038) and against the original 20/58 (20 vs 0).
5. **The gain is not a cost artifact.** R5 returns 5.7 other files per query at K = 3 and 4.3 at K = 1 (grep 4.5, original 1.5) with the same 40/58 reach; random files of the same count would reach about 6–8 seeds.
6. **At task level the gain is small.** Over the 16 multi-file tasks: original 10, grep 11, R5 12. Most new reach is within tasks grep already reaches.
7. **Agent-level counterfactual: little change.** In the 10 D14 runs that missed a patch file, R5 names a missed file in 6 (grep 5; R5-but-not-grep 1).
8. **Async definitions:** all 5 changed async symbols are nodes in the repaired graph and all 5 reach another patch file under R4/R5 (1/5 under R1). Hidden tasks change no async function (organizers), so this matters only for the public split.
9. Changed symbols are more connected: 4/13 tasks fully connected in the typed graph (original 1/13).

## What changed in our understanding

- The provided graph's direction problem is a storage choice (symmetric edges), not a parsing error.
- Its navigational ceiling matches a resolved call graph. The reach gap to grep came from missing reference edges and, mostly, from dunder methods being queried without their class.
- Repairing these lifts symbol-level reach above grep at similar cost, but barely changes task-level reach or the D14 counterfactual. This is consistent with the paper's thesis that cross-file localization is not the main constraint.

## Limits

- Exploratory: variants R4a and R5 were added after seeing R1–R4; Holm correction is reported, but the design was not pre-registered.
- Seeds are the reference patch's changed symbols (oracle seeds), so reach is an upper bound on in-run utility.
- Two repositories, 20 commits, 58 dependent symbols in 16 tasks; the typed graph is our static approximation (name-based resolution, K cap), not ground truth.
- No agent was run with the repaired graph; the D14 replay is a counterfactual on recorded runs.
