# Figure catalog: repaired code graph

## figures/figure-01-reach-vs-cost.png
- Purpose: show whether a repaired graph reaches more patch files only because it returns more files.
- Data: `summary.json` `paired_58` (original, grep, R1–R5 at K = 3).
- Plotted: x = mean other source files returned per query; y = share of 58 seeds that reach another patch file (dot, Wilson 95% bar); x marks = expected reach of random files at the same count.
- Observation: R1 sits on the original graph; R5 lies well above grep at about 1.2 more files per query, and every method is far above its chance mark.
- Interpretation checklist: the chance marks rise with cost; the R5 gain over grep (10 seeds) exceeds the chance difference (about 2); seeds are dependent within tasks.
- Caveat: exploratory variants; oracle seeds.

## figures/figure-02-original-edge-composition.png
- Purpose: show what the single `calls` label of the provided graph actually encodes.
- Data: `summary.json` `original_edges_in_typed_terms`.
- Plotted: share of the original graph's non-containment package edge pairs that correspond, in the typed graph, to a call (forward or reversed), inheritance, a non-call reference, an import, or no relation.
- Observation: calls in both directions in equal measure (the graph is symmetric), plus inheritance; non-call references are under 1%; 19% of FastAPI edges match no typed relation.
- Caveat: classification depends on our resolver; "no typed relation" may include references the resolver misses.
