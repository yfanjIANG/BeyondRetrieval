"""Two-hop reach and a same-package baseline for the code-graph study.

The one-hop study (graph_repair.py) asks whether one neighbor query from a changed symbol
returns another file of the same patch. Here, on the same 58 seeds (rows.json of
results/graph_repair), we add:
  provided, 2 hops   the harness's own `get_code_neighbors` (swegemma 0.2.11, default
                     max_neighbors 50) on the seed, then on every neighbor it returned, as an
                     agent chaining calls would; cost = other files returned, calls = 1 + neighbors
  repaired, 2 hops   the main repaired variant of graph_repair.py (R5, K = 3) expanded one more hop
  same package       every other source file in the seed file's directory
One-hop results are recomputed first and must match rows.json, so both graphs are queried
exactly as in the one-hop study. Chance is graph_repair.chance for the same number of files.

Usage (from the repository root; needs swegemma, as runs/graph_tools/extract.py):
    python -I analysis/graph_hops.py . results/graph_repair/rows.json \
        runs/graph_tools/symbols.json results/graph_hops.json
"""

import importlib.util
import json
import statistics
import sys
from math import comb
from pathlib import Path
from typing import Dict, List, Set

from swegemma import graph as sg
from swegemma.tools import graph as tools

# graph_repair.py is loaded by path: `python -I` puts no script directory on sys.path.
_spec = importlib.util.spec_from_file_location("graph_repair", Path(__file__).with_name("graph_repair.py"))
gr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gr)

REPAIRED, MAIN_K = "R5 + dunder seeds query their class", gr.MAIN_K


class StubContext:
    """The attributes swegemma.tools.graph reads from a tool context (as runs/graph_tools/extract.py)."""

    def __init__(self, root: Path, repo: str, base_commit: str):
        self.repo, self.task = repo, {"repo": repo, "base_commit": base_commit}
        self.graph_dir, self.embeddings_dir = str(root / "data" / "graphs"), str(root / "data" / "embeddings")
        self.max_stdout_chars = 5000

    def check_budget(self, count_tool_call: bool = True) -> None:
        return None


def provided_neighbors(ctx: StubContext, node: str) -> List[str]:
    """Node ids returned by one call of the harness tool."""
    out = json.loads(tools.get_code_neighbors(ctx, node))
    return [n.split(";", 1)[-1] for n in out.get("neighbors", [])]


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test."""
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0


def main(argv: List[str]) -> int:
    """Recompute one hop, add two hops and the same-package baseline, write the summary."""
    root = Path(argv[1])
    seeds = [r for r in json.loads(Path(argv[2]).read_text()) if r["in_original"]]
    commits = {t["task"]: (t["repo"], t["base_commit"]) for t in json.loads(Path(argv[3]).read_text())}
    rows: List[dict] = []
    for task in sorted({r["task"] for r in seeds}):
        repo, commit = commits[task]
        repo_dir = root / "data" / "repos" / repo.split("/")[-1]
        rg = gr.RepoGraph(repo_dir, commit)
        by_node: Dict[str, list] = {}
        for e in rg.typed_edges(MAIN_K):
            by_node.setdefault(e[1], []).append(e)
            by_node.setdefault(e[2], []).append(e)
        types = gr.VARIANTS[REPAIRED]
        ctx = StubContext(root, repo, commit)
        sg.get_graph(repo, graph_dir=ctx.graph_dir, embeddings_dir=ctx.embeddings_dir, base_commit=commit,
                     use_local_storage=True)
        py = [p for p in gr.git(repo_dir, "ls-tree", "-r", "--name-only", commit).splitlines() if p.endswith(".py")]
        modules = {gr.module_name(p): p for p in py}
        sources = {f for n, f in rg.files.items() if rg.kind[n] == "module"}

        def node_file(node_id: str) -> str:
            parts = node_id.split(".")
            return next((modules[m] for k in range(len(parts) - 1, 0, -1) if (m := ".".join(parts[:k])) in modules), "")

        for r in (s for s in seeds if s["task"] == task):
            others, own = set(r["others"]), r["file"]
            hop1 = provided_neighbors(ctx, r["id"])
            hop2 = {n for x in hop1 for n in provided_neighbors(ctx, x)}
            p1 = {node_file(n) for n in hop1} - {own, ""}
            p2 = (p1 | {node_file(n) for n in hop2}) - {own, ""}
            start = {r["id"]} | ({r["id"].rsplit(".", 1)[0]} if r["dunder"] else set())
            q1 = set().union(*(gr.neighbours(by_node, x, types) for x in start))
            q2 = q1 | set().union(*(gr.neighbours(by_node, x, types) for x in q1)) if q1 else set()
            f1 = {rg.files[n] for n in q1} - {own}
            f2 = {rg.files[n] for n in q2} - {own}
            pkg = {f for f in sources if Path(f).parent == Path(own).parent} - {own}
            row = {"task": task, "id": r["id"], "grep": r["grep"], "n_source_files": r["n_source_files"],
                   "n_others": len(others)}
            for key, files in (("provided_1hop", p1), ("provided_2hop", p2), ("repaired_1hop", f1),
                               ("repaired_2hop", f2), ("same_package", pkg)):
                row[key] = bool(files & others)
                row[f"{key}|files"] = len(files)
                row[f"{key}|chance"] = gr.chance(r["n_source_files"], len(others), len(files))
            row["provided_2hop|calls"] = 1 + len(hop1)
            if row["provided_1hop"] != r["original"] or row["repaired_1hop"] != r[f"{REPAIRED}|k{MAIN_K}"]:
                raise ValueError(f"one-hop result differs from rows.json for {r['id']}")
            rows.append(row)
        print(task, "seeds", sum(s["task"] == task for s in seeds), flush=True)

    tasks = sorted({r["task"] for r in rows})
    summary: Dict[str, object] = {"seeds": len(rows), "tasks": len(tasks)}
    for key in ("provided_1hop", "provided_2hop", "repaired_1hop", "repaired_2hop", "same_package"):
        per_task = {t: [sum(r[key] for r in rows if r["task"] == t), sum(r["grep"] for r in rows if r["task"] == t)]
                    for t in tasks}
        wins = sum(a > b for a, b in per_task.values())
        losses = sum(a < b for a, b in per_task.values())
        summary[key] = {
            "reach": sum(r[key] for r in rows),
            "mean_other_files": round(statistics.mean(r[f"{key}|files"] for r in rows), 2),
            "median_other_files": statistics.median(r[f"{key}|files"] for r in rows),
            "expected_reach_by_chance": round(sum(r[f"{key}|chance"] for r in rows), 2),
            "union_with_grep": sum(r[key] or r["grep"] for r in rows),
            "tasks_reached": sum(any(r[key] for r in rows if r["task"] == t) for t in tasks),
            "vs_grep_tasks_more_fewer_p": [wins, losses, round(sign_test(wins, losses), 4)],
        }
    summary["provided_2hop"]["median_calls"] = statistics.median(r["provided_2hop|calls"] for r in rows)
    summary["provided_2hop"]["max_calls"] = max(r["provided_2hop|calls"] for r in rows)
    summary["grep"] = {"reach": sum(r["grep"] for r in rows),
                       "tasks_reached": sum(any(r["grep"] for r in rows if r["task"] == t) for t in tasks)}
    Path(argv[4]).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
