"""Rebuild the T14 code graphs with typed, directed edges and re-measure cross-file reach.

For each of the 20 T14 base commits we parse the package source (same file rule as
runs/graph_tools/extract.py) with `ast` and build a graph whose nodes are modules,
classes, functions and methods, async included, with ids in the same dotted form as
the competition graph. Edges are typed and directed:
  contains  module -> top-level def, class -> member
  calls     caller -> callee resolved through module scope, imports, or self/cls
  attr      caller -> every method of that name when `x.name(...)` cannot be resolved
            and at most K methods share the name (dunder names excluded)
  inherits  class -> base class
  imports   module -> imported module or definition
  refs      non-call use of a resolvable definition (decorators, isinstance, passing
            a function, attribute reads); `attr_refs` is the ambiguous attribute form
A query returns all neighbours of the seed over the chosen edge types, both
directions, as `get_code_neighbors` does. Seeds, the patch files to reach, the grep
baseline and the original graph's results come from runs/graph_tools/symbols.json, so
every comparison is paired on the same symbols.

Controls: a chance baseline per query (probability that the same number of source
files drawn at random from the commit contains another patch file), and a symmetry
check of the original graph (share of its package edges whose reverse also exists).

Usage (from the repository root):
    python3 -I analysis/graph_repair.py . runs/graph_tools/symbols.json \
        runs/d14/failure_analysis/runs.json results/graph_repair runs/graph_tools/summary.json
"""

import ast
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

NON_SOURCE = re.compile(r'(^|/)(tests?|docs?|docs_src|examples?|scripts?)/|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$')
# Same rule as scripts/select_hard_taskset.py (used by runs/graph_tools/extract.py); repeated so `-I` needs no import.
DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
VARIANTS = {
    "R1 calls": {"calls"},
    "R2 + attr": {"calls", "attr"},
    "R3 + inherits, imports": {"calls", "attr", "inherits", "imports"},
    "R4a + resolved refs": {"calls", "attr", "inherits", "imports", "refs"},
    "R4 + ambiguous attr refs": {"calls", "attr", "inherits", "imports", "refs", "attr_refs"},
    "R5 + dunder seeds query their class": {"calls", "attr", "inherits", "imports", "refs", "attr_refs"},
}
CLASS_SCOPE = {"R5 + dunder seeds query their class"}  # a dunder method is also looked up through its class,
# as the grep baseline already does (it searches the class name for dunder methods)
K_VALUES = (1, 3, 10)
MAIN_K = 3

Edge = Tuple[str, str, str]


def git(repo: Path, *args: str) -> str:
    run = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return run.stdout if run.returncode == 0 else ""


def is_source(path: str) -> bool:
    return path.endswith(".py") and not NON_SOURCE.search(path)


def module_name(path: str) -> str:
    return path[:-3].replace("/", ".").removesuffix(".__init__")


class RepoGraph:
    """Typed, directed graph of one commit's package source."""

    def __init__(self, repo: Path, commit: str):
        self.files: Dict[str, str] = {}          # node id -> file
        self.kind: Dict[str, str] = {}
        self.edges: Set[Edge] = set()             # (type, source, target)
        self.ambiguous: List[Edge] = []           # (type, source, attribute name) resolved later
        self.parse_errors = 0
        paths = [p for p in git(repo, "ls-tree", "-r", "--name-only", commit).splitlines() if is_source(p)]
        trees = {}
        for path in paths:
            try:
                trees[path] = ast.parse(git(repo, "show", f"{commit}:{path}"))
            except SyntaxError:
                self.parse_errors += 1
        self.packages = {module_name(p) for p in trees if p.endswith("__init__.py")}
        for path, tree in trees.items():
            self._collect(tree, module_name(path), path)
        self.by_name: Dict[str, List[str]] = {}
        for node, kind in self.kind.items():
            if kind != "module":
                self.by_name.setdefault(node.rsplit(".", 1)[-1], []).append(node)
        for path, tree in trees.items():
            self._link(tree, module_name(path))

    def _add(self, node: str, kind: str, path: str) -> None:
        self.files[node], self.kind[node] = path, kind

    def _collect(self, tree: ast.Module, mod: str, path: str) -> None:
        self._add(mod, "module", path)

        def visit(parent: ast.AST, prefix: str, owner: str, in_class: bool) -> None:
            for child in ast.iter_child_nodes(parent):
                if not isinstance(child, DEFS):
                    if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        visit(child, prefix, owner, in_class)
                    continue
                ident = f"{prefix}.{child.name}"
                kind = "class" if isinstance(child, ast.ClassDef) else (
                    ("async " if isinstance(child, ast.AsyncFunctionDef) else "") + ("method" if in_class else "function"))
                self._add(ident, kind, path)
                self.edges.add(("contains", owner, ident))
                if isinstance(child, ast.ClassDef):
                    visit(child, ident, ident, True)
        visit(tree, mod, mod, False)

    # --- name resolution -------------------------------------------------
    def _imports(self, tree: ast.Module, mod: str) -> Dict[str, str]:
        aliases: Dict[str, str] = {}
        package = mod if mod in self.packages else mod.rsplit(".", 1)[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".")
                    parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                    base = ".".join(parts + ([base] if base else []))
                for a in node.names:
                    if a.name != "*":
                        aliases[a.asname or a.name] = f"{base}.{a.name}" if base else a.name
        return aliases

    def _resolve_name(self, name: str, mod: str, aliases: Dict[str, str]) -> Optional[str]:
        for cand in (f"{mod}.{name}", aliases.get(name)):
            if cand and cand in self.kind:
                return cand
        return None

    def _resolve_expr(self, expr: ast.AST, mod: str, aliases: Dict[str, str], cls: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        """(resolved node, unresolved attribute name) for a Name or Attribute expression."""
        if isinstance(expr, ast.Name):
            return self._resolve_name(expr.id, mod, aliases), None
        if isinstance(expr, ast.Attribute):
            value = expr.value
            if isinstance(value, ast.Name):
                if value.id in ("self", "cls") and cls and f"{cls}.{expr.attr}" in self.kind:
                    return f"{cls}.{expr.attr}", None
                target = self._resolve_name(value.id, mod, aliases) or aliases.get(value.id)
                if target and f"{target}.{expr.attr}" in self.kind:
                    return f"{target}.{expr.attr}", None
            return None, expr.attr
        return None, None

    def _link(self, tree: ast.Module, mod: str) -> None:
        aliases = self._imports(tree, mod)
        for name, target in aliases.items():
            if target in self.kind:
                self.edges.add(("imports", mod, target))

        def scan(source: str, body: Iterable[ast.AST], cls: Optional[str]) -> None:
            nodes = [n for stmt in body for n in ast.walk(stmt)]
            call_funcs = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
            for n in nodes:
                if not isinstance(n, (ast.Name, ast.Attribute)) or not isinstance(getattr(n, "ctx", None), ast.Load):
                    continue
                if isinstance(n, ast.Name) and id(n) not in call_funcs and n.id in ("self", "cls"):
                    continue
                is_call = id(n) in call_funcs
                target, attr = self._resolve_expr(n, mod, aliases, cls)
                if target and target != source:
                    self.edges.add(("calls" if is_call else "refs", source, target))
                elif attr and not (attr.startswith("__") and attr.endswith("__")):
                    self.ambiguous.append(("attr" if is_call else "attr_refs", source, attr))

        def walk_defs(parent: ast.AST, prefix: str, cls: Optional[str]) -> None:
            for child in ast.iter_child_nodes(parent):
                if isinstance(child, DEFS):
                    ident = f"{prefix}.{child.name}"
                    if isinstance(child, ast.ClassDef):
                        for base in child.bases:
                            target, _ = self._resolve_expr(base, mod, aliases, None)
                            if target:
                                self.edges.add(("inherits", ident, target))
                        scan(ident, child.decorator_list, None)
                        scan(ident, [s for s in child.body if not isinstance(s, DEFS)], ident)
                        walk_defs(child, ident, ident)
                    else:
                        scan(ident, child.decorator_list + child.body, cls)
        scan(mod, [s for s in tree.body if not isinstance(s, DEFS)], None)
        walk_defs(tree, mod, None)

    def typed_edges(self, k: int) -> Set[Edge]:
        """All edges, with ambiguous attribute edges expanded when at most k definitions share the name."""
        out = set(self.edges)
        for etype, source, attr in self.ambiguous:
            cands = [c for c in self.by_name.get(attr, []) if self.kind[c] != "class"]
            if 1 <= len(cands) <= k:
                out.update((etype, source, c) for c in cands if c != source)
        return out


def neighbours(edges_by_node: Dict[str, List[Edge]], seed: str, types: Set[str]) -> Set[str]:
    return {t if s == seed else s for (e, s, t) in edges_by_node.get(seed, []) if e in types}


def wilson(k: int, n: int, z: float = 1.959964) -> List[float]:
    if not n:
        return [0.0, 0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def mcnemar(b: int, c: int) -> Optional[float]:
    n = b + c
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n), 4) if n else None


def chance(n_files: int, n_targets: int, n_returned: int) -> float:
    """P(at least one target among n_returned files drawn without replacement from n_files)."""
    if n_returned <= 0 or n_targets <= 0:
        return 0.0
    if n_returned > n_files - n_targets:
        return 1.0
    return 1.0 - math.comb(n_files - n_targets, n_returned) / math.comb(n_files, n_returned)


def symmetry(graph_path: Path, rg: RepoGraph) -> Dict[str, int]:
    """Unique non-containment package edges of the original graph, and how many have their reverse too."""
    data = json.loads(graph_path.read_text())
    pairs = {(e["source"], e["target"]) for e in data["edges"] if e["source"] != e["target"]}
    pkg = {(u, v) for u, v in pairs if u in rg.kind and v in rg.kind and not v.startswith(f"{u}.")
           and not u.startswith(f"{v}.")}
    return {"edges": len(pkg), "with_reverse": sum((v, u) in pairs for u, v in pkg)}


def original_diagnosis(graph_path: Path, rg: RepoGraph, k: int) -> Dict[str, int]:
    """What the original non-containment package 'calls' edges correspond to in the typed graph."""
    data = json.loads(graph_path.read_text())
    typed = rg.typed_edges(k)
    rel: Dict[Tuple[str, str], Set[str]] = {}
    for e, s, t in typed:
        if e != "contains":  # containment pairs are excluded below, in both directions, as in symmetry()
            rel.setdefault((s, t), set()).add(e)
    counts: Dict[str, int] = {}
    for u, v in sorted({(e["source"], e["target"]) for e in data["edges"] if e["source"] != e["target"]}):
        if u not in rg.kind or v not in rg.kind or v.startswith(f"{u}.") or u.startswith(f"{v}."):
            continue
        fwd, rev = rel.get((u, v), set()), rel.get((v, u), set())
        label = ("calls forward" if fwd & {"calls", "attr"} else "calls reversed" if rev & {"calls", "attr"}
                 else "inherits" if "inherits" in fwd | rev else "imports" if "imports" in fwd | rev
                 else "reference" if fwd | rev else "no typed relation")
        counts[label] = counts.get(label, 0) + 1
    return counts


def main(argv: List[str]) -> int:
    root, out = Path(argv[1]), Path(argv[4])
    tasks = json.loads(Path(argv[2]).read_text())
    d14 = json.loads(Path(argv[3]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    rows, coverage, diagnosis, connectivity, parse_errors, sym_counts = [], {}, {}, [], 0, {}
    per_k: Dict[int, Dict[str, Set[str]]] = {}
    for t in tasks:
        repo = root / "data" / "repos" / t["repo"].split("/")[-1]
        rg = RepoGraph(repo, t["base_commit"])
        parse_errors += rg.parse_errors
        for kind in rg.kind.values():
            coverage.setdefault(t["repo"], {}).setdefault(kind, 0)
            coverage[t["repo"]][kind] += 1
        graph_file = root / "data" / "graphs" / f"{t['repo'].split('/')[-1]}_{t['base_commit']}.json"
        for label, n in symmetry(graph_file, rg).items():
            sym_counts.setdefault(t["repo"], {}).setdefault(label, 0)
            sym_counts[t["repo"]][label] += n
        n_source_files = sum(1 for kind in rg.kind.values() if kind == "module")
        for label, n in original_diagnosis(graph_file, rg, MAIN_K).items():
            diagnosis.setdefault(t["repo"], {}).setdefault(label, 0)
            diagnosis[t["repo"]][label] += n
        existing = {f for f, ok in t["files"].items() if ok}
        gold_ids = [s["id"] for s in t["symbols"] if s["at_base"]]
        for k in K_VALUES:
            by_node: Dict[str, List[Edge]] = {}
            for e in rg.typed_edges(k):
                by_node.setdefault(e[1], []).append(e)
                by_node.setdefault(e[2], []).append(e)
            for s in t["symbols"]:
                if not s["at_base"] or not (existing - {s["file"]}) or s["id"] not in rg.kind:
                    continue
                last = s["id"].split(".")[-1]
                row = next((r for r in rows if r["task"] == t["task"] and r["id"] == s["id"]), None)
                if row is None:
                    row = {"task": t["task"], "id": s["id"], "file": s["file"], "in_original": s["in_graph"],
                           "dunder": last.startswith("__") and last.endswith("__"),
                           "others": sorted(existing - {s["file"]}),
                           "n_source_files": n_source_files - 1,
                           "original": bool(s.get("neighbors", {}).get("other_gold_files")),
                           "original_files": len(set(s.get("neighbors", {}).get("files", [])) - {s["file"]}),
                           "grep": bool(s.get("grep", {}).get("other_gold_files")) if s["in_graph"] else None,
                           "grep_files": s.get("grep", {}).get("files") if s["in_graph"] else None}
                    rows.append(row)
                for name, types in VARIANTS.items():
                    seeds = {s["id"]}
                    if name in CLASS_SCOPE and row["dunder"]:
                        seeds.add(s["id"].rsplit(".", 1)[0])
                    found = set().union(*(neighbours(by_node, x, types) for x in seeds))
                    files = {rg.files[n] for n in found} - {s["file"]}
                    row[f"{name}|k{k}"] = bool(files & set(row["others"]))
                    row[f"{name}|k{k}|files"] = len(files)
                    row[f"{name}|k{k}|named"] = sorted(files & set(row["others"]))
                    row[f"{name}|k{k}|chance"] = chance(row["n_source_files"], len(row["others"]), len(files))
            if k == MAIN_K:
                present = [g for g in gold_ids if g in rg.kind]
                if len(present) >= 2:
                    parent = {g: g for g in present}

                    def find(x: str) -> str:
                        while parent[x] != x:
                            x = parent[x]
                        return x
                    for e, a, b in rg.typed_edges(k):
                        if e != "contains" and a in parent and b in parent:
                            parent[find(a)] = find(b)
                    connectivity.append({"task": t["task"], "symbols": len(present),
                                         "components": len({find(g) for g in present})})
        print(t["task"], "nodes", len(rg.kind), "edges", len(rg.edges), flush=True)

    def summarize(subset: List[dict], key: str) -> Dict[str, object]:
        k_hit = sum(r[key] for r in subset)
        return {"reach": k_hit, "n": len(subset), "reach_ci": wilson(k_hit, len(subset)),
                "median_other_files_returned": statistics.median(r[f"{key}|files"] for r in subset),
                "mean_other_files_returned": round(statistics.mean(r[f"{key}|files"] for r in subset), 2),
                "expected_reach_by_chance": round(sum(r[f"{key}|chance"] for r in subset), 2)}

    def chance_of(subset: List[dict], files_key: str) -> float:
        return round(sum(chance(r["n_source_files"], len(r["others"]), r[files_key] or 0) for r in subset), 2)

    paired = [r for r in rows if r["in_original"]]
    plain = [r for r in paired if not r["dunder"]]
    report: Dict[str, object] = {"parse_errors": parse_errors, "coverage_repaired": coverage,
                                 "original_edge_symmetry": sym_counts,
                                 "original_edges_in_typed_terms": diagnosis, "k_values": K_VALUES, "main_k": MAIN_K}
    for label, subset in (("paired_58", paired), ("paired_without_dunder", plain),
                          ("all_seeds_incl_async", rows)):
        block: Dict[str, object] = {"n": len(subset)}
        if subset and subset[0]["grep"] is not None and label != "all_seeds_incl_async":
            block["original"] = {"reach": sum(r["original"] for r in subset), "reach_ci": wilson(sum(r["original"] for r in subset), len(subset)),
                                 "median_other_files_returned": statistics.median(r["original_files"] for r in subset),
                                 "mean_other_files_returned": round(statistics.mean(r["original_files"] for r in subset), 2),
                                 "expected_reach_by_chance": chance_of(subset, "original_files")}
            block["grep"] = {"reach": sum(r["grep"] for r in subset), "reach_ci": wilson(sum(r["grep"] for r in subset), len(subset)),
                             "median_other_files_returned": statistics.median(r["grep_files"] for r in subset),
                             "mean_other_files_returned": round(statistics.mean(r["grep_files"] for r in subset), 2),
                             "expected_reach_by_chance": chance_of(subset, "grep_files")}
        for name in VARIANTS:
            for k in K_VALUES:
                key = f"{name}|k{k}"
                block[key] = summarize(subset, key)
                if "grep" in block:
                    b = sum(r[key] and not r["grep"] for r in subset)
                    c = sum(r["grep"] and not r[key] for r in subset)
                    block[key]["vs_grep_only_graph_only_grep_p"] = [b, c, mcnemar(b, c)]
                    b2 = sum(r[key] and not r["original"] for r in subset)
                    c2 = sum(r["original"] and not r[key] for r in subset)
                    block[key]["vs_original_new_lost_p"] = [b2, c2, mcnemar(b2, c2)]
                    block[key]["union_with_grep"] = sum(r[key] or r["grep"] for r in subset)
        report[label] = block
    report["async_seeds"] = [{"task": r["task"], "id": r["id"], **{n: r[f"{n}|k{MAIN_K}"] for n in VARIANTS}}
                             for r in rows if not r["in_original"]]
    report["connectivity_main_k"] = {"tasks": len(connectivity),
                                     "fully_connected": sum(c["components"] == 1 for c in connectivity),
                                     "rows": connectivity}
    # D14 replay: from symbols in the files a run edited, does one repaired-graph query name a missed file?
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    replay = []
    for run in d14:
        touched, missed = set(run["touched"]), set(run["missed"])
        if not touched or not missed:
            continue
        seeds = [r for r in by_task.get(run["task"], []) if r["file"] in touched]
        found = {name: sorted(missed & {f for r in seeds for f in r[f"{name}|k{MAIN_K}|named"]}) for name in VARIANTS}
        replay.append({"task": run["task"], "missed": sorted(missed), "seeds": len(seeds), **found})
    original_rows = {r["task"]: r for r in json.loads(Path(argv[5]).read_text())["d14_missed_files"]["rows"]}
    for r in replay:
        r["grep"] = original_rows.get(r["task"], {}).get("grep", [])
    report["d14_replay_main_k"] = {"runs": len(replay),
                                   "named_a_missed_file": {n: sum(bool(r[n]) for r in replay) for n in VARIANTS},
                                   "grep": sum(bool(r["grep"]) for r in replay),
                                   "repaired_but_not_grep": {n: sum(bool(r[n]) and not r["grep"] for r in replay)
                                                             for n in VARIANTS},
                                   "rows": replay}
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
