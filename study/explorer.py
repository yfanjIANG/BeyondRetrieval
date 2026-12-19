"""Rebuild the embedded viewer records from the two Gemma experiments."""
import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / "results/repair.csv").open() as stream:
    repairs = list(csv.DictReader(stream))
arms = {}
for row in repairs:
    cap = row["limit"]
    task = row["instance_id"]
    arm = "base" if row["arm"] == "baseline" else "retry"
    pair = arms.setdefault(cap, {}).setdefault(task, {"split": row["split_tag"]})
    assert arm not in pair and pair["split"] == row["split_tag"]
    pair[arm] = [row["outcome"], int(row["attempt_count"]),
                 int(row["prompt_tokens"]) + int(row["completion_tokens"])]
assert len(repairs) == 128 and len(arms["8192"]) == 32
assert arms["8192"].keys() == arms["16384"].keys()
for tasks in arms.values():
    assert all("base" in p and "retry" in p for p in tasks.values())
folder = root / "posttraining/results"
raw = json.loads((folder / "comparisons.json").read_text())
training = {}
for comparison in raw["comparisons"]:
    if comparison["b"] != "base":
        continue
    rates = json.loads((folder / comparison["session"]).read_text())["pass_rates"]
    name = comparison["a"]
    assert len(rates[name]) == 43 and rates[name].keys() == rates["base"].keys()
    pairs = {k: [round(rates["base"][k]*8), round(v*8)] for k,v in rates[name].items()}
    assert abs(sum(b-a for a,b in pairs.values()) / 344 - comparison["mean_diff"]) < 1e-8
    training[name] = {"pairs": pairs, "ci": comparison["ci95"]}
records = dict(arms=arms, training=training)

page = root / "docs/index.html"
source = page.read_text(encoding="utf-8")
prefix, payload = source.split('<script id="records" type="application/json">')
_, suffix = payload.split("</script>", 1)
encoded = json.dumps(records, separators=(",", ":"), sort_keys=True).replace("<", r"\u003c")
updated = prefix + '<script id="records" type="application/json">' + encoded + "</script>" + suffix
if "--check" in sys.argv:
    if updated != source:
        raise SystemExit("Stale data. Run python study/explorer.py")
    print("Explorer agrees with the release tables.")
else:
    page.write_text(updated, encoding="utf-8")
