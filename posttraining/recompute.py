"""Recompute the single-turn post-training comparisons from per-task pass rates.

Reads posttraining/results/d28_pass_rates.json (arms base, SFT-31B, RFT; one
session) and d30_pass_rates.json (arms base, GRPO step 20, GRPO step 10; a later
session). For each comparison it reports the mean per-task difference in pass
rate, the 95% paired bootstrap interval over the 43 tasks (10,000 resamples,
seed 0, as in the notebooks) and the pre-registered verdict: interval above 0 =
improvement, below 0 = regression, otherwise no detectable improvement. Each
result is checked against the value the notebook logged. Arms are compared only
within a session; GRPO against RFT would cross sessions and is not computed.

Usage (from the repository root):
    python3 -I posttraining/recompute.py posttraining/results \
        posttraining/results/comparisons.json
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grpo_lib import paired_bootstrap, verdict  # noqa: E402

# (session file, arm a, arm b, logged key or None for a comparison the notebook did not log)
COMPARISONS: List[Tuple[str, str, str, Optional[str]]] = [
    ('d28_pass_rates.json', 'rft', 'base', 'rft_vs_base'),
    ('d28_pass_rates.json', 'sft31b', 'base', 'sft31b_vs_base'),
    ('d28_pass_rates.json', 'sft31b', 'rft', None),
    ('d30_pass_rates.json', 'grpo', 'base', 'grpo_vs_base'),
    ('d30_pass_rates.json', 'grpo_step10', 'base', 'grpo_step10_vs_base'),
]


def mean_rewards(rates: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Mean pass rate over tasks for every arm."""
    return {arm: sum(r.values()) / len(r) for arm, r in rates.items()}


def compare(results_dir: Path) -> Dict:
    sessions = {name: json.loads((results_dir / name).read_text(encoding='utf-8'))
                for name in {c[0] for c in COMPARISONS}}
    out: Dict = {'sessions': {}, 'comparisons': []}
    for name, data in sorted(sessions.items()):
        out['sessions'][name] = {'source': data['source'], 'samples_per_task': data['samples_per_task'],
                                 'excluded': data['excluded'], 'mean_reward': mean_rewards(data['pass_rates'])}
    for name, arm_a, arm_b, logged_key in COMPARISONS:
        data = sessions[name]
        mean, low, high, tasks = paired_bootstrap(data['pass_rates'][arm_a], data['pass_rates'][arm_b])
        row = {'session': name, 'a': arm_a, 'b': arm_b, 'tasks': tasks, 'mean_diff': mean,
               'ci95': [low, high], 'verdict': verdict(low, high)}
        if logged_key is not None:
            logged = data['comparisons_logged'][logged_key]
            if len(logged['ci95']) != 2:
                raise ValueError(f'{name} {logged_key}: logged ci95 must have 2 bounds')
            row['matches_log'] = (math.isclose(mean, logged['mean_diff'], abs_tol=1e-9)
                                  and all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip([low, high], logged['ci95']))
                                  and row['verdict'] == logged['verdict'])
        out['comparisons'].append(row)
    return out


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    results_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    out = compare(results_dir)
    out_path.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    for row in out['comparisons']:
        low, high = row['ci95']
        check = {True: 'matches log', False: 'DIFFERS FROM LOG', None: 'not logged'}[row.get('matches_log')]
        print(f"{row['session'][:3]} {row['a']:>11} - {row['b']:<5} {100 * row['mean_diff']:+5.1f} pp "
              f"[{100 * low:+5.1f}, {100 * high:+5.1f}]  {row['verdict']}  ({check})")


if __name__ == '__main__':
    main()
