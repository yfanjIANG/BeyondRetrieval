# Contributing

Run the [offline checks and tests](README.md#development) from the repository root. Include a small synthetic regression case for behavior changes. Keep model calls and data downloads out of CI.

- Change patch handling and evaluation in `scripts/`. Use synthetic repositories for tests of parsing, application, grading and timeouts.
- Keep offline paper analysis in `analysis/`. Record the task set, denominators and comparison policy for changes to reported results.
- Use `artifacts/` for local runs. Never commit access tokens, raw model messages, private task bundles or generated patches. The saved summaries in `runs/` are historical records.
- Keep hidden grading tests and reference patches outside the agent input. Live runs execute third-party code. Use a disposable environment without access to personal files or unrelated credentials.

Four tests require local competition tasks or repository snapshots. Three additional tests use PyTorch. Install the optional dependencies with `python -m pip install -e '.[test,posttraining]'` when testing those components.

The public release omits SWE-Gym task payloads. With authorized inputs, run [G10 selection](posttraining/swegym/select_g10.py) before [D35 selection](posttraining/swegym/select_d35.py). Each script documents the expected paths.
