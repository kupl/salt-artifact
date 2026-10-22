# HiTyper TypyBench Baseline

This directory contains the StaticTyper artifact wrapper for running HiTyper on `typybenchdata`.

The static wrapper copies TypyBench `repo_stripped` projects, runs HiTyper static `infer` on each Python file, applies inferred function parameter/return annotations to the copied repository, and writes logs/progress under StaticTyper.


## Setup

HiTyper is checked out at `~/HiTyper` by default. A Python 3.10 venv is recommended.

```bash
cd ~/HiTyper
uv venv --python 3.10 --clear .venv
uv pip install -e .
uv pip install 'setuptools<81'
```

The PyCG package currently installs as `PyCG` but HiTyper imports `pycg`. If needed, add the compatibility copy once:

```bash
rm -rf .venv/lib/python3.10/site-packages/pycg
cp -r .venv/lib/python3.10/site-packages/PyCG .venv/lib/python3.10/site-packages/pycg
```

## Run

From StaticTyper, use the HiTyper venv Python:

```bash
cd /path/to/StaticTyper
"$HOME"/HiTyper/.venv/bin/python \
  other_tools/HiTyper/run_hityper_typybench.py \
  --reset
```

Small smoke test:

```bash
"$HOME"/HiTyper/.venv/bin/python \
  other_tools/HiTyper/run_hityper_typybench.py \
  --projects pre-commit-hooks \
  --limit-files 2 \
  --timeout 60 \
  --reset
```

## Outputs

For run `N`:

```text
processed_typybench_hityper_runN/
logs/typybench_hityper_runN/progress.json
logs/typybench_hityper_runN/<project>/hityper_predictions.json
logs/typybench_hityper_runN/<project>/hityper_raw/
```

HiTyper can fail on individual files; the wrapper records failed files and continues.

## Evaluation

```bash
python experiments/evaluate_typybench.py --mode hityper_run1
```
