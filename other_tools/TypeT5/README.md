# TypeT5 TypyBench Baseline

This directory contains the StaticTyper artifact wrapper for running TypeT5 on `typybenchdata`.

TypeT5 is the ICLR 2023 project-level type inference model from the `TypeT5` repository. Unlike TIGER, TypeT5 does not consume per-slot JSON instances. It parses a Python project, predicts missing function signatures during a rollout, and the wrapper applies those predictions back to copied TypyBench repositories.

## Layout

```text
other_tools/TypeT5/
├── README.md
└── run_typet5_typybench.py
```


## External Checkout

The wrapper expects a TypeT5 checkout. By default it uses `~/TypeT5`; pass `--typet5-root` to override it.

For a fresh checkout: `git clone https://github.com/utopia-group/TypeT5.git "$HOME/TypeT5"`.

```bash
cd ~/TypeT5
uv venv --python 3.10 --clear .venv
uv pip install -r requirements.txt -e .
```

The wrapper automatically downloads the CodeT5 tokenizer snapshot and redirects the older TypeT5 tokenizer loader to that local path before importing TypeT5.

## Run

From StaticTyper:

```bash
cd /path/to/StaticTyper
"$HOME"/TypeT5/.venv/bin/python \
  other_tools/TypeT5/run_typet5_typybench.py \
  --device cuda:1 \
  --reset
```

Small smoke test:

```bash
"$HOME"/TypeT5/.venv/bin/python \
  other_tools/TypeT5/run_typet5_typybench.py \
  --projects pre-commit-hooks \
  --limit-files 5 \
  --decode-order independent \
  --workers 1 \
  --device cuda:1 \
  --reset
```

The first non-dry run downloads the pretrained model `MrVPlusOne/TypeT5-v7` from HuggingFace. To use a local model directory instead:

```bash
python other_tools/TypeT5/run_typet5_typybench.py --model-path /path/to/TypeT5-v7
```

## Outputs

For run `N`, outputs are written under StaticTyper:

```text
processed_typybench_typet5_runN/          # copied repos with TypeT5 annotations applied
logs/typybench_typet5_runN/progress.json  # per-project completion stats
logs/typybench_typet5_runN/<project>/typet5_instances.json
logs/typybench_typet5_runN/<project>/typet5_predictions.json
logs/typybench_typet5_runN/<project>/typet5_input_texts.jsonl  # only with --save-input-texts
```

`typet5_instances.json` records the number of parsed modules/functions and missing function annotation slots.

To export the decoded text that TypeT5 actually fed to the model, add `--save-input-texts`:

```bash
"$HOME"/TypeT5/.venv/bin/python \
  other_tools/TypeT5/run_typet5_typybench.py \
  --projects fastapi \
  --device cuda:1 \
  --save-input-texts
```

Each JSONL row contains one actual TypeT5 model chunk with `path`, `chunk_index`, `num_chunks`, `label_offset`, `n_labels`, `input_token_count`, `input_text`, and `label_text`.

## Evaluation

Evaluate with the shared TypyBench harness:

```bash
cd /path/to/StaticTyper
python experiments/evaluate_typybench.py --mode typet5_run1
```

Project-only and precision-only evaluation are supported:

```bash
python experiments/evaluate_typybench.py --mode typet5_run1 --projects pre-commit-hooks
python experiments/evaluate_typybench.py --mode typet5_run1 --projects pre-commit-hooks --precision-only
```

## Notes

- TypeT5 predicts project elements, including variables, but this wrapper applies function parameter and return annotations because the shared TypyBench evaluator measures function signature slots.
- `--limit-files` is for smoke tests only. Full runs should omit it.
- The default `--decode-order double` follows the TypeT5 notebook. `--decode-order independent` is faster for smoke tests.
- `.git`, virtualenvs, `build`, and `dist` are excluded by default.
