# TIGER TypyBench Baseline

This directory contains the StaticTyper artifact wrapper for running TIGER on `typybenchdata`.

TIGER is the ICSE 2025 tool from `cs-wangchong/TypeInfer-Replication`. The upstream replication package expects ManyTypes4Py-style JSON files and does not directly annotate TypyBench repositories. The wrapper here adapts TypyBench projects into TIGER masked-code instances, runs TIGER, and applies the top-ranked prediction back to copied `repo_stripped` projects.

## Layout

```text
other_tools/TIGER/
├── README.md
└── run_tiger_typybench.py
```


## External Assets

Download the TIGER release assets into a separate `TypeInfer-Replication` checkout. The wrapper defaults to `~/TypeInfer-Replication`, or you can pass `--tiger-root`.

For a fresh checkout: `git clone https://github.com/cs-wangchong/TypeInfer-Replication.git "$HOME/TypeInfer-Replication"`.

```bash
cd ~/TypeInfer-Replication
curl -L -o data.zip https://github.com/cs-wangchong/TypeInfer-Replication/releases/download/v1.0/data.zip
curl -L -o models.zip https://github.com/cs-wangchong/TypeInfer-Replication/releases/download/v1.0/models.zip
python - <<'PY'
import zipfile
for name in ["data.zip", "models.zip"]:
    with zipfile.ZipFile(name) as z:
        z.extractall(".")
PY
```

Expected checkpoint paths:

```text
~/TypeInfer-Replication/models/generation-model/model-best.ckpt
~/TypeInfer-Replication/models/similarity-model/model-best.ckpt
```

## Python Environment

Use an isolated environment for TIGER. On this machine `uv` was the easiest option because system Python is externally managed.

```bash
cd ~/TypeInfer-Replication
uv venv --clear .venv
uv pip install -r requirements.txt
uv pip install 'transformers<5'
```

The `transformers<5` pin is important: upstream TIGER uses a `RobertaTokenizer`/CodeT5 setup that fails with the newer Transformers 5 API.

## Run

From the StaticTyper repository:

```bash
cd /path/to/StaticTyper
"$HOME"/TypeInfer-Replication/.venv/bin/python \
  other_tools/TIGER/run_tiger_typybench.py \
  --device cuda:1 \
  --reset
```

Useful smaller runs:

```bash
# Smoke test one project and a few slots
"$HOME"/TypeInfer-Replication/.venv/bin/python \
  other_tools/TIGER/run_tiger_typybench.py \
  --projects flake8 --limit 10 --device cuda:1 --reset

# Resume or rerun from a project
"$HOME"/TypeInfer-Replication/.venv/bin/python \
  other_tools/TIGER/run_tiger_typybench.py \
  --start-project typer --device cuda:1
```

If the TIGER checkout is not at `~/TypeInfer-Replication`, pass it explicitly:

```bash
python other_tools/TIGER/run_tiger_typybench.py --tiger-root /path/to/TypeInfer-Replication
```

## Outputs

For run `N`, outputs are written under StaticTyper:

```text
processed_typybench_tiger_runN/          # copied repos with TIGER annotations applied
logs/typybench_tiger_runN/progress.json  # per-project completion stats
logs/typybench_tiger_runN/<project>/tiger_data/
logs/typybench_tiger_runN/<project>/tiger_predictions.json
```

The runner saves progress per project. Within a large project, predictions are written after TIGER finishes that whole project.

## Evaluation

Evaluate with the shared TypyBench harness:

```bash
cd /path/to/StaticTyper
python experiments/evaluate_typybench.py --mode tiger_run1
```

Project-only evaluation is supported in this artifact:

```bash
python experiments/evaluate_typybench.py --mode tiger_run1 --projects black
python experiments/evaluate_typybench.py --mode tiger_run1 --projects black --precision-only
```

`--precision-only` evaluates only slots that were missing in `repo_stripped`, which is usually the fairest view for TIGER because TIGER instances are annotation slots, not functions.

## Notes

- TIGER instances are type slots: one function can contribute multiple argument slots and one return slot. They are not the same as `n_funcs` in evaluation output.
- `.git`, virtualenvs, `build`, and `dist` are excluded by default. Project-specific excludes should be mirrored in both this runner and `evaluate_typybench.py` if you change the benchmark scope.
- If CUDA device 0 is busy, use `--device cuda:1` or another free device.
