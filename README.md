[![DOI](https://zenodo.org/badge/1429953101.svg)](https://doi.org/10.5281/zenodo.23788803)

# SALT

Implementation for **Prompt Less, Infer More: Static Analysis-Guided LLM Type Annotation for Python**.

This repository is still being updated.

## Install

The reproduction environment uses Linux and Python 3.13 (the paper used 3.13.12). Create a new environment so the bundled Aider fork is selected:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -c reproduce/constraints-py313.txt -e '.[reproduce,dev]' -e ./vendor
python -m pip check
python -c 'import aider; from aider.coders.type_annotation_coder import TypeAnnotationCoder; print(aider.__file__)'
```

The final command should select this repository's `vendor/aider`. The `reproduce` extra pins LibCST 1.8.6, Jedi 0.20.0 and Pyrefly 1.0.0. The supplied constraints record the tested release environment, not a claim that every dependency version was captured during the original paper runs.

## Reproduce the paper

Start with **[REPRODUCING.md](REPRODUCING.md)** for dataset download/preparation, API settings, RQ-specific commands, evaluation outputs, and reference results.

| Paper section | Command |
|---|---|
| RQ1: effectiveness and efficiency, Tables III–IV | `python scripts/reproduce.py rq1 --plan` |
| RQ2: GPT-5.5, Table V | `python scripts/reproduce.py rq2 --plan` |
| RQ3: five ablations, Table VI | `python scripts/reproduce.py rq3 --plan` |
| RQ3: static analysis, Table VII | `python scripts/reproduce.py static --plan` |

Verify the selected evidence, prediction archives, interaction logs and result tables without a dataset download or API key:

```bash
python scripts/verify_artifacts.py
```

New outputs go under `reproduction_runs/`. `--plan` only prints commands. Inference commands without `--plan` or `--dry-run` call the configured model.

## Code layout

- `usage_analysis.py`: project parsing, call graph, import resolution.
- `type_inference_pipeline.py`: static inference and query selection.
- `run_type_inference.py`, `ablation_support.py`: inference and ablation policies.
- `experiments/`: dataset preprocessing, inference and evaluation.
- `experiments/ablations/`: isolated component experiments and usage accounting.
- `other_tools/`: TIGER, TypeT5, TypeGen and HiTyper baseline adapters.
- `vendor/`: installable SALT Aider fork.
- `results/rq1/` through `results/rq3/`: paper-specific artifacts and instructions.

Local excluded runs and exploratory files are preserved in the Git-ignored `backup/` directory. Public releases should use the Git-tracked tree, not a recursive archive of the working directory. RQ1's [baseline coverage notes](results/rq1/baselines/README.md) identify unavailable selected baseline outputs; they are not substituted with unrelated saved runs. See [publication instructions](reproduce/PUBLISHING.md) to export these files without the development repository's earlier commit history. RQ4 is a qualitative case study using the RQ1 evidence and has no separate directory.
