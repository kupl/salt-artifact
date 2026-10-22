# RQ2: GPT-5.5

This folder contains only the Aider and SALT runs on the seed-42 10% file sample. The evaluated denominator is 1,606 annotated slots out of 1,627 candidate slots. Aider achieves 92.71% with 640 calls; SALT achieves 93.09% with 448 calls.

- [table_v.csv](table_v.csv), [summary.csv](summary.csv): project and aggregate results.
- `evaluation/`, `errors/`, `progress/`: the selected two runs.
- `sample_manifests/`: the 12 project file selections.
- [excluded_slots.csv](excluded_slots.csv): slots excluded from the precision denominator.
- `predictions/`: selected Python prediction snapshots with SHA-256 manifests.

From the repository root, after [environment and dataset setup](../../REPRODUCING.md):

```bash
python scripts/reproduce.py rq2 --system aider --plan
python scripts/reproduce.py rq2 --system salt --plan
python scripts/build_paper_tables.py --check
```

Remove `--plan` to run inference and evaluation using `OPENAI_API_KEY`. The commands apply the saved file-sampling and precision-evaluation policy. Raw interaction logs are published for RQ1 only.
