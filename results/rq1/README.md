# RQ1 results

Selected Aider/SALT results for the public release and manuscript. Accuracy is the fraction of correctly inferred annotations over 12,984 evaluated slots from 12 projects.

| Model | System | Correct / evaluated | Accuracy | Calls | Input tokens | Output tokens |
|---|---|---:|---:|---:|---:|---:|
| Gemma4 | Aider | 9,353 / 12,984 | 72.03% | 5,507 | 126,826,286 | 1,088,934 |
| Gemma4 | SALT | 9,966 / 12,984 | 76.76% | 3,300 | 26,626,980 | 327,547 |
| GPT-OSS | Aider | 10,700 / 12,984 | 82.41% | 4,733 | 95,331,747 | 2,517,699 |
| GPT-OSS | SALT | 10,914 / 12,984 | 84.06% | 3,167 | 22,782,690 | 2,161,243 |
| GLM-4.7 | Aider | 10,924 / 12,984 | 84.13% | 4,752 | 119,160,218 | 3,770,035 |
| GLM-4.7 | SALT | 11,143 / 12,984 | 85.82% | 3,146 | 22,765,302 | 2,215,119 |

- [table_iii.csv](table_iii.csv): Aider/SALT accuracy and usage rows for Table III.
- [table_iv.csv](table_iv.csv): per-project accuracy, calls and total tokens in millions, in the column order of Table IV.
- [table_iv_rows.tex](table_iv_rows.tex): ready-to-insert Table IV body rows.
- [project_results.csv](project_results.csv): 72 run/project rows with exact counts.
- [paired_statistics.csv](paired_statistics.csv): exact one-sided Wilcoxon signed-rank tests over paired projects, with no multiple-testing adjustment.
- [LLM interaction logs](llm_logs/README.md): saved prompts and outputs for the six Aider/SALT configurations and TypeGen.
- `evaluation/`, `errors/`, `progress/`: only the selected six Aider/SALT runs.
- `predictions/`: Python source snapshots of those six runs, with file hashes.
- [Specialized baselines](baselines/README.md): TypeGen and TypeT5 evidence, with explicit coverage limits for the available TIGER/TypeT5 material.

The result tables contain measurements only. Source selection, checksums and the verified Gemma+Aider prediction-file hashes are in [provenance.json](provenance.json). Calls and tokens use the historical wrapper accounting documented in the interaction-log bundle.

Rebuild or check the tables from their published inputs without model access:

```bash
python scripts/build_rq1_tables.py
python scripts/build_rq1_tables.py --check
```

To evaluate a saved prediction snapshot, extract it into a fresh directory and use the shared evaluator after preparing the benchmark:

```bash
mkdir -p reproduction_runs/rq1_saved/gemma_aider
tar -xzf results/rq1/predictions/gemma_aider.tar.gz -C reproduction_runs/rq1_saved/gemma_aider
python experiments/evaluate_typybench.py \
  --work-dir reproduction_runs/rq1_saved/gemma_aider \
  --projects black fastapi flake8 flask poetry pre-commit pre-commit-hooks private-gpt rich typer urllib3 vnpy \
  --output-dir reproduction_runs/rq1_saved/evaluation
```

The archives contain benchmark Python files with the saved annotations, not complete runnable upstream repositories. Dataset preparation supplies the original reference code. Shared source manifests in `reproduce/` identify it.
