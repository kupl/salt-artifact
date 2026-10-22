# TypeGen on TypyBench

This directory includes the adapted runner used for the argument/return-slot, CoT, Cerebras GPT-OSS baseline. See [SOURCE.md](SOURCE.md) and [LICENSE](LICENSE) for the copied source and provenance. The archived summary records 13,702 calls, 21,484,673 input tokens, and 4,365,182 output tokens.

Use a separate environment for this baseline and install `python -m pip install -r other_tools/TypeGen/requirements.txt` there. Download the official demonstration data from the [TypeGen data release](https://github.com/JohnnyPeng18/TypeGen/releases/tag/data) and extract it. Set `TYPEGEN_DEMO_DATA` to the directory containing `trainset.json`, `trainset_transformed.json`, `trainset_source.json`, and `trainset_usertypes.json`. The saved run used five demonstrations from that official data, not the alternative ManyTypes4Py demo builder.

From the SALT repository, with `TYPYBENCH_ROOT` and `CEREBRAS_API_KEY` set:

```bash
python other_tools/TypeGen/typybench_vllm_pipeline.py \
  --auto-collect --target-scope arg-return --include-private --use-all-projects \
  --projects black fastapi flake8 flask poetry pre-commit pre-commit-hooks private-gpt rich typer urllib3 vnpy \
  --typybench-root "$TYPYBENCH_ROOT" \
  --provider cerebras --model gpt-oss-120b --cot --auto-usertypes \
  --demo-data "$TYPEGEN_DEMO_DATA" --demo-num 5 --forward-hop 3 \
  --temperature 0 --max-tokens 110000 \
  --work-root "$PWD/reproduction_runs/typegen/work" \
  --output-root "$PWD/reproduction_runs/typegen/logs"
```

Append `--collect-only` to check target collection without model calls. The runner requires the TypeGen static slicer for inference instead of silently substituting full-file context when its dependency is missing.

Evaluate using the main SALT environment:

```bash
python experiments/evaluate_typybench.py \
  --work-dir "$PWD/reproduction_runs/typegen/work" \
  --projects black fastapi flake8 flask poetry pre-commit pre-commit-hooks private-gpt rich typer urllib3 vnpy \
  --output-dir "$PWD/reproduction_runs/typegen/evaluation"
```

The published reference is `results/rq1/baselines/typegen/evaluation.csv` (46.51%). This guide and target collection were checked without rerunning the paid model experiment; new model outputs are not expected to be byte-identical to the archive.
