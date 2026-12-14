# Reproducing SALT

Run the commands below from the repository root. There are two workflows: `verify_artifacts.py` rebuilds saved results without API calls; `reproduce.py` runs inference and evaluates newly generated annotations. Archived results are kept unchanged. LLM nondeterminism and differences between the archived TypeAgent working tree and the published fork can change new measurements.

## 1. Environment

Follow [the installation commands](README.md#install). The paper used Linux (Debian 13), Python 3.13.12, a Xeon Silver 4214 CPU, 128 GB RAM and an RTX A6000. GPU memory is needed for local Gemma serving and the learned baselines; SALT's static analysis and hosted-model client run on the CPU.

Use the bundled Aider in the same environment as SALT. Installing only the root package does not install Aider. `reproduce/constraints-py313.txt` pins the release validation environment; `vendor/requirements.txt` declares the Aider requirements. The root `reproduce` extra includes the paper's Jedi/Pyrefly versions. Baselines with incompatible dependencies use separate environments.

## 1.5. Kick the Tires (quick sanity check)

Before downloading TypyBench or configuring API keys, verify the installation end-to-end (~20 seconds):

```bash
python scripts/kick_the_tires.py
```

This checks the Python/Aider/Pyrefly environment, executes SALT's forward+backward static inference, query prioritization, type-guided context pruning, `--dry-run` loop, and exact-match evaluator on the paper's Figure 1 motivating example (`examples/kick_the_tires/`), and runs `scripts/verify_artifacts.py`. Use `--skip-artifacts` to skip checksum verification (~5 seconds), or `--keep-output` to retain the generated files under `reproduction_runs/kick_the_tires/`.

## 2. Dataset

Download `typybenchdata.zip` from the dataset link in the [official TypyBench repository](https://github.com/typybench/typybench#dataset-download-link). Then run:

```bash
export TYPYBENCH_ROOT="$PWD/data/typybenchdata"
python scripts/prepare_typybench.py \
  --archive /path/to/typybenchdata.zip --data-root "$TYPYBENCH_ROOT" --sample
```

The script extracts the 12 original projects, removes annotations with the shared stripper, prepares the 10% file sample with seed 42, and compares the actual Python file hashes and sampled file selections against the saved inputs. Existing project directories are verified and reused, not overwritten. `reproduce/benchmark.json` records the 683 original Python files and stripped inputs. The evaluation subset contains 12,984 function annotation slots; it is smaller than all files/annotations in the source tree.

The archived stripped `pre-commit-hooks/check_yaml.py` retained four return annotations. The preparation script explicitly restores those four signatures from `reproduce/input_adjustments.json` before checking the saved hashes. They are already-present input annotations, not newly inferred static predictions; this matches the exclusion recorded in the paper bundle. Rich's archived stripped input also removes the `Args`, `Returns`, `Raises` and `Yields` docstring sections. The original section-removal utility is included in `scripts/strip_docstring_sections.py` and used during preparation; the original annotated ground-truth files remain unchanged.

The projects are `black`, `fastapi`, `flake8`, `flask`, `poetry`, `pre-commit`, `pre-commit-hooks`, `private-gpt`, `rich`, `typer`, `urllib3` and `vnpy`. The expected layout is:

```text
data/typybenchdata/
  split.json
  flake8/
    original_repo/
    repo_stripped/
    repo_sample10_seed42/
    repo_sample10_seed42_manifest.json
  ...
```

To check an existing download without changing it:

```bash
python scripts/prepare_typybench.py --data-root "$TYPYBENCH_ROOT" --verify-only --sample
```

For a small preparation check, add `--projects flake8`. If a hash check fails, use a fresh data directory and the official archive instead of running on modified inputs. The full experiment wrappers explicitly select the 12 projects rather than the legacy runner's larger default project list.

## 3. Model access

| CLI model | Provider/model | Settings |
|---|---|---|
| `gemma` | OpenAI-compatible `openai/google/gemma-4-E4B-it` | temperature 0, map budget 16,384 |
| `cerebras-gpt` | `cerebras/gpt-oss-120b` | temperature 0, map budget 16,384 |
| `cerebras-glm47` | `cerebras/zai-glm-4.7` | temperature 1, map budget 49,152, output cap 10,240, frequency penalty 0.2 |
| RQ2 automatically selects GPT-5.5 | `openai/gpt-5.5` | temperature 0, map budget 16,384 |

Export `CEREBRAS_API_KEY` for Cerebras and `OPENAI_API_KEY` for GPT-5.5 in your shell or a `.env` file (see `.env.example`), or set the unified fallback `SALT_API_KEY`. Credentials are excluded from the Git artifact. For any local GPU server (vLLM, SGLang, Ollama, etc.), pass `--api-base http://HOST:PORT/v1` (or set `SALT_API_BASE` / `SALT_GEMMA_API_BASE`); no API key is required unless the server enforces authentication. Use `--model-name` to override the provider/model identifier (e.g., `openai/gpt-5.5`, `anthropic/claude-sonnet-4-5`, `openai/google/gemma-4-E4B-it`), and `--api-key-env VARIABLE_NAME` to read credentials from a custom environment variable. For example:

```bash
python scripts/reproduce.py rq1 --model gemma --system salt \
  --api-base http://localhost:9000/v1 --plan
```

`--plan` prints the actual inference/evaluation commands and performs no work. Remove it to run. `--dry-run` performs candidate discovery on copied inputs without LLM calls and never records a completed experiment. Use a new `--output-root` when changing models, settings or inputs, including after a dry run. Completed legacy runs are skipped on resume; component ablations also check their input/configuration/source hashes before resuming.

## 4. Saved artifacts: no inference

```bash
python scripts/verify_artifacts.py
```

This verifies each RQ folder's file hashes, the selected Python prediction snapshots, the RQ1 interaction logs and all result tables. It reads only the published files and needs no API key, original run directory or local backup. To rebuild just the tables, use:

```bash
python scripts/build_rq1_tables.py
python scripts/build_paper_tables.py
```

The public result tree contains only `results/rq1` through `results/rq3`. Excluded material is kept locally in `backup/`, which is ignored by Git and excluded from release archives. Follow [publication instructions](reproduce/PUBLISHING.md) to publish without the development repository's earlier commit history.

## RQ1: effectiveness and efficiency

The [saved RQ1 interaction logs](results/rq1/llm_logs/README.md) cover the six Aider/SALT configurations and TypeGen across all 12 projects. They include task prompts and saved outputs, original usage metadata, per-project coverage, hashes and documented omissions. Read or verify them without rerunning models:

```bash
python scripts/export_rq1_logs.py --verify
gzip -dc results/rq1/llm_logs/gptoss_salt/flake8/aider.log.gz | less
```

These are saved transcripts, not complete API payloads. Aider's historical usage accounting uses the first usage line per wrapper invocation; additional retry lines remain in the logs and are counted separately in the coverage CSV. Gemma+Aider uses the selected stored run1 result, re-evaluated at 72.03% across all 12 projects. The archive notes also identify empty outputs and three masked Bearer-token-shaped values in TypeGen demonstration prompts.

To run new inference and evaluation:

```bash
for model in gemma cerebras-gpt cerebras-glm47; do
  python scripts/reproduce.py rq1 --model "$model" --system aider
  python scripts/reproduce.py rq1 --model "$model" --system salt
done
```

Set `SALT_GEMMA_API_BASE` first if the local endpoint differs from the default. For a smoke check, select one project and use a separate output directory:

```bash
python scripts/reproduce.py rq1 --model cerebras-gpt --system salt \
  --projects flake8 --dry-run --output-root "$PWD/reproduction_runs/smoke"
```

Each full command runs inference and then the shared exact-match evaluator. Outputs are under `reproduction_runs/rq1/MODEL/SYSTEM/`:

- `processed_typybench_.../`: inferred project copies.
- `logs/typybench_.../progress.json`: completion, calls, time and tokens.
- `evaluation/eval_..._all.csv` and `*_wrong.json`: accuracy and mismatch slots.

Use `--stage infer` or `--stage evaluate` to run one stage. Reference overall accuracy (Aider → SALT) is Gemma **72.03 → 76.76**, GPT-OSS **82.41 → 84.06**, and GLM-4.7 **84.13 → 85.82**. Full reference counts are in [table_iii.csv](results/rq1/table_iii.csv) and [project_results.csv](results/rq1/project_results.csv). These selected results supersede the supplied manuscript's Gemma+Aider accuracy. Result tables contain measurements only; source selection and file hashes are in the separate provenance file. Check them with `python scripts/build_rq1_tables.py --check`.

Specialized baselines have separate setup and execution instructions: [TIGER](other_tools/TIGER/README.md), [TypeT5](other_tools/TypeT5/README.md), and [TypeGen](other_tools/TypeGen/README.md). Pass the same 12-project list and `TYPYBENCH_ROOT`. The [baseline evidence notes](results/rq1/baselines/README.md) identify the selected TypeGen/TypeT5 measurements and missing final TIGER outputs. Do not use the excluded partial/intermediate baseline exports as complete paper results. Downloaded checkpoints and TypeGen demonstration data are external prerequisites.

## RQ2: frontier-model generalization

After dataset preparation with `--sample` and exporting `OPENAI_API_KEY`:

```bash
python scripts/reproduce.py rq2 --system aider
python scripts/reproduce.py rq2 --system salt
```

The wrapper selects GPT-5.5, `repo_sample10_seed42`, the saved file-selection manifest, and the precision-only evaluation used for Table V. Results go to `reproduction_runs/rq2/openai-gpt55/SYSTEM/`. The saved result evaluates 1,606 annotated slots out of 1,627 candidate slots and reports **92.71% / 93.09%**. The excluded 21 slots are recorded in [excluded_slots.csv](results/rq2/excluded_slots.csv). New runs may have different annotation coverage; inspect the denominator rather than assuming it is fixed to 1,606.

## RQ3: ablation study

Table VI uses GPT-OSS and five ablations against full SALT:

```bash
for variant in full forward_only callee_first no_static_filling no_context_compression no_feedback_propagation; do
  python scripts/reproduce.py rq3 --variant "$variant"
done
python experiments/ablations/summarize_ablation.py reproduction_runs/rq3/cerebras-gpt
```

| Variant | Change | Archived accuracy |
|---|---|---:|
| `full` | Full SALT | 84.06% |
| `forward_only` | Pyrefly parameter inference + LLM, without backward inference | 81.16% |
| `callee_first` | Pure callee-first ordering | 82.45% |
| `no_static_filling` | Keep static hints; disable direct static annotation | 83.06% |
| `no_context_compression` | Full target file + ordinary Aider RepoMap | 83.31% |
| `no_feedback_propagation` | Freeze evidence after the initial static phase | 83.00% |

The full/component suite writes to `reproduction_runs/rq3/cerebras-gpt/VARIANT/run1/`, including raw/normalized evaluations and manifests. ForwardOnly and CalleeFirst use the legacy runner and write under `reproduction_runs/rq3/cerebras-gpt/VARIANT/`. The summarizer pairs only the three components against the new full run. See [the detailed component definitions](experiments/ablations/README.md).

For preparation without inference or analysis:

```bash
python experiments/ablations/run_ablation.py --model cerebras-gpt \
  --source-root "$TYPYBENCH_ROOT" --output-root reproduction_runs/prepared \
  --aider-source-root vendor --prepare-only
```

The archived legacy denominators are 12,352 (ForwardOnly), 12,858 (CalleeFirst) and 12,984 (full/components). This guide preserves those measurements and does not change the paper's metrics. Only the selected GPT-OSS conditions are included in [RQ3](results/rq3/README.md).

For Table VII, run the static-only configurations:

```bash
python scripts/reproduce.py static --system salt
python scripts/reproduce.py static --system pyrefly
```

Use the [HiTyper wrapper](other_tools/HiTyper/README.md) for the third static baseline. SALT's archived static precision/recall are **95.44% / 27.24%**. Static evaluation uses precision-only mode and reports total possible slots separately. Preserve the inferred count and denominator when calculating recall.

## RQ4: case study

RQ4 is a qualitative case study and has no separate experiment run or directory in this artifact. Its selected GLM-4.7 predictions and interaction logs are included under [RQ1](results/rq1/README.md).

## Section V-A: type-checker results and standalone `Any`

After preparing TypyBench (`TYPYBENCH_ROOT`), reproduce the Section V-A analysis over the six published RQ1 prediction snapshots without API keys:

```bash
python scripts/reproduce_section_va.py
```

This reproduces the standalone `Any` usage and mismatch rates (+82.3% Aider vs. SALT; 66.7% vs. 49.0% mismatched) and runs Pyrefly 1.0.0 over all six RQ1 snapshots to report type-related alarms beyond `original_repo`. Pass `--mismatch-relaxation --projects flake8 --max-per-project 20` to also exercise the per-mismatch `Any`-replacement check.

## Validation boundary

Release validation covers clean environment installation, imports, input hashes, preparation, API-free static inference/evaluation, command construction, component-policy tests, prediction snapshots and selected table regeneration. It does not rerun the paid 12-project LLM matrix or the GPU baselines. Transcript coverage and historical usage accounting are documented alongside the RQ1 logs. Baseline evidence gaps are explicitly identified rather than filled with outputs from a different run.
