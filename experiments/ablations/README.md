# SALT component ablations

For portable installation, dataset preparation and all five paper ablations, start with [REPRODUCING.md](../../REPRODUCING.md#rq3-ablation-study).

This suite runs Full SALT and three independently changed conditions. The default GPT-OSS configuration uses the paper's 12 projects, identical pristine `repo_stripped` inputs, the existing scheduling and retry policy, temperature 0, and a 16,384-token repository-map budget. Full SALT uses `filtered` context, matching the selected GPT-OSS SALT run. The configured output cap is null, so the model's existing cap is retained.

| Variant | Static source filling | Context construction | Feedback |
| --- | --- | --- | --- |
| `full` | Enabled | Pruned target file + TypeRepoMap | Enabled |
| `no_static_filling` | Disabled; shadow analysis supplies evidence and hints | Pruned target file + TypeRepoMap | Enabled |
| `no_context_compression` | Enabled | Full target file + standard Aider RepoMap | Enabled |
| `no_feedback_propagation` | Initial static phase only | Pruned target file + TypeRepoMap, from the initial snapshot | Disabled |

The annotation prompt, edit format, model, map budget, top-k policy and validation/retry policy are shared. Do not use `--aider-only`, `--no-backward-inference` or `--edit-format diff` to represent these ablations. All suite conditions disable Aider's auto-lint reflections and accept only the target function's annotations/imports, including the full-file condition.

## Run

For Cerebras GPT-OSS, use `--model cerebras-gpt`. Its configuration is `configs/cerebras-gpt.json`: `cerebras/gpt-oss-120b`, temperature 0, a 16,384-token map budget, filtered context, no explicit output cap, and the same 12 projects. It uses the existing `CEREBRAS_API_KEY` environment variable through Aider's native Cerebras provider. `api_base` is intentionally empty, which also clears inherited OpenAI endpoint overrides in the child process. No API key is stored in this configuration.

For example, launch the first Cerebras ablation into its own new output root:

```bash
python experiments/ablations/run_ablation.py --model cerebras-gpt --variants no_static_filling --output-root reproduction_runs/cerebras_gpt_no_static_filling_run1 --aider-source-root vendor
```

Prepare all 48 project copies and reproducibility manifests without analysis or model calls:

```bash
python experiments/ablations/run_ablation.py --model cerebras-gpt --prepare-only
```

Run Full SALT and the three ablations, once across the 12 projects:

```bash
python experiments/ablations/run_ablation.py --model cerebras-gpt
```

Run selected projects:

```bash
python experiments/ablations/run_ablation.py --model cerebras-gpt --projects flake8 pre-commit-hooks
```

The published measurements contain one selected run per condition. Use a separate `--output-root` when changing the project list, configuration, input or inference code. Resuming requires identical manifests. Completed projects are skipped; incomplete projects restart from pristine input, with their previous output retained in `attempts/`. Projects and conditions run sequentially on the shared model server.

`--dry-run` exercises static/candidate discovery without model calls. It has a distinct progress status and is never considered a completed experiment.

By default the suite resolves and pins the installed Aider package for all four conditions. Install the bundled fork, then pass `--aider-source-root vendor` to use the vendored fork instead, with a new output root. The launcher changes only TypeAnnotationCoder's repo-map class; annotation prompts and SEARCH/REPLACE processing are preserved.

## Output and evaluation

Results are under:

```text
ablation_runs/cerebras-gpt/<variant>/run<N>/
  config.json                       # Config, package/code/input hashes, fixed evaluation slots
  progress.json                     # Per-project success, calls, usage and accuracy
  work/<project>/                   # Inferred project source
  logs/<project>/attempt<N>/
    runner.log
    aider.log
    llm_attempts.json
    static_evidence.json            # No-filling: retained types/hints and zero output static fills
    initial_evidence.json           # No-feedback: initial source hashes and hints
  evaluation/<project>.raw.json     # Before final normalization
  evaluation/<project>.json         # After shared normalization
  attempts/<project>/attempt<N>/    # Preserved output of interrupted/failed attempts
```

No-filling runs static analysis to convergence on one persistent private copy. Static signature evidence and hints are retained, but completion/candidate tracking uses real, unfilled source. At subsequent static phases, accepted LLM annotations are synchronized into this copy and the runner's incremental focus is used; analysis caches and static state are retained. Within a top-k batch, LLM signatures and hints refresh in memory, matching Full SALT's schedule, without an additional static convergence phase. Shadow synchronization still adds overhead; elapsed time includes that experimental isolation overhead.

No-feedback retains the whole initial static phase, including its internal convergence. After that phase, scheduling evidence, hints and context are frozen. Only completion and retry bookkeeping change. Model edits are transferred to the real output, and all snapshot code is restored before the next request. Validation and normalization use the initial neighbors plus the current target; other generated annotations do not feed back into later requests or final cross-function normalization.

Evaluation fixes the same ground-truth slot denominator in all conditions. Missing annotations and missing/unparseable output files count as wrong. Ground truth is used by evaluation and the existing final alias normalization, not by the shadow inference or model context. Both raw and normalized outcomes are retained for inspection.

`llm_calls` retains the existing runner's definition: one Aider invocation, which can contain additional model requests for malformed edits. Input/output token usage comes from Aider's reported totals; reasoning/cache subtotals are not added again. Attempts with missing token reports are flagged, and incomplete token usage is excluded from token significance tests. Prior failed-project attempt costs remain in their own records and are not presented as a successful project run's cost.

## Paired outcomes

```bash
python experiments/ablations/summarize_ablation.py ablation_runs/cerebras-gpt
```

This writes `project_outcomes.csv` and `paired_statistics.json`. For each of the three ablations, accuracy, calls and tokens are paired against Full SALT. The project is the statistical unit. Reports include a 95% paired project bootstrap CI and a two-sided exact signed-rank sign-randomization test with ties handled by average ranks and zeros omitted. Holm adjustment covers the three comparisons separately for each metric. Inferential statistics are withheld until all configured projects have complete pairs and at least two projects are available. A single project/run outcome is a point estimate, not a within-project confidence interval.

## Direct runner options

`run_type_inference.py` also accepts `--no-static-filling`, `--no-context-compression`, and `--no-feedback-propagation`. Its ordinary defaults are preserved; use the suite for the paired paper configuration and automatic isolation of outputs.

Selected measurements and prediction snapshots are in [results/rq3](../../results/rq3/README.md). Rebuild their tables without model access using `python scripts/build_paper_tables.py --check`.
