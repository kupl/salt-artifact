# RQ1 LLM interaction logs

Saved interactions for the seven LLM configurations corresponding to Tables III–IV of **Prompt Less, Infer More: Static Analysis-Guided LLM Type Annotation for Python**. Each configuration covers all 12 benchmark projects. These are collected from the archived experiments; no model was called to create this bundle.

| Run directory | System / model | Recorded calls | Input tokens | Output tokens |
|---|---|---:|---:|---:|
| `gemma_aider` | Aider / Gemma4 | 5,507 | 126,826,286 | 1,088,934 |
| `gemma_salt` | SALT / Gemma4 | 3,300 | 26,626,980 | 327,547 |
| `gptoss_aider` | Aider / GPT-OSS | 4,733 | 95,331,747 | 2,517,699 |
| `gptoss_salt` | SALT / GPT-OSS | 3,167 | 22,782,690 | 2,161,243 |
| `glm_aider` | Aider / GLM-4.7 | 4,752 | 119,160,218 | 3,770,035 |
| `glm_salt` | SALT / GLM-4.7 | 3,146 | 22,765,302 | 2,215,119 |
| `typegen_gptoss` | TypeGen / GPT-OSS | 13,702 | 21,484,673 | 4,365,182 |

The bundle contains 84 project logs and seven run metadata files, compressed individually with gzip. TIGER and TypeT5 use fine-tuned CodeT5 predictions and have no chat-model interaction logs in the paper's LLM-usage accounting. RQ2, RQ3 and RQ4 are outside this bundle's scope.

## Read and verify

From the repository root, with Python 3.10+ and no API keys or dataset:

```bash
python scripts/export_rq1_logs.py --verify

# Task prompts, filtered code context and rendered model output for SALT:
gzip -dc results/rq1/llm_logs/gptoss_salt/flake8/aider.log.gz | less

# Per-target TypeGen prompts, completions and token usage:
gzip -dc results/rq1/llm_logs/typegen_gptoss/flake8/results.json.gz | python -m json.tool | less
```

- [coverage.csv](coverage.csv): one row per run/project, archive path, record counts, first-usage totals, all printed usage totals and evaluation alignment.
- [run_summary.csv](run_summary.csv): the same counts aggregated over projects.
- [observations.csv](observations.csv): records without printed usage and empty TypeGen completions, identified by archive and one-based record number.
- [manifest.json](manifest.json): original paths, source and published-content SHA-256 hashes, compressed-file hashes, sizes, masking locations and references.

For Aider, a record starts at a line beginning `[PROMPT] `; for TypeGen it is an element of the JSON results array. The `flask_1234` / `fastapi_1234` keys in the Gemma Aider metadata map to `flask` / `fastapi` archive directories. Absolute paths in the historical data document provenance; they are not paths that readers need to create. The TypeGen metadata also retains its historical endpoint setting, which is not required to read or verify these archives.

Verification decompresses every archive, checks its published-content hash, recomputes all three CSV tables, and compares project usage with the frozen progress/summary metadata and run totals with the reference results. It reads only the public repository, not the original experiment directories.

## What was actually recorded

**Aider/SALT:** `aider.log.gz` contains the task prompt, filtered code context when enabled, and captured Aider stdout/stderr, including rendered model answers, edits, errors and usage lines. Some providers also emitted reasoning text. These are interaction transcripts, **not complete API request/response payloads**: the system messages, complete repo-map and full-file input context were not dumped on every call. Rendering may wrap model text. Missing context has not been reconstructed from later source snapshots.

**TypeGen:** `results.json.gz` preserves each target's `prompt`, `completions`, target identifiers, demonstration keys, token counts and annotation outcome. Reasoning token counts are retained; the runner did not save a separate reasoning-content field or the full provider response object. There are 49 records with empty completions and zero recorded output tokens; these records are retained rather than filled in or dropped.

**Usage accounting:** the historical Aider wrapper counts one invocation per `[PROMPT]` block and reads the **first** `Tokens:` line in that block. Repeating that procedure matches all 72 project progress records and the paper's six Aider/SALT run totals exactly. The transcripts also contain 958 additional usage lines from Aider's internal follow-up/retry activity. Summing every usage line produces higher totals; those sums are exposed separately as `all_usage_input_tokens` / `all_usage_output_tokens`. The recorded call counts are wrapper invocations, not a verified count of all provider requests. Two prompt blocks have no printed usage line, as identified in `observations.csv`. The published paper totals have not been replaced with a new accounting method.

## Correspondence to selected evaluations

The six progress JSON files match the selected source SHA-256 hashes in [reference.json](../reference.json). The five non-Gemma-Aider prediction snapshots were previously aligned to their saved evaluations. Selected snapshots are published under `../predictions/`. The log check establishes project-level usage correspondence; it does not independently replay each edit.

**Gemma + Aider uses the selected stored run1 result: 9,353/12,984 = 72.03%.** The shared evaluator was rerun over all 12 project snapshots: every existing evaluation column matched, and the wrong-slot JSON was byte-identical to the saved current result. Its calls and token totals match these archived logs. The selected results are in [RQ1 results](../README.md), with source hashes and evaluation references in [provenance.json](../provenance.json). This establishes the selected evaluation and run-level usage correspondence; it does not replay every edit or recover unrecorded API context.

TypeGen's selected source directory is recorded in the manifest. Its 13,702 records reproduce the saved usage totals. The referenced [evaluation CSV](../baselines/typegen/evaluation.csv) contains 6,039 correct of 12,984 evaluated slots (46.51%). A new slot-by-slot alignment of TypeGen responses and that evaluation has not been performed.

## Public copies and provenance

The exporter masks three Bearer-token-shaped values in TypeGen FastAPI demonstration prompts with `[REDACTED_BEARER_TOKEN]`. Their validity as credentials was not tested. The manifest records the original byte offsets and both original and published hashes; no token values are included in the masking report. Other archived source bytes remain unchanged. Original files were not modified. The exporter also checks common provider-key/private-key patterns and literal credentials in its environment; this targeted check is not a comprehensive secret audit.

To rebuild from the original local experiments into a fresh directory:

```bash
python scripts/export_rq1_logs.py --build \
  --repo-source /path/to/original/StaticTyper \
  --typegen-source /path/to/selected_typegen_run \
  --output reproduction_runs/rq1_llm_logs
```

This command requires the archived source directories and rejects different progress/summary hashes or usage mismatches. The gzip headers use a fixed timestamp; the original sources are never overwritten. For ordinary readers, the bundled files and `--verify` are sufficient.
