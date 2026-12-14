[![DOI](https://zenodo.org/badge/1429953101.svg)](https://doi.org/10.5281/zenodo.23788803)

# SALT

Research artifact for **Prompt Less, Infer More: Static Analysis-Guided LLM Type Annotation for Python** ([arXiv:2610.41617](https://arxiv.org/abs/2610.41617)).

- **Reproducing the paper?** Jump to [Setup](#2-setup) → [Kick the Tires](#3-kick-the-tires-20s-no-api-key-or-dataset) → [Reproduction](#4-reproduction-no-api-key-required) (no API key needed).
- **Applying or extending SALT?** Jump to [Reusable](#5-reusable-run-salt-on-your-own-project--llm) and [Where to Extend SALT](#6-repository-layout--where-to-extend-salt).

---

## 1. Purpose

**SALT** (**S**tatic **A**nalysis-guided **L**LM **T**ype annotation) combines project-wide static type inference with LLM-based editing to annotate Python repositories accurately at much lower LLM cost:

1. **Forward & backward static inference** propagates types across callers and callees before invoking an LLM.
2. **Impact & richness prioritization** picks high-leverage functions whose annotations unlock further static propagation.
3. **Type-guided context construction** gives the LLM concise static hints while pruning irrelevant or already-annotated code.

### ICSE 2027 Badges Claimed

- **Artifacts Available**
  - Archived on Zenodo (`10.5281/zenodo.23788803`) under open-source licenses ([LICENSE](LICENSE), [vendor/LICENSE](vendor/LICENSE))
- **Artifacts Evaluated – Reusable**
  - Reproducible Docker and Python 3.13 environment ([Setup](#2-setup))
  - API-free Kick-the-Tires and paper reproduction ([Kick the Tires](#3-kick-the-tires-20s-no-api-key-or-dataset), [Reproduction](#4-reproduction-no-api-key-required))
  - Ready to reuse and extend on any Python project ([Reusable](#5-reusable-run-salt-on-your-own-project--llm), [Extend SALT](#6-repository-layout--where-to-extend-salt))

---

## 2. Setup

### Requirements

- **OS & Hardware**: Linux (`x86_64`), CPU only
- **Memory & Disk**: ~4 GB RAM, ~3 GB disk (+1.5 GB for TypyBench)
- **GPU (Optional)**: Only needed for local LLM serving (`Gemma 4`) or neural baselines (`TIGER`, `TypeT5`)

### Option A: Docker (Recommended)

```bash
docker build -t salt-artifact .
# Runs the ~20s API-free Kick-the-Tires check by default
docker run --rm salt-artifact
```

Interactive shell with mounted data/outputs and API keys:

```bash
docker run --rm -it \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/reproduction_runs:/workspace/reproduction_runs" \
  -e OPENAI_API_KEY -e CEREBRAS_API_KEY -e SALT_API_KEY \
  salt-artifact bash
```

### Option B: Local Python 3.13 Environment

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -c reproduce/constraints-py313.txt -e '.[reproduce,dev]' -e ./vendor
```

This installs SALT together with the bundled Aider fork (`vendor/aider`) and pinned LibCST 1.8.6, Jedi 0.20.0, and Pyrefly 1.0.0.

---

## 3. Kick the Tires (~20s, no API key or dataset)

Run a quick sanity check on the installation, the Paper Fig. 1 example ([examples/kick_the_tires](examples/kick_the_tires/README.md)), and the archived results:

```bash
python scripts/kick_the_tires.py
```

**Expected key output:**

```text
==> 1/5 Checking Python environment and bundled Aider fork
  [PASS] Python 3.13.12
  [PASS] Bundled Aider: <repo>/vendor/aider/__init__.py
  [PASS] libcst 1.8.6, jedi 0.20.0, pyrefly 1.0.0

==> 2/5 Running SALT static inference, prioritization, and type-guided context (Paper Fig. 1)
  [PASS] Forward + backward propagation matched Paper Figure 3:
         def internal(name: str):
         def external(name: str):
         def pack(paths, name: str, msg: str):
         def print_log(name: str, msg: str) -> None:
  [PASS] Query prioritization selected top target: example/pack (impact=3, richness=0.20)
  [PASS] Type-guided hint for unresolved slot: - paths: candidate type list[str] | Unknown  [source=callsite, Unknown present, 1 call site(s)]
  [PASS] Type-guided context pruned annotated callee bodies to signatures

==> 3/5 Checking SALT LLM pipeline dry-run (no API calls)
  [PASS] Dry-run completed cleanly (status=dry_run, llm_calls=0)

==> 4/5 Running shared exact-match evaluator against ground truth
  [PASS] Static evaluation: 6/6 correct (precision=100.00%, total ground-truth slots=13)

==> 5/5 Verifying archived RQ1-RQ3 evidence files, logs, and paper tables
  [PASS] All archived RQ1-RQ3 artifacts and paper tables verified

[OK] Kick-the-Tires passed: SALT installation and pipeline are ready.
```

---

## 4. Reproduction (No API Key Required)

All results in **RQ1–RQ3** and **Section V-A** can be reproduced **without any LLM API key**.

### Prepare TypyBench

Download `typybenchdata.zip` from [TypyBench](https://github.com/typybench/typybench#dataset-download-link) and prepare the 12 projects:

```bash
export TYPYBENCH_ROOT="$PWD/data/typybenchdata"
python scripts/prepare_typybench.py \
  --archive /path/to/typybenchdata.zip --data-root "$TYPYBENCH_ROOT" --sample
```

### Reproduce Paper Results

**1. Re-evaluate saved RQ1–RQ3 prediction snapshots** *(Tables III–VI)*

```bash
mkdir -p reproduction_runs/gemma_salt
tar -xzf results/rq1/predictions/gemma_salt.tar.gz -C reproduction_runs/gemma_salt
python experiments/evaluate_typybench.py \
  --work-dir reproduction_runs/gemma_salt \
  --output-dir reproduction_runs/evaluation
```

**Expected accuracy** (details in [results/rq1](results/rq1/README.md), [results/rq2](results/rq2/README.md), [results/rq3](results/rq3/README.md)):

| RQ1 & RQ2 (`results/rq{1,2}/predictions/`) | Aider | SALT |
|---|---:|---:|
| RQ1 — Gemma 4 | 72.03% | **76.76%** |
| RQ1 — GPT-OSS | 82.41% | **84.06%** |
| RQ1 — GLM-4.7 | 84.13% | **85.82%** |
| RQ2 — GPT-5.5 (10% sample) | 92.71% | **93.09%** |

| RQ3 Ablations (`results/rq3/predictions/`, GPT-OSS) | Accuracy |
|---|---:|
| Full SALT | **84.06%** |
| NoCompression | 83.31% |
| NoStaticFill | 83.06% |
| NoFeedback | 83.00% |

**2. Table VII — live static inference**

```bash
python scripts/reproduce.py static --system salt
python scripts/reproduce.py static --system pyrefly
```

| System | Recall | Precision |
|---|---:|---:|
| **SALT (static)** | **27.24%** | **95.44%** |
| Pyrefly | 25.15% | 89.45% |

**3. Section V-A — type-checker alarms and standalone `Any`**

```bash
python scripts/reproduce_section_va.py
```

| Metric | Aider | SALT |
|---|---:|---:|
| Standalone `Any` predictions | 1,322 | **725** |
| Standalone `Any` mismatch rate | 66.7% (882) | **49.0%** (355) |

Also reports Pyrefly type-related alarms across all six RQ1 snapshots.

For specialized baselines (`TIGER`, `TypeT5`, `TypeGen`, `HiTyper`) and benchmark notes, see [REPRODUCING.md](REPRODUCING.md).

---

## 5. Reusable: Run SALT on Your Own Project & LLM

API keys (or a local GPU server) are only needed for **new projects** or **fresh LLM runs**. Set keys in your shell or a `.env` file (see [.env.example](.env.example)).

### Annotate Any Python Repository (`run_type_inference.py`)

`run_type_inference.py` is SALT's main CLI and edits files in place — run on a copy or clean Git working tree.

**1. Static analysis only** *(no API key)*

```bash
python run_type_inference.py /path/to/repo --static-only
```

**2. Cloud API** *(OpenAI, Cerebras, Anthropic, Gemini, OpenRouter)*

```bash
export OPENAI_API_KEY="sk-..."   # or CEREBRAS_API_KEY / SALT_API_KEY
python run_type_inference.py /path/to/repo \
  --model openai/gpt-5.5 --context-mode filtered
```

**3. Local GPU server** *(vLLM, SGLang, Ollama — no API key needed)*

```bash
python run_type_inference.py /path/to/repo \
  --model openai/google/gemma-4-E4B-it \
  --api-base http://127.0.0.1:9000/v1 \
  --context-mode filtered
```

**4. Custom key variable or gateway**

```bash
export MY_CLAUDE_KEY="sk-ant-..."
python run_type_inference.py /path/to/repo \
  --model anthropic/claude-sonnet-4-5 \
  --api-key-env MY_CLAUDE_KEY \
  --context-mode filtered
```

**Common options** *(see `python run_type_inference.py --help` for all flags)*:

| Option | Description |
|---|---|
| `--model <provider>/<model>` | Model ID (e.g., `openai/gpt-5.5`, `cerebras/gpt-oss-120b`) |
| `--api-base <URL>` / `--api-key-env <VAR>` | Local GPU / custom endpoint URL and custom API key variable |
| `--context-mode {filtered,full}` | `filtered` = SALT pruned context (recommended); `full` = entire file |
| `--static-only` / `--pyrefly-only` | Static analysis only (no LLM calls) |
| `--dry-run` | Preview static inference and LLM candidates without editing files |
| `--backward-workers N` / `--llm-top-k K` | Parallel workers / LLM candidates per round (default: 5%) |

### Re-run Paper Benchmarks from Scratch (`scripts/reproduce.py`)

Runs the 12 TypyBench projects with paper settings (add `--projects pre-commit-hooks` for a quick test, or `--plan` / `--dry-run` to preview).

**1. RQ1** *(Tables III–IV: `--model {gemma, cerebras-gpt, cerebras-glm47}`, `--system {salt, aider}`)*

```bash
export CEREBRAS_API_KEY="csk-..."
python scripts/reproduce.py rq1 --model cerebras-gpt --system salt
```

With a local Gemma 4 GPU server:

```bash
python scripts/reproduce.py rq1 --model gemma --system salt \
  --api-base http://127.0.0.1:9000/v1 --model-name openai/google/gemma-4-E4B-it
```

**2. RQ2** *(Table V, GPT-5.5 on 10% sample: `--system {salt, aider}`)*

```bash
export OPENAI_API_KEY="sk-..."
python scripts/reproduce.py rq2 --system salt
```

**3. RQ3** *(Table VI ablations: `--variant {full, forward_only, callee_first, no_static_filling, no_context_compression, no_feedback_propagation}`)*

```bash
export CEREBRAS_API_KEY="csk-..."
python scripts/reproduce.py rq3 --variant no_static_filling
```

---

## 6. Repository Layout & Where to Extend SALT

### Data & Results Layout

```text
examples/kick_the_tires/   # Paper Fig. 1 micro-benchmark (original + stripped)
reproduce/                 # Pinned Python 3.13 constraints and TypyBench file hashes
results/
  rq1/                     # Tables III–IV CSVs, 6 prediction snapshots (.tar.gz), 84 LLM logs
  rq2/                     # Table V CSVs, GPT-5.5 snapshots, 10% seed-42 manifests
  rq3/                     # Tables VI–VII CSVs, ablation & static predictions, hint evidence
other_tools/               # Baseline adapters (TIGER, TypeT5, TypeGen, HiTyper)
tests/                     # Unit and integration tests (`pytest`)
```

### Where to Extend SALT

| Goal | File | Entry Points |
|---|---|---|
| Static inference rules | [type_inference_pipeline.py](type_inference_pipeline.py) | `BackwardInferenceEngine`, `TypeInferencePipeline` |
| Call graph & CST parsing | [usage_analysis.py](usage_analysis.py) | `PythonProject`, `UsageAnalysis` |
| LLM query prioritization | [type_inference_pipeline.py](type_inference_pipeline.py) | `TypeInferencePipeline.select_next` |
| Prompts, hints & context pruning | [run_type_inference.py](run_type_inference.py) | `AIDER_PROMPT_TEMPLATE`, `_format_static_hints`, `build_filtered_context` |
| Repo map & edit format | [vendor/aider/](vendor/README.md) | `TypeAnnotationCoder`, `TypeRepoMap` |
| Ablation isolation policies | [ablation_support.py](ablation_support.py) | `AblationSupport` |
| LLM providers & API keys | [llm_config.py](llm_config.py) | `PROVIDER_API_KEY_ENV`, `resolve_llm_config` |
| Benchmarks & evaluation | [experiments/evaluate_typybench.py](experiments/evaluate_typybench.py) | `my_experiment_pipeline.py`, `evaluate_typybench.py` |
