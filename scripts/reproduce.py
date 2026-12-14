#!/usr/bin/env python3
"""Launch a paper experiment with explicit settings and isolated output paths."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = list(json.loads((ROOT / "reproduce/benchmark.json").read_text())["projects"])
COMPONENTS = ("no_static_filling", "no_context_compression", "no_feedback_propagation")


def commands(args):
    python = sys.executable
    projects = args.projects or PROJECTS
    model = "openai-gpt55" if args.rq == "rq2" else args.model
    if args.rq == "rq3" and model != "cerebras-gpt":
        raise ValueError("Paper RQ3 uses --model cerebras-gpt")
    if args.rq == "rq3" and args.variant in ("full", *COMPONENTS):
        command = [python, "experiments/ablations/run_ablation.py", "--model", model,
                   "--variants", args.variant, "--projects", *projects,
                   "--source-root", str(args.data_root), "--output-root", str(args.output_root / "rq3"),
                   "--aider-source-root", str(ROOT / "vendor")]
        if args.api_base is not None:
            command += ["--api-base", args.api_base]
        if args.model_name:
            command += ["--model-name", args.model_name]
        if args.api_key_env:
            command += ["--api-key-env", args.api_key_env]
        if args.dry_run:
            command += ["--dry-run"]
        if args.stage == "evaluate":
            return [[python, "experiments/ablations/summarize_ablation.py", str(args.output_root / "rq3" / model)]]
        # Component runs save raw + normalized evaluations themselves.
        return [command]
    condition = args.variant if args.rq == "rq3" else args.system
    output = (
        args.output_root / args.rq / condition
        if args.rq == "static"
        else args.output_root / args.rq / model / condition
    )
    infer = [python, "experiments/my_experiment_pipeline.py", "--model", model,
             "--projects", *projects, "--output-root", str(output),
             "--context-mode", "filtered", "--temperature", "1" if model == "cerebras-glm47" else "0",
             "--aider-map-tokens", "49152" if model == "cerebras-glm47" else "16384"]
    mode = f"pipeline_{model}"
    if args.rq == "static":
        if args.system == "aider":
            raise ValueError("Use --system salt or pyrefly for static analysis")
        infer += ["--pyrefly-only" if args.system == "pyrefly" else "--static-only"]
        mode = "pyrefly" if args.system == "pyrefly" else "pipeline_static"
    elif args.rq == "rq3":
        if args.variant == "forward_only":
            infer += ["--pyrefly-params-llm"]
            mode = f"pyrefly_llm_{model}"
        elif args.variant == "callee_first":
            infer += ["--pure-callee-first-llm"]
            mode += "_pure_callee_first"
    elif args.system == "aider":
        infer += ["--aider-only", "--context-mode", "full"]
        mode = f"aider_{model}"
    elif args.system != "salt":
        raise ValueError("Use --system salt or aider for RQ1/RQ2")
    if args.rq == "rq2":
        infer += ["--src-suffix", "sample10_seed42"]
        mode += "_sample10_seed42"
    for flag, value in (("--api-base", args.api_base), ("--model-name", args.model_name), ("--api-key-env", args.api_key_env)):
        if value is not None:
            infer += [flag, value]
    if args.dry_run:
        infer += ["--dry-run"]
    work = output / f"processed_typybench_{mode}_run1"
    evaluate = [python, "experiments/evaluate_typybench.py", "--work-dir", str(work),
                "--projects", *projects, "--no-parallel", "--output-dir", str(output / "evaluation")]
    if args.rq in ("rq2", "static"):
        evaluate += ["--precision-only"]
    if args.rq == "rq2":
        evaluate += ["--strip-suffix", "sample10_seed42", "--sample-manifest", "auto"]
    if args.stage == "infer" or args.dry_run:
        return [infer]
    if args.stage == "evaluate":
        return [evaluate]
    return [infer, evaluate]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rq", choices=["rq1", "rq2", "rq3", "static"])
    parser.add_argument("--model", choices=["gemma", "cerebras-gpt", "cerebras-glm47"], default="cerebras-gpt")
    parser.add_argument("--system", choices=["salt", "aider", "pyrefly"], default="salt")
    parser.add_argument("--variant", choices=["full", "forward_only", "callee_first", *COMPONENTS], default="full")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("TYPYBENCH_ROOT", ROOT / "data/typybenchdata")))
    parser.add_argument("--output-root", type=Path, default=ROOT / "reproduction_runs")
    parser.add_argument("--projects", nargs="+", choices=PROJECTS)
    parser.add_argument("--stage", choices=["all", "infer", "evaluate"], default="all")
    parser.add_argument("--api-base", help="OpenAI-compatible endpoint URL for local GPU servers or custom gateways (e.g., http://localhost:9000/v1)")
    parser.add_argument("--model-name", help="Override the provider-qualified model identifier (e.g., openai/gpt-5.5, anthropic/claude-sonnet-4-5)")
    parser.add_argument("--api-key-env", help="Environment variable holding the API key (overrides default provider lookup / SALT_API_KEY)")
    parser.add_argument("--plan", action="store_true", help="Print commands without executing them")
    parser.add_argument("--dry-run", action="store_true", help="Exercise the runner without LLM calls; no completed evaluation")
    args = parser.parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    try:
        steps = commands(args)
    except ValueError as error:
        parser.error(str(error))
    env = dict(os.environ, TYPYBENCH_ROOT=str(args.data_root))
    print(f"TYPYBENCH_ROOT={shlex.quote(str(args.data_root))}", flush=True)
    if not args.plan and args.stage != "evaluate":
        verify = [sys.executable, "scripts/prepare_typybench.py", "--data-root", str(args.data_root),
                  "--projects", *(args.projects or PROJECTS), "--verify-only"]
        if args.rq == "rq2":
            verify += ["--sample"]
        subprocess.run(verify, cwd=ROOT, env=env, check=True)
    for command in steps:
        print(shlex.join(command), flush=True)
        if not args.plan:
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
