#!/usr/bin/env python3
"""Fast, API-free Kick-the-Tires check for the SALT artifact.

Verifies environment setup, runs SALT's static propagation, query prioritization,
type-guided context construction, dry-run loop, and evaluator on the paper's
Figure 1 motivating example, and checks all archived RQ1-RQ3 evidence files.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
from importlib.resources import files as resource_files
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOT = ROOT / "examples/kick_the_tires"
PROJECT_NAME = "motivating_example"


def _step(title: str) -> None:
    print(f"\n==> {title}", flush=True)


def check_environment() -> None:
    _step("1/5 Checking Python environment and bundled Aider fork")
    import aider
    from aider.coders.type_annotation_coder import TypeAnnotationCoder  # noqa: F401
    from aider.type_repomap import TypeRepoMap  # noqa: F401
    import jedi
    import libcst

    aider_path = Path(aider.__file__).resolve()
    expected_vendor = (ROOT / "vendor/aider").resolve()
    if not aider_path.is_relative_to(expected_vendor):
        raise RuntimeError(
            f"Expected bundled Aider under {expected_vendor}, but imported {aider_path}. "
            "Install with: python -m pip install -c reproduce/constraints-py313.txt -e '.[reproduce,dev]' -e ./vendor"
        )
    tags_query = resource_files("aider").joinpath("queries/tree-sitter-language-pack/python-tags.scm")
    if not tags_query.is_file():
        raise RuntimeError("Missing bundled tree-sitter python-tags.scm inside vendor/aider")

    pyrefly_bin = Path(sys.executable).parent / "pyrefly"
    pyrefly_cmd = str(pyrefly_bin) if pyrefly_bin.exists() else shutil.which("pyrefly")
    if not pyrefly_cmd:
        raise RuntimeError("pyrefly executable not found in active environment")
    pyrefly_ver = subprocess.run(
        [pyrefly_cmd, "--version"], text=True, capture_output=True, check=True
    ).stdout.strip()

    print(f"  [PASS] Python {sys.version.split()[0]}")
    print(f"  [PASS] Bundled Aider: {aider_path}")
    print(
        f"  [PASS] libcst {importlib.metadata.version('libcst')}, "
        f"jedi {jedi.__version__}, {pyrefly_ver}"
    )


def run_static_and_inspect(output_root: Path) -> Path:
    _step("2/5 Running SALT static inference, prioritization, and type-guided context (Paper Fig. 1)")
    static_out = output_root / "static"
    env = dict(
        os.environ,
        TYPYBENCH_ROOT=str(EXAMPLE_ROOT),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
    )
    subprocess.run(
        [
            sys.executable,
            "experiments/my_experiment_pipeline.py",
            "--model",
            "cerebras-gpt",
            "--static-only",
            "--projects",
            PROJECT_NAME,
            "--output-root",
            str(static_out),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )

    work_dir = static_out / "processed_typybench_pipeline_static_run1"
    inferred_file = work_dir / PROJECT_NAME / "example.py"
    inferred_src = inferred_file.read_text(encoding="utf-8")

    expected_signatures = [
        "def internal(name: str):",
        "def external(name: str):",
        "def pack(paths, name: str, msg: str):",
        "def print_log(name: str, msg: str) -> None:",
    ]
    for sig in expected_signatures:
        if sig not in inferred_src:
            raise AssertionError(f"Expected static annotation not found: {sig!r}\n\n{inferred_src}")

    print("  [PASS] Forward + backward propagation matched Paper Figure 3:")
    for sig in expected_signatures:
        print(f"         {sig}")

    # Inspect SALT query prioritization & type-guided context on the resulting state
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import run_type_inference as rti

    proj_dir = work_dir / PROJECT_NAME
    proj = rti.parse_project(proj_dir)
    ua = rti.UsageAnalysis(proj, add_override_usages=True)
    annotated_sigs = rti.read_annotated_sigs(proj)
    pipeline = rti.TypeInferencePipeline(proj, annotated_sigs, use_backward_inference=True, ua=ua)
    hints_map = pipeline.apply_backward_inference(workers=1, verbose=False)
    scores = pipeline.select_next(top_k=None, cached_hints=hints_map)
    if not scores:
        raise AssertionError("Expected unresolved LLM candidates after static phase")

    top = scores[0]
    if top.path.path != "pack":
        raise AssertionError(f"Expected top prioritized candidate 'pack', got {top.path}")

    annotated_params = {"name", "msg"}
    hint_text = rti._format_static_hints(top, annotated_params=annotated_params)
    if "paths: candidate type list[str] | Unknown" not in hint_text:
        raise AssertionError(f"Expected static hint for 'paths', got:\n{hint_text}")

    ctx = rti.build_filtered_context(inferred_file, top.path, ua, annotated_sigs)
    if "def print_log(name: str, msg: str) -> None:\n    ..." not in ctx:
        raise AssertionError(f"Expected annotated callee print_log to be pruned to signature:\n{ctx}")

    print(
        f"  [PASS] Query prioritization selected top target: {top.path} "
        f"(impact={top.cascade_count}, richness={top.richness_score:.2f})"
    )
    print(f"  [PASS] Type-guided hint for unresolved slot: {hint_text.splitlines()[-1].strip()}")
    print("  [PASS] Type-guided context pruned annotated callee bodies to signatures")
    return work_dir


def run_dry_run_check(output_root: Path) -> None:
    _step("3/5 Checking SALT LLM pipeline dry-run (no API calls)")
    dry_out = output_root / "dry_run"
    env = dict(
        os.environ,
        TYPYBENCH_ROOT=str(EXAMPLE_ROOT),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
    )
    subprocess.run(
        [
            sys.executable,
            "experiments/my_experiment_pipeline.py",
            "--model",
            "cerebras-gpt",
            "--projects",
            PROJECT_NAME,
            "--output-root",
            str(dry_out),
            "--context-mode",
            "filtered",
            "--dry-run",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    progress = json.loads(
        (dry_out / "logs/typybench_pipeline_cerebras-gpt_run1/progress.json").read_text(encoding="utf-8")
    )
    entry = progress[PROJECT_NAME]
    if entry["status"] != "dry_run" or entry["llm_calls"] != 0:
        raise AssertionError(f"Unexpected dry-run progress entry: {entry}")
    print(f"  [PASS] Dry-run completed cleanly (status={entry['status']}, llm_calls={entry['llm_calls']})")


def run_evaluation_check(work_dir: Path, output_root: Path) -> None:
    _step("4/5 Running shared exact-match evaluator against ground truth")
    eval_out = output_root / "evaluation"
    env = dict(os.environ, TYPYBENCH_ROOT=str(EXAMPLE_ROOT))
    subprocess.run(
        [
            sys.executable,
            "experiments/evaluate_typybench.py",
            "--work-dir",
            str(work_dir),
            "--projects",
            PROJECT_NAME,
            "--no-parallel",
            "--precision-only",
            "--output-dir",
            str(eval_out),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    csv_path = eval_out / "eval_processed_typybench_pipeline_static_run1_all.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise AssertionError(f"Expected 1 evaluated project row, found {len(rows)}")
    row = rows[0]
    exact_correct = int(row["exact_correct"])
    inferred = int(row["total"])
    precision = float(row["exact_precision"])
    if inferred < 6 or exact_correct != inferred:
        raise AssertionError(
            f"Expected >=6 statically inferred slots at 100% precision, got {exact_correct}/{inferred} ({precision:.2%})"
        )
    print(
        f"  [PASS] Static evaluation: {exact_correct}/{inferred} correct "
        f"(precision={precision * 100:.2f}%, total ground-truth slots={row['total_possible']})"
    )


def run_artifact_verification() -> None:
    _step("5/5 Verifying archived RQ1-RQ3 evidence files, logs, and paper tables")
    subprocess.run([sys.executable, str(ROOT / "scripts/verify_artifacts.py")], cwd=ROOT, check=True)
    print("  [PASS] All archived RQ1-RQ3 artifacts and paper tables verified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory for kick-the-tires outputs (default: temporary directory, or reproduction_runs/kick_the_tires with --keep-output)",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="Keep generated files under --output-root (default: reproduction_runs/kick_the_tires)",
    )
    parser.add_argument(
        "--skip-artifacts",
        action="store_true",
        help="Skip scripts/verify_artifacts.py for a faster (~5s) environment and pipeline smoke check",
    )
    args = parser.parse_args()

    check_environment()

    if args.output_root is not None:
        output_root = args.output_root.expanduser().resolve()
        if output_root.exists():
            shutil.rmtree(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        work_dir = run_static_and_inspect(output_root)
        run_dry_run_check(output_root)
        run_evaluation_check(work_dir, output_root)
        print(f"\nOutputs saved in: {output_root}")
    elif args.keep_output:
        output_root = (ROOT / "reproduction_runs/kick_the_tires").resolve()
        if output_root.exists():
            shutil.rmtree(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        work_dir = run_static_and_inspect(output_root)
        run_dry_run_check(output_root)
        run_evaluation_check(work_dir, output_root)
        print(f"\nOutputs saved in: {output_root}")
    else:
        with tempfile.TemporaryDirectory(prefix="salt_kick_the_tires_") as td:
            output_root = Path(td)
            work_dir = run_static_and_inspect(output_root)
            run_dry_run_check(output_root)
            run_evaluation_check(work_dir, output_root)

    if args.skip_artifacts:
        _step("5/5 Skipping archived artifact verification (--skip-artifacts)")
    else:
        run_artifact_verification()

    print("\n[OK] Kick-the-Tires passed: SALT installation and pipeline are ready.")


if __name__ == "__main__":
    main()
