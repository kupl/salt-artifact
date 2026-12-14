#!/usr/bin/env python3
"""Run Full SALT and three independent ablations on identical project copies."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import run_type_inference as rti
import evaluate_typybench as evaluation
import postprocess_type_aliases as postprocess
from my_experiment_pipeline import _write_aider_model_settings


VARIANTS = {
    "full": {},
    "no_static_filling": {"use_static_filling": False},
    "no_context_compression": {"use_context_compression": False},
    "no_feedback_propagation": {"use_feedback_propagation": False},
}


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_hashes(root: Path):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
        if not p.is_symlink() and not any(x in p.relative_to(root).parts for x in (".git", ".venv", "venv", "__pycache__"))
    }


def fixed_slots(project: str, source_root: Path):
    """Capture the evaluator's GT slots before any condition is run."""
    root = source_root / project / "original_repo"
    if not root.is_dir():
        raise FileNotFoundError(f"Ground truth for evaluation not found: {root}")
    roots = [p for p in (root, root / "src") if p.exists()]
    slots = []
    for path in evaluation._py_files(root, evaluation.PROJECT_EXCLUDE_DIRS.get(project)):
        anns, _, _ = evaluation._collect_file(path, roots)
        relative = path.relative_to(root).as_posix()
        for function, ann in anns.items():
            for param, typ in ann["args"]:
                if typ is not None and param not in {"self", "cls"}:
                    slots.append({"file": relative, "function": function, "param": param, "gt_type": typ})
            if ann["return"] is not None:
                slots.append({"file": relative, "function": function, "param": "return", "gt_type": ann["return"]})
    return slots


def evaluate_fixed(project: str, work_root: Path, slots):
    """Missing/unparseable output files count as wrong, with the same denominator."""
    result = evaluation.evaluate_project(project, work_root)
    if result is None:
        result = {"project": project, "n_funcs": 0, "total": 0,
                  "exact_correct": 0, "base_correct": 0, "wrong": []}
    project_root = work_root / project
    roots = [p for p in (project_root, project_root / "src") if p.exists()]
    files = {}
    skipped = []
    covered = 0
    for slot in slots:
        relative = slot["file"]
        if relative not in files:
            path = project_root / relative
            try:
                ast.parse(path.read_text(encoding="utf-8"))
                files[relative] = evaluation._collect_file(path, roots)[0]
            except (OSError, SyntaxError, UnicodeError):
                files[relative] = None
        anns = files[relative]
        if anns is None:
            skipped.append({**slot, "pred_type": None, "reason": "missing_or_invalid_file"})
            continue
        ann = anns.get(slot["function"], {})
        typ = ann.get("return") if slot["param"] == "return" else dict(ann.get("args", [])).get(slot["param"])
        covered += typ is not None
    total = len(slots)
    if result["total"] + len(skipped) != total:
        raise RuntimeError(f"Evaluator denominator changed: {project}: {result['total']} + {len(skipped)} != {total}")
    result["wrong"].extend(skipped)
    result.update(total=total, total_possible=total, covered_slots=covered,
                  coverage=covered / total if total else 0,
                  exact_acc=result["exact_correct"] / total if total else 0,
                  base_acc=result["base_correct"] / total if total else 0)
    return result


def annotation_slots(root: Path):
    result = set()
    for elem in rti.parse_project(root).all_funcs():
        sig = elem.get_signature()
        for name, ann in sig.params.items():
            if ann is not None:
                result.add((str(elem.path), name))
        if sig.returns is not None:
            result.add((str(elem.path), "return"))
    return result


def prepare_project(source: Path, destination: Path):
    if not destination.exists():
        shutil.copytree(source, destination, ignore_dangling_symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", ".aider.chat.history.md",
                                                     ".aider.input.history", ".aider.tags.cache*"))


def pinned_aider_source(explicit: Path | None):
    if explicit is not None:
        root = explicit.expanduser().resolve()
    else:
        spec = importlib.util.find_spec("aider")
        if spec is None or spec.origin is None:
            raise RuntimeError("Aider is not installed; pass --aider-source-root")
        root = Path(spec.origin).resolve().parent.parent
    if not (root / "aider" / "coders" / "type_annotation_coder.py").exists():
        raise RuntimeError(f"TypeAnnotationCoder is missing from {root}")
    return root


def run_project(args, config, variant, run_id, project, slots, aider_source):
    run_root = args.output_root / args.model / variant / f"run{run_id}"
    work_root = run_root / "work"
    work = work_root / project
    progress_file = run_root / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    previous = progress.get(project, {})
    if previous.get("done"):
        print(f"[resume] {variant}/run{run_id}/{project} already complete")
        return previous
    # A failed project restarts from pristine input. Retain its output and
    # measured cost as a separate attempt instead of warming a frozen snapshot
    # with annotations from a previous, incomplete run.
    attempt = int(previous.get("attempt", 0)) + 1
    if work.exists() and previous.get("attempt") and not args.prepare_only:
        archived = run_root / "attempts" / project / f"attempt{previous['attempt']}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        if archived.exists():
            raise RuntimeError(f"Attempt archive already exists: {archived}")
        work.rename(archived)
    source = args.source_root / project / "repo_stripped"
    prepare_project(source, work)
    if args.prepare_only:
        print(f"[prepared] {work}")
        return {"done": False, "prepared": True}
    log_dir = run_root / "logs" / project / f"attempt{attempt}"
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {"done": False, "status": "running", "attempt": attempt,
              "project": project, "variant": variant, "run": run_id,
              "log_dir": str(log_dir), "work_dir": str(work)}
    progress[project] = record
    write_json(progress_file, progress)
    model_settings = _write_aider_model_settings(
        log_dir, config["model"], config.get("temperature"), config.get("max_output_tokens"), None,
    )
    runner = rti.TypeInferenceRunner(
        work, model=config["model"], log_dir=log_dir,
        model_settings_file=str(model_settings) if model_settings else None,
        aider_map_tokens=config["map_tokens"], context_mode=config["context_mode"],
        llm_top_k=config.get("llm_top_k"), backward_workers=config["backward_workers"],
        baseline_path=log_dir / "pyrefly_baseline.json", dry_run=args.dry_run,
        aider_source_root=aider_source, verbose=args.verbose,
        **VARIANTS[variant],
    )
    start = time.perf_counter()
    try:
        with (log_dir / "runner.log").open("w", encoding="utf-8", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            runner.run()
            if not args.dry_run:
                raw = evaluate_fixed(project, work_root, slots)
                write_json(run_root / "evaluation" / f"{project}.raw.json", raw)
                before_postprocess = annotation_slots(work)
                initial_evidence = runner._ablation.frozen_root if variant == "no_feedback_propagation" else None
                postprocess.postprocess_project(project, work_root, evidence_root=initial_evidence)
                if annotation_slots(work) - before_postprocess:
                    raise RuntimeError("Postprocessing filled new slots outside the experiment policy")
                measured = evaluate_fixed(project, work_root, slots)
                write_json(run_root / "evaluation" / f"{project}.json", measured)
                record.update({k: measured[k] for k in ("total", "exact_correct", "exact_acc", "covered_slots", "coverage")})
        record.update(done=not args.dry_run, status="dry_run" if args.dry_run else "complete")
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        with (log_dir / "runner.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
    finally:
        record.update(
            elapsed_sec=round(time.perf_counter() - start, 3),
            llm_calls=runner._total_llm_calls, tokens_sent=runner._total_sent,
            tokens_received=runner._total_received, tokens_reasoning=runner._total_reasoning,
            tokens_cached=runner._total_cached,
            token_usage_complete=all(a["usage_recorded"] for a in runner._llm_attempts),
            failed_aider_attempts=sum(not a["success"] for a in runner._llm_attempts),
            shadow_static_phases=runner._ablation.shadow_passes if runner._ablation else 0,
            shadow_project_copies=runner._ablation.shadow_copies if runner._ablation else 0,
            frozen_queries=runner._ablation.frozen_queries if runner._ablation else 0,
        )
        write_json(log_dir / "llm_attempts.json", runner._llm_attempts)
        runner.close()
        progress[project] = record
        write_json(progress_file, progress)
    print(f"[{record['status']}] {variant}/run{run_id}/{project}: calls={record['llm_calls']} "
          f"tokens={record['tokens_sent'] + record['tokens_received']:,}" + (f" error={record['error']}" if "error" in record else ""))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cerebras-gpt")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--variants", nargs="+", choices=["all", *VARIANTS], default=["all"])
    parser.add_argument("--projects", nargs="+")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get("TYPYBENCH_ROOT", Path.home() / "typybenchdata")))
    parser.add_argument("--api-base", help="Override the configured model endpoint")
    parser.add_argument("--model-name", help="Override the configured provider/model identifier")
    parser.add_argument("--api-key-env", help="Read an API key from this environment variable")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "ablation_runs")
    parser.add_argument("--aider-source-root", type=Path)
    parser.add_argument("--prepare-only", action="store_true", help="Copy pristine inputs and save manifests; no analysis or model calls")
    parser.add_argument("--dry-run", action="store_true", help="Exercise candidate selection without calling the model")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    config_path = args.config or Path(__file__).parent / "configs" / f"{args.model}.json"
    config = json.loads(config_path.read_text())
    if args.api_base is not None:
        config["api_base"] = args.api_base
    if args.model_name:
        config["model"] = args.model_name
    if args.api_key_env:
        config["api_key_env"] = args.api_key_env
    args.source_root = args.source_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    projects = args.projects or config["projects"]
    variants = list(VARIANTS) if "all" in args.variants else list(dict.fromkeys(args.variants))
    aider_source = pinned_aider_source(args.aider_source_root)
    manifests = {}
    for project in projects:
        source = args.source_root / project / "repo_stripped"
        if not source.is_dir():
            parser.error(f"Pristine stripped input is missing: {source}")
        manifests[project] = {"input_sha256": source_hashes(source), "slots": fixed_slots(project, args.source_root)}
    from llm_config import resolve_llm_config

    try:
        llm_cfg = resolve_llm_config(
            config["model"],
            api_base=config["api_base"],
            api_key_env=config.get("api_key_env"),
            require_api_key=not (args.prepare_only or args.dry_run),
        )
    except RuntimeError as exc:
        parser.error(str(exc))
    rti.API_BASE = llm_cfg.api_base
    rti.API_KEY = llm_cfg.api_key
    rti.API_KEY_TARGET_ENV = llm_cfg.target_env_var
    evaluation.DATA_ROOT = args.source_root
    postprocess.DATA_ROOT = args.source_root
    # Match the backend actually used by the experiment; vendored and installed
    # forks can differ. Every condition is pinned to the same package and code.
    code_files = [PROJECT_ROOT / "run_type_inference.py", PROJECT_ROOT / "type_inference_pipeline.py",
                  PROJECT_ROOT / "usage_analysis.py", PROJECT_ROOT / "ablation_support.py",
                  Path(__file__), Path(__file__).with_name("aider_entrypoint.py"),
                  PROJECT_ROOT / "experiments" / "postprocess_type_aliases.py",
                  PROJECT_ROOT / "experiments" / "evaluate_typybench.py"]
    code_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}
    code_hashes.update({str(aider_source / "aider" / p): hashlib.sha256((aider_source / "aider" / p).read_bytes()).hexdigest()
                        for p in ("repomap.py", "type_repomap.py", "coders/base_coder.py", "coders/type_annotation_coder.py", "coders/type_annotation_prompts.py")})
    for variant in variants:
        for run_id in range(1, args.runs + 1):
            path = args.output_root / args.model / variant / f"run{run_id}" / "config.json"
            identity = {"config": {k: v for k, v in config.items() if k != "api_key"},
                        "variant": variant, "overrides": VARIANTS[variant], "run": run_id,
                        "projects": projects, "source_root": str(args.source_root),
                        "aider_source": str(aider_source), "python": sys.executable,
                        "code_sha256": code_hashes, "input_manifests": manifests}
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["identity"] != identity:
                    raise RuntimeError(f"Configuration/code/input changed; choose a new --output-root: {path}")
            else:
                write_json(path, {"created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(), "identity": identity})
    failures = 0
    for run_id in range(1, args.runs + 1):
        for project in projects:
            # Rotate condition order across repeats without introducing concurrency
            # differences on the shared model server.
            offset = (run_id - 1) % len(variants)
            for variant in variants[offset:] + variants[:offset]:
                result = run_project(args, config, variant, run_id, project, manifests[project]["slots"], aider_source)
                failures += result.get("status") == "failed"
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
