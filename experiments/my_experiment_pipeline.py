"""
Type inference pipeline (pyrefly + backward inference + aider) experiment runner
for typybenchdata.

Usage:
    python my_experiment_pipeline.py
    python my_experiment_pipeline.py --start-project capa
    python my_experiment_pipeline.py --no-backward-inference
    python my_experiment_pipeline.py --dry-run
"""

from __future__ import annotations

from argparse import Namespace
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# ================= 설정 =================
HOME        = Path.home()
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from llm_config import load_dotenv_if_present
load_dotenv_if_present(PROJECT_ROOT)
SOURCE_ROOT = Path(os.environ.get("TYPYBENCH_ROOT", HOME / "typybenchdata")).expanduser().resolve()

GLM_ANTI_REPETITION_PROMPT = """\
### Reasoning rules for GLM:
- Work step by step to infer the most accurate Python type annotations.
- Do not repeat any sentence, expression, or logical step that already appeared in your reasoning.
- If you reach the same conclusion again or become stuck, stop reasoning immediately and provide the final answer based on the work done so far.
"""

MODEL_CONFIGS = {
    "gpt": {
        "model":    "openai/openai/gpt-oss-120b",
        "api_base": os.environ.get("SALT_GPT_API_BASE") or os.environ.get("SALT_API_BASE", "http://localhost:9003/v1"),
    },
    "gemma": {
        "model":    "openai/google/gemma-4-E4B-it",
        "api_base": os.environ.get("SALT_GEMMA_API_BASE") or os.environ.get("SALT_API_BASE", "http://localhost:9000/v1"),
    },
    "qwen": {
        "model":    "openai/Qwen/Qwen3.6-27B-FP8",
        "api_base": os.environ.get("SALT_QWEN_API_BASE") or os.environ.get("SALT_API_BASE", "http://localhost:9004/v1"),
    },
    "cerebras-gpt": {
        "model":    "cerebras/gpt-oss-120b",
        "api_base": "",
    },
    "cerebras-glm47": {
        "model":    "cerebras/zai-glm-4.7",
        "api_base": "",
        "aider_map_tokens": 49152,
        "aider_max_output_tokens": 10240,
        "frequency_penalty": 0.2,
        "aider_prompt_prefix": GLM_ANTI_REPETITION_PROMPT,
    },
    "openai-gpt55": {
        "model":    "openai/gpt-5.5",
        "api_base": "",
    }
}

AIDER_MODEL = MODEL_CONFIGS["gpt"]["model"]
API_BASE    = MODEL_CONFIGS["gpt"]["api_base"]
API_KEY     = "anything"
API_KEY_ENV = None
# ========================================

EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist"}


# ──────────────────────────────────────────────
# 유틸
# ──────────────────────────────────────────────

def count_py_lines(project_path: Path) -> int:
    total = 0
    for f in project_path.rglob("*.py"):
        if any(part in f.relative_to(project_path).parts for part in EXCLUDE_DIRS):
            continue
        try:
            total += sum(1 for _ in f.open(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return total


def _ensure_stripped(repo_dir: Path, src_suffix: str) -> Path | None:
    """repo_{src_suffix}가 없으면 strip_annotations로 생성 후 경로 반환."""
    stripped = repo_dir / f"repo_{src_suffix}"
    if stripped.exists():
        return stripped
    original = repo_dir / "original_repo"
    if not original.exists():
        return None
    sys.path.insert(0, str(Path(__file__).parent))
    from strip_annotations import process_project as strip_project
    print(f"[*] Stripping {repo_dir.name} → repo_{src_suffix} ...")
    strip_project(repo_dir.name, src_suffix)
    return stripped if stripped.exists() else None


def copy_typybench(
    work_root: Path,
    src_suffix: str = "stripped",
    allowed: set[str] | None = None,
) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    for repo_dir in sorted(SOURCE_ROOT.iterdir()):
        if not repo_dir.is_dir():
            continue
        if allowed is not None and repo_dir.name not in allowed:
            continue
        src = _ensure_stripped(repo_dir, src_suffix)
        if src is None:
            print(f"[!] repo_{src_suffix} not found and could not be created: {repo_dir.name}, skipping.")
            continue
        dst = work_root / repo_dir.name
        if dst.exists():
            print(f"[~] Already exists, skipping: {dst.name}")
            continue
        print(f"[*] Copying {repo_dir.name}...")
        shutil.copytree(src, dst, ignore_dangling_symlinks=True)
        # stripped 레포는 .git이 없거나 커밋이 없는 상태 → TypeRepoMap이 파일을
        # 찾을 수 있도록 git init + git add -A로 index를 초기화한다.
        if not (dst / ".git").exists():
            subprocess.run(["git", "init"], cwd=str(dst), capture_output=True)
        subprocess.run(["git", "-C", str(dst), "add", "-A"], capture_output=True)


def _iter_project_py_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.py")
        if p.is_file() and not any(part in EXCLUDE_DIRS or part == ".git" for part in p.relative_to(root).parts)
    )


def _restore_non_sample_files(project_path: Path, src_suffix: str) -> int:
    """Restore changed .py files outside sample manifest from repo_<src_suffix>."""
    if src_suffix == "stripped":
        return 0
    project = project_path.name
    baseline_root = SOURCE_ROOT / project / f"repo_{src_suffix}"
    manifest_path = SOURCE_ROOT / project / f"repo_{src_suffix}_manifest.json"
    if not baseline_root.exists() or not manifest_path.exists():
        return 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  [sample-restore] failed to read {manifest_path}: {exc}")
        return 0
    sample_files = set(manifest.get("selected_files", []))
    rels = {
        p.relative_to(project_path).as_posix()
        for p in _iter_project_py_files(project_path)
    } | {
        p.relative_to(baseline_root).as_posix()
        for p in _iter_project_py_files(baseline_root)
    }
    restored = 0
    for rel in sorted(rels - sample_files):
        dst = project_path / rel
        src = baseline_root / rel
        if not src.exists():
            if dst.exists():
                dst.unlink()
                restored += 1
            continue
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    if restored:
        print(f"  [sample-restore] restored {restored} non-target file(s) from repo_{src_suffix}")
    return restored


def _sample_target_files(project: str, src_suffix: str) -> set[str] | None:
    if src_suffix == "stripped":
        return None
    manifest_path = SOURCE_ROOT / project / f"repo_{src_suffix}_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  [sample] failed to read {manifest_path}: {exc}")
        return None
    return set(manifest.get("selected_files", []))


# ──────────────────────────────────────────────
# 파이프라인 실행
# ──────────────────────────────────────────────

def _load_pipeline(require_api_key: bool = True):
    """Load run_type_inference and apply unified LLM endpoint/key configuration."""
    _proj_root = str(Path(__file__).parent.parent)
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)
    import run_type_inference as rti
    from llm_config import resolve_llm_config

    llm_cfg = resolve_llm_config(
        AIDER_MODEL,
        api_base=API_BASE,
        api_key_env=API_KEY_ENV,
        require_api_key=require_api_key,
    )
    rti.API_BASE = llm_cfg.api_base
    rti.API_KEY = llm_cfg.api_key
    rti.API_KEY_TARGET_ENV = llm_cfg.target_env_var
    return rti


def _write_aider_model_settings(
    log_dir: Path,
    model_name: str,
    temperature: float | None,
    max_output_tokens: int | None,
    frequency_penalty: float | None,
) -> Path | None:
    if temperature is None and max_output_tokens is None and frequency_penalty is None:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    settings_path = log_dir / "aider.model.settings.yml"
    lines = [f"- name: {model_name}"]
    if temperature is not None:
        lines.append(f"  use_temperature: {temperature:g}")
    extra_params: list[str] = []
    if max_output_tokens is not None:
        extra_params.append(f"    max_tokens: {max_output_tokens}")
    if frequency_penalty is not None:
        extra_params.append(f"    frequency_penalty: {frequency_penalty:g}")
    if extra_params:
        lines.append("  extra_params:")
        lines.extend(extra_params)
    settings_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return settings_path


def process_project(
    project_path: Path,
    log_dir: Path,
    use_backward_inference: bool,
    use_pyrefly: bool,
    dry_run: bool,
    llm_top_k: int | None,
    backward_workers: int,
    baseline_path: Path | None = None,
    verbose: bool = False,
    use_llm_hints: bool = True,
    static_only: bool = False,
    edit_format: str = "type-annotation",
    use_return_inference: bool = True,
    context_mode: str = "full",
    use_type_check_fix: bool = False,
    llm_typecheck_revert: bool = True,
    pyrefly_params_llm: bool = False,
    callee_first_llm: bool = False,
    pure_callee_first_llm: bool = False,
    direct_llm: bool = False,
    temperature: float | None = None,
    aider_max_output_tokens: int | None = None,
    aider_map_tokens: int | None = None,
    frequency_penalty: float | None = None,
    reasoning_effort: str | None = None,
    thinking_tokens: int | None = None,
    check_model_accepts_settings: bool = True,
    aider_prompt_prefix: str | None = None,
    src_suffix: str = "stripped",
) -> dict:
    """프로젝트 하나에 파이프라인 실행. 결과 dict 반환."""
    rti = _load_pipeline(require_api_key=not dry_run and not static_only)
    from usage_analysis import PythonFunction

    t0 = time.time()
    model_settings_file = _write_aider_model_settings(log_dir, AIDER_MODEL, temperature, aider_max_output_tokens, frequency_penalty)
    # In static-only ablations, keep subclass and return propagation active and
    # suppress only call-site backward parameter evidence. The ordinary no-backward flag
    # retains its existing behavior in LLM runs.
    skip_backward_params = static_only and not use_backward_inference

    runner = rti.TypeInferenceRunner(
        proj_root=project_path,
        use_backward_inference=use_backward_inference or skip_backward_params,
        skip_backward_params=skip_backward_params,
        use_pyrefly=use_pyrefly,
        model=AIDER_MODEL,
        model_settings_file=str(model_settings_file) if model_settings_file else None,
        **({"aider_map_tokens": aider_map_tokens} if aider_map_tokens is not None else {}),
        reasoning_effort=reasoning_effort,
        thinking_tokens=thinking_tokens,
        check_model_accepts_settings=check_model_accepts_settings,
        aider_prompt_prefix=aider_prompt_prefix,
        log_dir=log_dir,
        dry_run=dry_run,
        llm_top_k=llm_top_k,
        backward_workers=backward_workers,
        baseline_path=baseline_path,
        verbose=verbose,
        use_llm_hints=use_llm_hints,
        static_only=static_only,
        edit_format=edit_format,
        use_return_inference=use_return_inference,
        context_mode=context_mode,
        use_type_check_fix=use_type_check_fix,
        llm_typecheck_revert=llm_typecheck_revert,
        pyrefly_params_llm=pyrefly_params_llm,
        callee_first_llm=callee_first_llm,
        pure_callee_first_llm=pure_callee_first_llm,
        direct_llm=direct_llm,
        direct_temperature=0.0 if temperature is None else temperature,
        target_rel_files=_sample_target_files(project_path.name, src_suffix),
    )

    try:
        runner.run()
    finally:
        runner.close()
        if not dry_run:
            _restore_non_sample_files(project_path, src_suffix)

    elapsed = time.time() - t0

    # 최종 annotation 통계
    n_full = n_total = -1
    try:
        proj = rti.parse_project(project_path)
        n_full  = rti.count_fully_annotated(proj)
        n_total = sum(1 for e in proj.all_elems() if isinstance(e, PythonFunction))
    except Exception:
        pass

    return {
        "done":              not dry_run,
        "status":            "dry_run" if dry_run else "complete",
        "timestamp":         datetime.now().strftime("%Y%m%d_%H%M%S"),
        "tokens_sent":       runner._total_sent,
        "tokens_received":   runner._total_received,
        "tokens_reasoning":  runner._total_reasoning,
        "tokens_cached":     getattr(runner, "_total_cached", 0),
        "llm_calls":         runner._total_llm_calls,
        "elapsed_sec":       round(elapsed, 1),
        "n_fully_annotated": n_full,
        "n_total_functions": n_total,
    }


def process_project_pyrefly_only(
    project_path: Path,
    log_dir: Path,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict:
    """Run raw pyrefly infer only. No backward/static postprocess/LLM."""
    rti = _load_pipeline(require_api_key=False)
    from usage_analysis import PythonFunction

    t0 = time.time()

    if not dry_run:
        rti.run_pyrefly(project_path, parameter_types=True)

    elapsed = time.time() - t0

    n_full = n_total = -1
    try:
        proj = rti.parse_project(project_path)
        n_full  = rti.count_fully_annotated(proj)
        n_total = sum(1 for e in proj.all_elems() if isinstance(e, PythonFunction))
    except Exception:
        pass

    return {
        "done":              not dry_run,
        "status":            "dry_run" if dry_run else "complete",
        "timestamp":         datetime.now().strftime("%Y%m%d_%H%M%S"),
        "tokens_sent":       0,
        "tokens_received":   0,
        "tokens_reasoning":  0,
        "tokens_cached":     0,
        "llm_calls":         0,
        "elapsed_sec":       round(elapsed, 1),
        "n_fully_annotated": n_full,
        "n_total_functions": n_total,
    }


# ──────────────────────────────────────────────
# main
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline experiment runner for typybenchdata")
    parser.add_argument("--api-base", help="Override the OpenAI-compatible endpoint (including /v1)")
    parser.add_argument("--model-name", help="Override the provider-qualified model identifier")
    parser.add_argument("--api-key-env", help="Environment variable holding the API key; never pass a key on the command line")
    parser.add_argument("--output-root", type=Path, help="Root for fresh work copies and logs")
    parser.add_argument("--model", choices=list(MODEL_CONFIGS.keys()), default="gpt",
                        help="LLM model preset to use (default: gpt)")
    parser.add_argument("--run", type=int, default=1, metavar="N",
                        help="Last experiment run index to execute (default: 1)")
    parser.add_argument("--start-run", type=int, default=1, metavar="N",
                        help="First experiment run index to execute (default: 1)")
    parser.add_argument("--start-project", default=None, metavar="REPO",
                        help="Resume starting from this project (skip earlier ones)")
    parser.add_argument("--projects", nargs="+", default=None, metavar="REPO",
                        help="Project names to run (e.g., --projects flake8 flask)")
    parser.add_argument("--no-backward-inference", action="store_true",
                        help="Disable backward type inference")
    parser.add_argument("--no-pyrefly", action="store_true",
                        help="Disable Pyrefly inference")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run discovery and planning without modifying files or calling LLMs")
    parser.add_argument("--llm-top-k", type=int, default=None,
                        help="Candidate functions per LLM round (default: 5%% of project functions)")
    parser.add_argument("--backward-workers", type=int, default=8,
                        help="Parallel worker processes for backward inference (default: 8)")
    parser.add_argument("--src-suffix", default="stripped",
                        help="Input repository suffix repo_{suffix} to copy (default: stripped)")
    parser.add_argument("--reset", action="store_true",
                        help="Reset working copies and progress and restart from scratch")
    parser.add_argument("--aider-only", action="store_true",
                        help="Run Aider baseline without Pyrefly or backward inference")
    parser.add_argument("--static-only", action="store_true",
                        help="Run static analysis (Pyrefly + backward inference) only, without LLM calls")
    parser.add_argument("--pyrefly-only", dest="pyrefly_only", action="store_true",
                        help="Run raw Pyrefly infer only (no backward inference, postprocessing, or LLM)")
    parser.add_argument("--static-only-pyrefly", dest="pyrefly_only", action="store_true",
                        help="Alias for --pyrefly-only")
    parser.add_argument("--pyrefly-params-llm", action="store_true",
                        help="ForwardOnly ablation: raw Pyrefly parameter inference followed by LLM")
    parser.add_argument("--callee-first-llm", action="store_true",
                        help="Select LLM candidates by impact, breaking ties in callee-to-caller order")
    parser.add_argument("--pure-callee-first-llm", action="store_true",
                        help="CalleeFirst ablation: select LLM candidates purely in callee-to-caller order")
    parser.add_argument("--direct-llm", action="store_true",
                        help="Call the chat completion API directly without Aider")
    parser.add_argument("--no-pyrefly-validation", action="store_true",
                        help="Disable Pyrefly baseline error validation (keeps Pyrefly inference)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-stage timing logs")
    parser.add_argument("--llm-hints", dest="llm_hints", action="store_true", default=True,
                        help="Include static backward-inference hints in LLM prompts (default: enabled)")
    parser.add_argument("--no-llm-hints", dest="llm_hints", action="store_false",
                        help="Exclude static backward-inference hints from LLM prompts")
    parser.add_argument("--no-return-inference", action="store_true",
                        help="Disable static return-type inference from return statements")
    parser.add_argument("--type-check-fix", action="store_true",
                        help="Enable post-convergence LLM repair for bad-argument-type errors (default: disabled)")
    parser.add_argument("--no-llm-typecheck-revert", action="store_true",
                        help="Disable immediate Pyrefly error check/revert after LLM annotations")
    parser.add_argument("--no-lca-collapse", action="store_true",
                        help="Disable MRO-based LCA collapsing for isinstance unions (e.g., ast.Constant | ast.Delete -> ast.AST)")
    parser.add_argument("--no-strip-bad-sum", action="store_true",
                        help="Disable stripping erroneous -> int return annotations inferred by Pyrefly for sum()")
    parser.add_argument("--project-path", default=None, metavar="PATH",
                        help="Run the pipeline directly on an arbitrary project directory instead of typybenchdata")
    parser.add_argument("--context-mode", choices=["full", "filtered", "project-filtered"], default="full",
                        help="LLM context mode: full=entire file, filtered=same-file pruning, project-filtered=include cross-file snippets")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature passed to Aider model settings")
    parser.add_argument("--aider-max-output-tokens", type=int, default=None, metavar="N",
                        help="Output token cap passed via Aider extra_params.max_tokens")
    parser.add_argument("--aider-map-tokens", type=int, default=None, metavar="N",
                        help="Override Aider --map-tokens budget")
    parser.add_argument("--frequency-penalty", type=float, default=None,
                        help="Frequency penalty passed via Aider extra_params.frequency_penalty")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                        help="Reasoning effort passed to Aider for supported models")
    parser.add_argument("--thinking-tokens", type=int, default=None,
                        help="Thinking token budget passed to Aider for supported models")
    parser.add_argument("--no-check-model-accepts-settings", action="store_true",
                        help="Forward reasoning settings even if Aider metadata does not declare support")
    args = parser.parse_args()

    global AIDER_MODEL, API_BASE, API_KEY_ENV
    cfg = MODEL_CONFIGS[args.model]
    if args.aider_map_tokens is None:
        args.aider_map_tokens = cfg.get("aider_map_tokens")
    if args.aider_max_output_tokens is None:
        args.aider_max_output_tokens = cfg.get("aider_max_output_tokens")
    if args.frequency_penalty is None:
        args.frequency_penalty = cfg.get("frequency_penalty")
    args.aider_prompt_prefix = cfg.get("aider_prompt_prefix")
    AIDER_MODEL = args.model_name or cfg["model"]
    API_BASE    = args.api_base if args.api_base is not None else cfg["api_base"]
    API_KEY_ENV = args.api_key_env or cfg.get("api_key_env")
    key_note = f", api_key_env: {API_KEY_ENV}" if API_KEY_ENV else ""
    print(f"[*] Using model: {AIDER_MODEL}  (api_base: {API_BASE}{key_note})")

    # feature flags
    import sys as _sys
    _proj_root = str(Path(__file__).parent.parent)
    if _proj_root not in _sys.path:
        _sys.path.insert(0, _proj_root)
    import type_inference_pipeline as _tip
    import run_type_inference as _rti
    _tip.USE_LCA_COLLAPSE = not args.no_lca_collapse
    _rti.STRIP_BAD_SUM_RETURNS = not args.no_strip_bad_sum
    if not _tip.USE_LCA_COLLAPSE:
        print("[*] LCA collapse disabled")
    if not _rti.STRIP_BAD_SUM_RETURNS:
        print("[*] strip_bad_sum_returns disabled")

    edit_format = "diff" if args.aider_only else "type-annotation"

    if args.aider_only:
        args.no_backward_inference = True
        args.no_pyrefly = True
    # Static-only runs use backward inference by default, but allow
    # --no-backward-inference to isolate its contribution with the same pipeline.
    if args.pyrefly_params_llm:
        args.no_backward_inference = True
        args.no_pyrefly = False
        args.no_return_inference = True

    if args.temperature is not None and args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if args.aider_max_output_tokens is not None and args.aider_max_output_tokens < 1:
        raise SystemExit("--aider-max-output-tokens must be >= 1")
    if args.aider_map_tokens is not None and args.aider_map_tokens < 0:
        raise SystemExit("--aider-map-tokens must be >= 0")
    if args.frequency_penalty is not None and not -2 <= args.frequency_penalty <= 2:
        raise SystemExit("--frequency-penalty must be between -2 and 2")

    if args.start_run < 1:
        raise SystemExit("--start-run must be >= 1")
    if args.start_run > args.run:
        raise SystemExit("--start-run must be <= --run")

    for run_id in range(args.start_run, args.run + 1):
        print(f"\n{'='*60}")
        print(f"[*] Run {run_id} / {args.run}")
        print(f"{'='*60}\n")
        _run_once(args, run_id, edit_format)


def _run_once(args: Namespace, run_id: int, edit_format: str = "type-annotation") -> None:
    output_root = (args.output_root.expanduser().resolve() if args.output_root else
                   PROJECT_ROOT / "cerebras" if args.model.startswith("cerebras") else PROJECT_ROOT)
    if args.pure_callee_first_llm and args.callee_first_llm:
        raise SystemExit("--pure-callee-first-llm and --callee-first-llm are mutually exclusive")
    if args.pure_callee_first_llm:
        order_suffix = "_pure_callee_first"
    elif args.callee_first_llm:
        order_suffix = "_callee_first"
    else:
        order_suffix = ""
    src_suffix_label = "" if args.src_suffix == "stripped" else f"_{args.src_suffix}"
    # --aider-only / --static-only는 별도 work/log 디렉토리를 사용해 파이프라인 결과와 분리
    if args.aider_only:
        work_root = output_root / f"processed_typybench_aider_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_aider_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
    elif args.direct_llm:
        work_root = output_root / f"processed_typybench_direct_llm_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_direct_llm_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
    elif args.static_only:
        static_suffix = "_no_backward_params" if args.no_backward_inference else ""
        work_root = output_root / f"processed_typybench_pipeline_static{static_suffix}{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_pipeline_static{static_suffix}{src_suffix_label}_run{run_id}"
    elif args.pyrefly_params_llm:
        work_root = output_root / f"processed_typybench_pyrefly_llm_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_pyrefly_llm_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
    elif args.pyrefly_only:
        work_root = output_root / f"processed_typybench_pyrefly{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_pyrefly{src_suffix_label}_run{run_id}"
    else:
        work_root = output_root / f"processed_typybench_pipeline_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"
        log_root  = output_root / "logs" / f"typybench_pipeline_{args.model}{order_suffix}{src_suffix_label}_run{run_id}"

    progress_file = log_root / "progress.json"
    progress_lock = threading.Lock()

    # 0. reset
    if args.reset:
        if not args.project_path and work_root.exists():
            print(f"[reset] 삭제: {work_root}")
            shutil.rmtree(work_root)
        if progress_file.exists():
            print(f"[reset] 삭제: {progress_file}")
            progress_file.unlink()
        print()

    log_root.mkdir(parents=True, exist_ok=True)

    # --project-path: copy 없이 지정 경로 직접 처리
    if args.project_path:
        project_path = Path(args.project_path).expanduser().resolve()
        proj_log_dir = log_root / project_path.name
        proj_log_dir.mkdir(parents=True, exist_ok=True)
        use_pyrefly = not args.no_pyrefly
        baseline = (
            proj_log_dir / "pyrefly_baseline.json"
            if use_pyrefly and not args.no_pyrefly_validation
            else None
        )
        pending = [(
            project_path, proj_log_dir,
            not args.no_backward_inference,
            use_pyrefly,
            args.dry_run,
            args.llm_top_k,
            args.backward_workers,
            baseline,
            args.verbose,
            args.llm_hints,
            args.static_only,
            edit_format,
            not args.no_return_inference,
            args.context_mode,
            args.type_check_fix,
            not args.no_llm_typecheck_revert,
            args.pyrefly_params_llm,
            args.callee_first_llm,
            args.pure_callee_first_llm,
            args.direct_llm,
            args.temperature,
            args.aider_max_output_tokens,
            args.aider_map_tokens,
            args.frequency_penalty,
            args.reasoning_effort,
            args.thinking_tokens,
            not args.no_check_model_accepts_settings,
            args.aider_prompt_prefix,
        )]
        progress: dict = {}
        total_sent = total_received = total_reasoning = total_cached = 0
    else:
        allowed_projects = [
            "pre-commit-hooks", "flake8", "typer", "flask", "pre-commit",
            "fastapi", "click", "urllib3", "black", "jinja2", "werkzeug",
            "rich", "private-gpt", "vnpy", "poetry",
        ]
        allowed_set = set(args.projects) if args.projects else set(allowed_projects)

        # 1. repo_{src_suffix} 복사 — allowed 프로젝트만 strip/copy
        print(f"[*] Copying repo_{args.src_suffix} from {SOURCE_ROOT} ({len(allowed_set)} projects)...")
        copy_typybench(work_root, src_suffix=args.src_suffix, allowed=allowed_set)
        print("[*] Copy complete.\n")

        # 2. progress 로드
        progress: dict = {}
        if progress_file.exists():
            try:
                progress = json.loads(progress_file.read_text())
                print(f"[*] Resuming from progress: {progress_file}")
            except Exception:
                pass

        # 3. 코드량 적은 순 정렬
        projects = sorted(
            [d for d in work_root.iterdir() if d.is_dir()],
            key=count_py_lines,
        )

        skip = args.start_project is not None
        total_sent = total_received = total_reasoning = total_cached = 0
        pending: list[tuple] = []

        for project_path in projects:
            if project_path.name not in allowed_set:
                continue

            if args.start_project and project_path.name == args.start_project:
                skip = False
            if skip:
                continue

            proj_status = progress.get(project_path.name, {})
            if proj_status.get("done"):
                total_sent      += proj_status.get("tokens_sent", 0)
                total_received  += proj_status.get("tokens_received", 0)
                total_reasoning += proj_status.get("tokens_reasoning", 0)
                total_cached    += proj_status.get("tokens_cached", 0)
                print(f"[~] Already done, skipping: {project_path.name}")
                continue

            proj_log_dir = log_root / project_path.name
            proj_log_dir.mkdir(parents=True, exist_ok=True)
            use_pyrefly = not args.no_pyrefly
            baseline = (
                proj_log_dir / "pyrefly_baseline.json"
                if use_pyrefly and not args.no_pyrefly_validation
                else None
            )
            pending.append((
                project_path, proj_log_dir,
                not args.no_backward_inference,
                use_pyrefly,
                args.dry_run,
                args.llm_top_k,
                args.backward_workers,
                baseline,
                args.verbose,
                args.llm_hints,
                args.static_only,
                edit_format,
                not args.no_return_inference,
                args.context_mode,
                args.type_check_fix,
                not args.no_llm_typecheck_revert,
                args.pyrefly_params_llm,
                args.callee_first_llm,
                args.pure_callee_first_llm,
                args.direct_llm,
                args.temperature,
                args.aider_max_output_tokens,
                args.aider_map_tokens,
                args.frequency_penalty,
                args.reasoning_effort,
                args.thinking_tokens,
                not args.no_check_model_accepts_settings,
                args.aider_prompt_prefix,
            ))

    print(f"\n[*] {len(pending)} projects to process\n")

    def save_result(name: str, result: dict) -> None:
        with progress_lock:
            progress[name] = result
            progress_file.write_text(json.dumps(progress, indent=2))

    failures = 0
    for project_path, proj_log_dir, use_bi, use_pyrefly, dry_run, llm_top_k, backward_workers, baseline, verbose, llm_hints, static_only, edit_fmt, use_ret_inf, ctx_mode, type_check_fix, llm_typecheck_revert, pyrefly_params_llm, callee_first_llm, pure_callee_first_llm, direct_llm, temperature, aider_max_output_tokens, aider_map_tokens, frequency_penalty, reasoning_effort, thinking_tokens, check_model_accepts_settings, aider_prompt_prefix in pending:
        proj_name = project_path.name
        try:
            if args.pyrefly_only:
                result = process_project_pyrefly_only(
                    project_path,
                    proj_log_dir,
                    dry_run=dry_run,
                    verbose=verbose,
                )
            else:
                result = process_project(
                    project_path,
                    proj_log_dir,
                    use_bi,
                    use_pyrefly,
                    dry_run,
                    llm_top_k,
                    backward_workers,
                    baseline_path=baseline,
                    verbose=verbose,
                    use_llm_hints=llm_hints,
                    static_only=static_only,
                    edit_format=edit_fmt,
                    use_return_inference=use_ret_inf,
                    context_mode=ctx_mode,
                    use_type_check_fix=type_check_fix,
                    llm_typecheck_revert=llm_typecheck_revert,
                    pyrefly_params_llm=pyrefly_params_llm,
                    callee_first_llm=callee_first_llm,
                    pure_callee_first_llm=pure_callee_first_llm,
                    direct_llm=direct_llm,
                    temperature=temperature,
                    aider_max_output_tokens=aider_max_output_tokens,
                    aider_map_tokens=aider_map_tokens,
                    frequency_penalty=frequency_penalty,
                    reasoning_effort=reasoning_effort,
                    thinking_tokens=thinking_tokens,
                    check_model_accepts_settings=check_model_accepts_settings,
                    aider_prompt_prefix=aider_prompt_prefix,
                    src_suffix=args.src_suffix,
                )
            total_sent      += result["tokens_sent"]
            total_received  += result["tokens_received"]
            total_reasoning += result["tokens_reasoning"]
            total_cached    += result.get("tokens_cached", 0)
            reasoning_part = f", {result['tokens_reasoning']:,} reasoning" if result["tokens_reasoning"] else ""
            cached_part = f", {result.get('tokens_cached', 0):,} cached" if result.get("tokens_cached", 0) else ""
            print(
                f"[✓] {proj_name}  "
                f"{result['n_fully_annotated']}/{result['n_total_functions']} annotated  "
                f"| {result['elapsed_sec']}s  "
                f"| tokens=({result['tokens_sent']:,} sent, {result['tokens_received']:,} recv{reasoning_part}{cached_part})"
                f"  llm_calls={result['llm_calls']}"
            )

            # pipeline 모드일 때 후처리 (alias 교체 + union 단순화)
            if not args.aider_only and not args.pyrefly_only and not dry_run:
                from postprocess_type_aliases import postprocess_project as _postprocess
                pp = _postprocess(proj_name, work_root, dry_run=False, verbose=verbose)
                if not pp.get("skipped") and pp.get("replacements"):
                    print(f"  [postprocess] {proj_name}: {pp['replacements']} replacement(s)"
                          f"  (alias×{pp['alias_replacements']}, union×{pp['union_replacements']})")

            save_result(proj_name, result)
        except Exception as e:
            failures += 1
            print(f"[!] {proj_name} failed: {e}")
            save_result(proj_name, {"done": False, "error": str(e)})

    print(f"\n[✓] Run {run_id} done.")
    reasoning_summary = f"  reasoning={total_reasoning:,}" if total_reasoning else ""
    cached_summary = f"  cached={total_cached:,}" if total_cached else ""
    print(f"[tokens] total sent={total_sent:,}  received={total_received:,}{reasoning_summary}{cached_summary}")
    if failures:
        raise SystemExit(f"{failures} project(s) failed; see {progress_file}")


if __name__ == "__main__":
    main()
