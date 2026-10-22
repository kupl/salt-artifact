#!/usr/bin/env python3
"""Run TypeT5 on TypyBench projects.

This wrapper adapts TypyBench's repo_stripped projects to the upstream TypeT5
project-level inference API, applies predicted function annotations back to the
copied repositories, and writes progress under StaticTyper/logs.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import asyncio
import json
import os
import shutil
import sys
import time
import tokenize
import io
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

HOME = Path.home()


def _find_static_typer_root() -> Path:
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        if (parent / "experiments" / "my_experiment_pipeline.py").exists():
            return parent
    raise RuntimeError("Could not locate the StaticTyper repository root")


PROJECT_ROOT = _find_static_typer_root()
SOURCE_ROOT = Path(os.environ.get("TYPYBENCH_ROOT", os.environ.get("TYPYBENCHDATA_ROOT", str(HOME / "typybenchdata")))).expanduser()
DEFAULT_TYPET5_ROOT = Path(os.environ.get("TYPET5_ROOT", str(HOME / "TypeT5"))).expanduser()
DEFAULT_PROJECTS = [
    "black",
    "fastapi",
    "flake8",
    "flask",
    "poetry",
    "pre-commit",
    "pre-commit-hooks",
    "private-gpt",
    "rich",
    "typer",
    "urllib3",
    "vnpy",
]
EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git"}

sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from my_experiment_pipeline import copy_typybench  # noqa: E402


class _FunctionCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self._scope: list[str] = []
        self._in_func = 0

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._in_func > 0:
            return
        self._scope.append(node.name)
        self.functions[".".join(self._scope)] = node
        self._in_func += 1
        self.generic_visit(node)
        self._in_func -= 1
        self._scope.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func


def _line_offsets(src: str) -> list[int]:
    offsets = [0]
    total = 0
    for line in src.splitlines(keepends=True):
        total += len(line)
        offsets.append(total)
    return offsets


def _offset(offsets: list[int], lineno: int, col: int) -> int:
    return offsets[lineno - 1] + col


def _find_signature_colon(src: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> int | None:
    lines = src.splitlines(keepends=True)
    snippet = "".join(lines[node.lineno - 1 : node.body[0].lineno])
    base = sum(len(line) for line in lines[: node.lineno - 1])
    depth = 0
    try:
        tokens = tokenize.generate_tokens(io.StringIO(snippet).readline)
        for tok in tokens:
            if tok.type == tokenize.OP:
                if tok.string in "([{" :
                    depth += 1
                elif tok.string in ")]}" :
                    depth -= 1
                elif tok.string == ":" and depth == 0:
                    rel = sum(len(line) for line in snippet.splitlines(keepends=True)[: tok.start[0] - 1])
                    return base + rel + tok.start[1]
    except tokenize.TokenError:
        return None
    return None


def _validate_type_expr(type_name: str) -> bool:
    try:
        ast.parse(type_name, mode="eval")
        return True
    except SyntaxError:
        return False


def _find_arg_node(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> ast.arg | None:
    args = node.args
    for arg in args.posonlyargs + args.args + args.kwonlyargs:
        if arg.arg == name:
            return arg
    for arg in (args.vararg, args.kwarg):
        if arg and arg.arg == name:
            return arg
    return None


def _apply_one(src: str, qname: str, scope: str, name: str, pred: str) -> tuple[str, bool, str | None]:
    if not pred or not _validate_type_expr(pred):
        return src, False, "invalid"
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, False, "parse"
    collector = _FunctionCollector()
    collector.visit(tree)
    target = collector.functions.get(qname)
    if target is None:
        return src, False, "missing-func"
    offsets = _line_offsets(src)
    if scope == "return":
        if target.returns is not None:
            return src, False, "already-annotated"
        pos = _find_signature_colon(src, target)
        if pos is None:
            return src, False, "no-colon"
        return src[:pos] + f" -> {pred}" + src[pos:], True, None
    arg = _find_arg_node(target, name)
    if arg is None:
        return src, False, "missing-arg"
    if arg.annotation is not None:
        return src, False, "already-annotated"
    pos = _offset(offsets, arg.lineno, arg.end_col_offset)
    return src[:pos] + f": {pred}" + src[pos:], True, None


def _py_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.py")
        if not any(part in EXCLUDE_DIRS for part in p.relative_to(root).parts)
    )


def _prepare_codet5_tokenizer_path() -> None:
    if os.environ.get("CODET5_BASE_PATH"):
        return
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            "Salesforce/codet5-base",
            allow_patterns=[
                "added_tokens.json",
                "config.json",
                "merges.txt",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.json",
            ],
        )
        os.environ["CODET5_BASE_PATH"] = path
    except Exception:
        # Let TypeT5/Transformers produce the final actionable error.
        pass


def _patch_codet5_tokenizer_loader() -> None:
    codet5_path = os.environ.get("CODET5_BASE_PATH")
    if not codet5_path:
        return
    from transformers.models.roberta.tokenization_roberta import RobertaTokenizer

    original = RobertaTokenizer.from_pretrained

    def redirected(pretrained_model_name_or_path, *args, **kwargs):
        if pretrained_model_name_or_path == "Salesforce/codet5-base":
            pretrained_model_name_or_path = codet5_path
        return original(pretrained_model_name_or_path, *args, **kwargs)

    RobertaTokenizer.from_pretrained = redirected


def _import_typet5(typet5_root: Path):
    src = typet5_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    if str(typet5_root) not in sys.path:
        sys.path.insert(0, str(typet5_root))
    os.environ.setdefault("LIBCST_PARSER_TYPE", "native")
    _prepare_codet5_tokenizer_path()
    _patch_codet5_tokenizer_loader()
    from typet5.function_decoding import DecodingOrders, PreprocessArgs, RolloutCtx
    from typet5.model import ModelWrapper
    from typet5.static_analysis import FunctionSignature, PythonProject, ProjectPath
    import libcst as cst
    return DecodingOrders, PreprocessArgs, RolloutCtx, ModelWrapper, FunctionSignature, PythonProject, ProjectPath, cst


def _annotation_to_str(cst_module: Any, annotation: Any) -> str:
    return cst_module([]).code_for_node(annotation.annotation)


def _prediction_payload(rollout: Any, FunctionSignature: Any, cst: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for path, sig in rollout.predicted_sigmap.items():
        if not isinstance(sig, FunctionSignature):
            continue
        params = {
            name: (_annotation_to_str(cst.Module, annot) if annot is not None else None)
            for name, annot in sig.params.items()
        }
        payload[str(path)] = {
            "params": params,
            "return": _annotation_to_str(cst.Module, sig.returns) if sig.returns is not None else None,
            "signature": str(sig),
        }
    return payload


def _save_input_texts(rollout: Any, project_log: Path) -> int:
    from typet5.utils import decode_tokens

    out = project_log / "typet5_input_texts.jsonl"
    n_written = 0
    with out.open("w", encoding="utf-8") as f:
        for path, stored_inputs in sorted(rollout.elem2inputs.items(), key=lambda item: str(item[0])):
            chunks = stored_inputs if isinstance(stored_inputs, list) else [stored_inputs]
            label_offset = 0
            for chunk_index, model_input in enumerate(chunks):
                input_ids = model_input["input_ids"]
                labels = model_input.get("labels", [])
                n_labels = int(model_input.get("n_labels") or 0)
                payload = {
                    "path": str(path),
                    "chunk_index": chunk_index,
                    "num_chunks": len(chunks),
                    "label_offset": label_offset,
                    "n_labels": n_labels,
                    "input_token_count": len(input_ids),
                    "input_text": decode_tokens(input_ids, skip_special_tokens=False),
                    "label_text": decode_tokens(labels, skip_special_tokens=False) if labels else "",
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                n_written += 1
                label_offset += n_labels
    return n_written


def _apply_predictions(project_root: Path, project: Any, predictions: dict[str, Any], ProjectPath: Any) -> dict[str, int]:
    stats = {"applied": 0, "invalid": 0, "unchanged": 0, "missing_file": 0}
    for path_str, sig in predictions.items():
        try:
            path = ProjectPath.from_str(path_str)
            rel = project.module2src_file[path.module]
        except Exception:
            stats["invalid"] += 1
            continue
        file_path = project_root / rel
        if not file_path.exists():
            stats["missing_file"] += 1
            continue
        qname = path.path
        for name, pred in sig.get("params", {}).items():
            if pred is None:
                continue
            src = file_path.read_text(encoding="utf-8")
            updated, changed, reason = _apply_one(src, qname, "arg", name, pred)
            if changed:
                file_path.write_text(updated, encoding="utf-8")
                stats["applied"] += 1
            elif reason == "invalid":
                stats["invalid"] += 1
            else:
                stats["unchanged"] += 1
        pred_ret = sig.get("return")
        if pred_ret is not None:
            src = file_path.read_text(encoding="utf-8")
            updated, changed, reason = _apply_one(src, qname, "return", "return", pred_ret)
            if changed:
                file_path.write_text(updated, encoding="utf-8")
                stats["applied"] += 1
            elif reason == "invalid":
                stats["invalid"] += 1
            else:
                stats["unchanged"] += 1
    return stats


async def _run_typet5_project(project_root: Path, project_log: Path, args: argparse.Namespace) -> dict[str, int]:
    typet5_root = Path(args.typet5_root).expanduser().resolve()
    DecodingOrders, PreprocessArgs, RolloutCtx, ModelWrapper, FunctionSignature, PythonProject, ProjectPath, cst = _import_typet5(typet5_root)
    import torch

    selected_files: set[Path] | None = None
    if args.limit_files is not None:
        selected_files = set(_py_files(project_root)[: args.limit_files])

    def file_filter(path: Path) -> bool:
        return selected_files is None or path in selected_files

    project = PythonProject.parse_from_root(
        project_root,
        discard_bad_files=True,
        file_filter=file_filter,
        ignore_dirs=EXCLUDE_DIRS | {".mypy_cache"},
    )
    functions = list(project.all_funcs())
    missing_slots = 0
    for func in functions:
        sig = func.get_signature()
        missing_slots += sum(a is None for a in sig.params.values()) + int(sig.returns is None)

    project_log.mkdir(parents=True, exist_ok=True)
    (project_log / "typet5_instances.json").write_text(
        json.dumps({
            "modules": len(project.modules),
            "functions": len(functions),
            "missing_function_slots": missing_slots,
            "limit_files": args.limit_files,
        }, indent=2),
        encoding="utf-8",
    )
    if args.dry_run:
        return {"functions": len(functions), "missing_slots": missing_slots, "applied": 0, "invalid": 0, "unchanged": 0, "missing_file": 0}

    if args.model_path:
        wrapper = ModelWrapper.load(Path(args.model_path).expanduser())
    else:
        wrapper = ModelWrapper.load_from_hub(args.model_hub)
    wrapper.to(torch.device(args.device))

    rctx = RolloutCtx(model=wrapper)
    pre_args = PreprocessArgs()
    if args.decode_order == "independent":
        decode_order = DecodingOrders.IndependentOrder()
    elif args.decode_order == "callee2caller":
        decode_order = DecodingOrders.Callee2Caller()
    else:
        decode_order = DecodingOrders.DoubleTraversal()

    if args.show_predictions:
        rollout = await rctx.run_on_project(project, pre_args, decode_order, concurrency=args.workers)
    else:
        from tqdm import tqdm

        rollout_log = project_log / "typet5_rollout.log"
        def has_missing_signature(elem) -> bool:
            sig = elem.get_signature()
            params = getattr(sig, "params", None)
            if params is not None:
                return any(a is None for a in params.values()) or getattr(sig, "returns", None) is None
            return getattr(sig, "annot", None) is None

        # TypeT5 only calls progress_cbk for elements that produce model inputs.
        # Elements whose signatures are already complete are traversed internally but
        # never invoke the model, so they should not be in the visible progress total.
        missing_elems = sum(1 for elem in project.all_elems() if has_missing_signature(elem))
        progress_total = decode_order.traverse_length(missing_elems) if missing_elems else 0
        with (
            rollout_log.open("w", encoding="utf-8") as f,
            tqdm(total=progress_total, desc=project_root.name, unit="elem", smoothing=0.01) as pbar,
            ThreadPoolExecutor(1) as model_executor,
            ProcessPoolExecutor(args.workers) as cpu_executor,
        ):
            def progress_cbk(elem, pred_types, sig):
                pbar.update(1)
                print(f"{elem.path}: {str(sig)}", file=f)

            rollout = await rctx.project_rollout(
                project,
                pre_args,
                decode_order,
                cpu_executor=cpu_executor,
                model_executor=model_executor,
                oracle=None,
                progress_cbk=progress_cbk,
            )
    predictions = _prediction_payload(rollout, FunctionSignature, cst)
    (project_log / "typet5_predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    input_texts = _save_input_texts(rollout, project_log) if args.save_input_texts else 0
    stats = _apply_predictions(project_root, project, predictions, ProjectPath)
    return {"functions": len(functions), "missing_slots": missing_slots, "input_texts": input_texts, **stats}


def _run_once(args: argparse.Namespace, run_id: int) -> None:
    order_suffix = "" if args.decode_order == "double" else f"_{args.decode_order}"
    mode = f"typet5{order_suffix}_run{run_id}"
    work_root = PROJECT_ROOT / f"processed_typybench_{mode}"
    log_root = PROJECT_ROOT / "logs" / f"typybench_{mode}"
    progress_file = log_root / "progress.json"

    if args.reset:
        if work_root.exists():
            print(f"[reset] delete: {work_root}")
            shutil.rmtree(work_root)
        if progress_file.exists():
            print(f"[reset] delete: {progress_file}")
            progress_file.unlink()

    allowed = set(args.projects) if args.projects else set(DEFAULT_PROJECTS)
    print(f"[*] Preparing TypeT5 baseline from {Path(args.typet5_root).expanduser().resolve()}")
    copy_typybench(work_root, src_suffix=args.src_suffix, allowed=allowed)

    progress = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.exists() else {}
    projects = sorted([p for p in work_root.iterdir() if p.is_dir() and p.name in allowed])
    skip = args.start_project is not None

    for project_root in projects:
        project = project_root.name
        if args.start_project and project == args.start_project:
            skip = False
        if skip:
            continue
        if progress.get(project, {}).get("done") and not args.force:
            print(f"[~] Already done, skipping: {project}")
            continue
        t0 = time.time()
        project_log = log_root / project
        print(f"[*] {project}: running TypeT5")
        try:
            stats = asyncio.run(_run_typet5_project(project_root, project_log, args))
            progress[project] = {"done": True, "elapsed_sec": round(time.time() - t0, 1), **stats}
        except Exception as exc:
            progress[project] = {"done": False, "elapsed_sec": round(time.time() - t0, 1), "error": str(exc)}
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[✓] {project}: {progress[project]}")

    print(f"\n[✓] Run {run_id} done.")
    print(f"[*] Evaluate with: python experiments/evaluate_typybench.py --mode {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TypeT5 on TypyBench")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--projects", nargs="+", default=None)
    parser.add_argument("--start-project", default=None)
    parser.add_argument("--src-suffix", default="stripped")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--typet5-root", default=str(DEFAULT_TYPET5_ROOT), help="Path to the TypeT5 checkout")
    parser.add_argument("--model-hub", default="MrVPlusOne/TypeT5-v7")
    parser.add_argument("--model-path", default=None, help="Local ModelWrapper directory; skips HuggingFace hub download")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decode-order", choices=["double", "independent", "callee2caller"], default="double")
    parser.add_argument("--limit-files", type=int, default=None, help="Parse only the first N Python files in each project; for smoke tests")
    parser.add_argument("--show-predictions", action="store_true",
                        help="Print each TypeT5 rollout prediction to stdout instead of saving it to typet5_rollout.log")
    parser.add_argument("--save-input-texts", action="store_true",
                        help="Save the decoded TypeT5 model inputs to typet5_input_texts.jsonl for LLM baselines")
    args = parser.parse_args()

    for run_id in range(1, args.run + 1):
        _run_once(args, run_id)


if __name__ == "__main__":
    main()
