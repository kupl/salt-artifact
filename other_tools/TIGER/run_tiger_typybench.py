#!/usr/bin/env python3
"""Run TIGER on TypyBench projects.

This wrapper adapts TypyBench projects to the input shape expected by the
TIGER replication package in ~/TypeInfer-Replication.  It discovers missing
argument/return annotations from TypyBench ground truth, creates TIGER masked
code instances, runs the TIGER inference model, and applies the top-ranked
prediction back to copied repo_stripped projects.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import shutil
import sys
import time
import tokenize
from dataclasses import dataclass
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
DEFAULT_TIGER_ROOT = Path(os.environ.get("TIGER_ROOT", str(HOME / "TypeInfer-Replication"))).expanduser()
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
SELF_NAMES = {"self", "cls"}

sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from my_experiment_pipeline import copy_typybench  # noqa: E402


@dataclass(frozen=True)
class Slot:
    file: str
    loc: int
    qname: str
    name: str
    scope: str
    gt_type: str

    @property
    def key(self) -> str:
        return f"{self.file}--{self.qname.replace('.', '@')}--{self.name}--{self.scope}"


class FunctionInfo:
    def __init__(self, node: ast.FunctionDef | ast.AsyncFunctionDef, src: str) -> None:
        self.node = node
        self.loc = node.lineno
        self.code = ast.get_source_segment(src, node) or ""
        self.args = {
            arg.arg: ast.unparse(arg.annotation) if arg.annotation else None
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        }
        if node.args.vararg:
            self.args[node.args.vararg.arg] = ast.unparse(node.args.vararg.annotation) if node.args.vararg.annotation else None
        if node.args.kwarg:
            self.args[node.args.kwarg.arg] = ast.unparse(node.args.kwarg.annotation) if node.args.kwarg.annotation else None
        self.returns = ast.unparse(node.returns) if node.returns else None


def _has_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


class _FunctionCollector(ast.NodeVisitor):
    def __init__(self, src: str) -> None:
        self.src = src
        self.functions: dict[str, FunctionInfo] = {}
        self._scope: list[str] = []
        self._in_func = 0

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._in_func > 0 or _has_overload(node):
            return
        self._scope.append(node.name)
        qname = ".".join(self._scope)
        self.functions[qname] = FunctionInfo(node, self.src)
        self._in_func += 1
        self.generic_visit(node)
        self._in_func -= 1
        self._scope.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func


def _collect_functions(path: Path) -> dict[str, FunctionInfo]:
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src, filename=str(path))
    except Exception:
        return {}
    collector = _FunctionCollector(src)
    collector.visit(tree)
    return collector.functions


def _py_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.py") if not any(part in p.parts for part in EXCLUDE_DIRS)]


def _collect_user_types(root: Path) -> list[str]:
    names: set[str] = set()
    for py_file in _py_files(root):
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"), filename=str(py_file))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    names.add(alias.asname or alias.name.split(".")[0])
    return sorted(names)


def _masked_code(slot: Slot, func_code: str) -> str:
    if slot.scope == "return":
        head, sep, rest = func_code.partition(":")
        if sep and "\n" not in head:
            return f"{head} -> <extra_id_0>:{rest}"
    indent = " " * 4
    return f"{func_code.rstrip()}\n{indent}{slot.name}: <extra_id_0>"


def _discover_slots(project: str, pred_root: Path, scope: str, limit: int | None) -> tuple[list[Slot], dict[str, str], dict[str, list[Any]]]:
    gt_root = SOURCE_ROOT / project / "original_repo"
    slots: list[Slot] = []
    masked_by_key: dict[str, str] = {}
    user_types = _collect_user_types(gt_root)
    usertypes_by_key: dict[str, list[Any]] = {}
    for gt_file in _py_files(gt_root):
        rel = gt_file.relative_to(gt_root)
        pred_file = pred_root / rel
        if not pred_file.exists():
            continue
        gt_funcs = _collect_functions(gt_file)
        pred_funcs = _collect_functions(pred_file)
        for qname, gt_info in gt_funcs.items():
            pred_info = pred_funcs.get(qname)
            if pred_info is None:
                continue
            if scope in {"all", "arg"}:
                for name, gt_type in gt_info.args.items():
                    if name in SELF_NAMES or not gt_type or pred_info.args.get(name):
                        continue
                    slot = Slot(str(rel), gt_info.loc, qname, name, "arg", gt_type)
                    slots.append(slot)
                    masked_by_key[slot.key] = _masked_code(slot, pred_info.code)
                    usertypes_by_key[slot.key] = [[], user_types]
                    if limit is not None and len(slots) >= limit:
                        return slots, masked_by_key, usertypes_by_key
            if scope in {"all", "return"} and gt_info.returns and not pred_info.returns:
                slot = Slot(str(rel), gt_info.loc, qname, "return", "return", gt_info.returns)
                slots.append(slot)
                masked_by_key[slot.key] = _masked_code(slot, pred_info.code)
                usertypes_by_key[slot.key] = [[], user_types]
                if limit is not None and len(slots) >= limit:
                    return slots, masked_by_key, usertypes_by_key
    return slots, masked_by_key, usertypes_by_key


def _write_tiger_data(data_dir: Path, slots: list[Slot], masked_by_key: dict[str, str], usertypes_by_key: dict[str, list[Any]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    transformed = {
        slot.key: [slot.name, slot.gt_type, "typybench"]
        for slot in slots
    }
    sampled = {key: transformed[key] for key in transformed}
    files = {
        "testset_masked_source_codet5_truncated.json": masked_by_key,
        "testset_masked_source_codet5.json": masked_by_key,
        "testset_usertypes.json": usertypes_by_key,
        "testset_transformed.json": transformed,
        "testset_randomsampled_transformed.json": sampled,
    }
    for name, payload in files.items():
        (data_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
                if tok.string in "([{":
                    depth += 1
                elif tok.string in ")]}":
                    depth -= 1
                elif tok.string == ":" and depth == 0:
                    return base + sum(len(line) for line in snippet.splitlines(keepends=True)[: tok.start[0] - 1]) + tok.start[1]
    except tokenize.TokenError:
        return None
    return None


def _validate_type_expr(type_name: str) -> bool:
    try:
        ast.parse(type_name, mode="eval")
        return True
    except SyntaxError:
        return False


def _top_prediction(record: dict[str, Any]) -> str | None:
    ranking = record.get("ranking") or []
    for item in ranking:
        if isinstance(item, list) and item and isinstance(item[0], str) and _validate_type_expr(item[0]):
            return item[0]
    return None


def _find_arg_node(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> ast.arg | None:
    args = node.args
    for arg in args.posonlyargs + args.args + args.kwonlyargs:
        if arg.arg == name:
            return arg
    for arg in (args.vararg, args.kwarg):
        if arg and arg.arg == name:
            return arg
    return None


def _apply_one(src: str, slot: Slot, pred: str) -> tuple[str, bool]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, False
    offsets = _line_offsets(src)
    funcs = _FunctionCollector(src)
    funcs.visit(tree)
    info = funcs.functions.get(slot.qname)
    if info is None:
        return src, False
    target = info.node
    if slot.scope == "return":
        if target.returns is not None:
            return src, False
        pos = _find_signature_colon(src, target)
        if pos is None:
            return src, False
        return src[:pos] + f" -> {pred}" + src[pos:], True
    arg = _find_arg_node(target, slot.name)
    if arg is None or arg.annotation is not None:
        return src, False
    pos = _offset(offsets, arg.lineno, arg.end_col_offset)
    return src[:pos] + f": {pred}" + src[pos:], True


def _apply_predictions(project_root: Path, slots: list[Slot], predictions_file: Path) -> dict[str, int]:
    raw = json.loads(predictions_file.read_text(encoding="utf-8")) if predictions_file.exists() else {}
    stats = {"applied": 0, "empty": 0, "invalid": 0, "unchanged": 0}
    by_key = {slot.key: slot for slot in slots}
    for key, record in raw.items():
        slot = by_key.get(key)
        if slot is None:
            continue
        pred = _top_prediction(record)
        if not pred:
            stats["empty"] += 1
            continue
        file_path = project_root / slot.file
        try:
            src = file_path.read_text(encoding="utf-8")
            updated, changed = _apply_one(src, slot, pred)
        except Exception:
            stats["invalid"] += 1
            continue
        if changed:
            file_path.write_text(updated, encoding="utf-8")
            stats["applied"] += 1
        else:
            stats["unchanged"] += 1
    return stats


def _resolve_tiger_path(tiger_root: Path, path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else tiger_root / candidate


def _run_tiger(data_dir: Path, predictions_file: Path, args: argparse.Namespace) -> None:
    tiger_root = Path(args.tiger_root).expanduser().resolve()
    gen_ckpt = _resolve_tiger_path(tiger_root, args.generation_ckpt)
    sim_ckpt = _resolve_tiger_path(tiger_root, args.similarity_ckpt)
    missing = [p for p in (gen_ckpt, sim_ckpt) if not p.exists()]
    if missing:
        joined = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "TIGER checkpoint(s) are missing. Download models.zip from the TIGER release "
            f"and extract it under {tiger_root}.\nMissing:\n  - {joined}"
        )

    if str(tiger_root) not in sys.path:
        sys.path.insert(0, str(tiger_root))
    from typeinfer.model import GenerationModel, InferenceModel, SimilarityModel

    masked_codes_dict = json.loads((data_dir / "testset_masked_source_codet5_truncated.json").read_text(encoding="utf-8"))
    user_types_dict = json.loads((data_dir / "testset_usertypes.json").read_text(encoding="utf-8"))
    pairs = sorted(masked_codes_dict.items(), key=lambda item: len(item[1]), reverse=True)
    if not pairs:
        predictions_file.write_text("{}", encoding="utf-8")
        return

    ids, masked_codes = zip(*pairs)
    user_types_list = [user_types_dict[id][1] for id in ids]
    infer_model = InferenceModel(
        GenerationModel("Salesforce/codet5-base", str(gen_ckpt), device=args.device),
        SimilarityModel("Salesforce/codet5-base", str(sim_ckpt), embedding_mode="avg", device=args.device),
    )
    generating_list, ranking_list, cands_list, likelihoods_list, similarities_list = infer_model.infer(
        masked_codes,
        user_types_list,
        alpha=args.alpha,
        gen_k=args.gen_k,
        gen_max_len=args.gen_max_len,
        gen_batch_size=args.gen_batch_size,
        rank_batch_size=args.rank_batch_size,
    )
    predictions = {
        id: {
            "generating": gens,
            "ranking": ranks,
            "candidates": cands,
            "likelihoods": likes,
            "similarities": sims,
        }
        for id, gens, ranks, cands, likes, sims in zip(ids, generating_list, ranking_list, cands_list, likelihoods_list, similarities_list)
    }
    predictions_file.parent.mkdir(parents=True, exist_ok=True)
    predictions_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_once(args: argparse.Namespace, run_id: int) -> None:
    mode = f"tiger_run{run_id}"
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
    print(f"[*] Preparing TIGER baseline from {Path(args.tiger_root).expanduser().resolve()}")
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
        data_dir = project_log / "tiger_data"
        predictions_file = project_log / "tiger_predictions.json"
        slots, masked_by_key, usertypes_by_key = _discover_slots(project, project_root, args.scope, args.limit)
        _write_tiger_data(data_dir, slots, masked_by_key, usertypes_by_key)
        print(f"[*] {project}: {len(slots)} TIGER instances")

        try:
            if not args.dry_run and slots:
                _run_tiger(data_dir, predictions_file, args)
                stats = _apply_predictions(project_root, slots, predictions_file)
            else:
                stats = {"applied": 0, "empty": 0, "invalid": 0, "unchanged": 0}
            progress[project] = {
                "done": True,
                "elapsed_sec": round(time.time() - t0, 1),
                "instances": len(slots),
                **stats,
            }
        except Exception as exc:
            progress[project] = {
                "done": False,
                "elapsed_sec": round(time.time() - t0, 1),
                "instances": len(slots),
                "error": str(exc),
            }
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[✓] {project}: {progress[project]}")

    print(f"\n[✓] Run {run_id} done.")
    print(f"[*] Evaluate with: python evaluate_typybench.py --mode {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TIGER on TypyBench")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--projects", nargs="+", default=None)
    parser.add_argument("--start-project", default=None)
    parser.add_argument("--src-suffix", default="stripped")
    parser.add_argument("--scope", choices=["all", "arg", "return"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiger-root", default=str(DEFAULT_TIGER_ROOT),
                        help="Path to the TypeInfer-Replication checkout (default: $TIGER_ROOT or ~/TypeInfer-Replication)")
    parser.add_argument("--generation-ckpt", default="models/generation-model/model-best.ckpt")
    parser.add_argument("--similarity-ckpt", default="models/similarity-model/model-best.ckpt")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gen-k", type=int, default=5)
    parser.add_argument("--gen-max-len", type=int, default=30)
    parser.add_argument("--gen-batch-size", type=int, default=1)
    parser.add_argument("--rank-batch-size", type=int, default=16)
    args = parser.parse_args()

    for run_id in range(1, args.run + 1):
        _run_once(args, run_id)


if __name__ == "__main__":
    main()
