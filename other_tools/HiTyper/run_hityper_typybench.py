#!/usr/bin/env python3
"""Run the HiTyper baseline on TypyBench projects.

The wrapper copies TypyBench `repo_stripped` projects, runs HiTyper's static
`infer` command per Python file, applies inferred function parameter/return
annotations back to the copied repositories, and records progress under
StaticTyper/logs.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
import tokenize
import io
from datetime import datetime
from pathlib import Path
from typing import Any

HOME = Path.home()


def _find_static_typer_root() -> Path:
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        if (parent / "experiments" / "my_experiment_pipeline.py").exists():
            return parent
    raise RuntimeError("Could not locate StaticTyper root")


PROJECT_ROOT = _find_static_typer_root()
SOURCE_ROOT = Path(os.environ.get("TYPYBENCH_ROOT", os.environ.get("TYPYBENCHDATA_ROOT", str(HOME / "typybenchdata")))).expanduser()
DEFAULT_HITYPER_ROOT = Path(os.environ.get("HITYPER_ROOT", str(HOME / "HiTyper"))).expanduser()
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
EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git", ".mypy_cache"}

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
                if tok.string in "([{":
                    depth += 1
                elif tok.string in ")]}":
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


def _clean_type(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    s = str(value).strip().strip("`")
    if not s or s in {"?", "unknown", "Unknown", "<unk>", "TYPE", "NoneType"}:
        return None
    # HiTyper sometimes emits bare names with spaces or comments; keep only plausible expressions.
    return s if _validate_type_expr(s) else None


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
    pred = _clean_type(pred)
    if not pred:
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
    if name in {"self", "cls"}:
        return src, False, "self-cls"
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


def _location_to_qname(location: str) -> str | None:
    if "@" not in location:
        return None
    func, cls = location.rsplit("@", 1)
    if not func or func == "global":
        return None
    return func if cls == "global" else f"{cls}.{func}"


def _result_file_for(output_dir: Path, source: Path) -> Path | None:
    expected = output_dir / (str(source).replace("/", "_").replace(".py", "_INFERREDTYPES.json"))
    if expected.exists():
        return expected
    candidates = sorted(output_dir.glob("*_INFERREDTYPES.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _run_hityper_file(
    hityper_bin: Path,
    project_root: Path,
    file_path: Path,
    output_dir: Path,
    timeout: int,
    use_type4py: bool = False,
) -> tuple[Path | None, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(hityper_bin),
        "infer",
        "-s", str(file_path),
        "-p", str(project_root),
        "-d", str(output_dir),
        "-n", "1",
    ]
    if use_type4py:
        cmd.append("-t")
    try:
        result = subprocess.run(cmd, cwd=str(project_root), text=True, capture_output=True, timeout=timeout)
        combined = (result.stdout or "") + (result.stderr or "")
    except subprocess.TimeoutExpired as exc:
        return None, f"timeout after {timeout}s: {exc}"
    result_file = _result_file_for(output_dir, file_path)
    return result_file, combined


def _apply_hityper_result(project_root: Path, file_path: Path, payload: dict[str, Any]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    stats = {"applied": 0, "invalid": 0, "unchanged": 0, "locations": 0}
    records: list[dict[str, Any]] = []
    for location, entries in payload.items():
        qname = _location_to_qname(location)
        if qname is None or not isinstance(entries, list):
            continue
        stats["locations"] += 1
        for item in entries:
            if not isinstance(item, dict):
                continue
            cat = item.get("category")
            if cat not in {"arg", "return"}:
                continue
            name = item.get("name")
            if cat == "return":
                name = "return"
            pred = _clean_type(item.get("type"))
            if not name or pred is None:
                stats["invalid"] += 1
                continue
            src = file_path.read_text(encoding="utf-8")
            updated, changed, reason = _apply_one(src, qname, "return" if cat == "return" else "arg", str(name), pred)
            if changed:
                file_path.write_text(updated, encoding="utf-8")
                stats["applied"] += 1
            elif reason == "invalid":
                stats["invalid"] += 1
            else:
                stats["unchanged"] += 1
            records.append({
                "file": str(file_path.relative_to(project_root)),
                "location": location,
                "qname": qname,
                "category": cat,
                "name": name,
                "type": pred,
                "changed": changed,
                "reason": reason,
            })
    return stats, records


def _run_project(project_root: Path, project_log: Path, args: argparse.Namespace) -> dict[str, Any]:
    hityper_root = Path(args.hityper_root).expanduser().resolve()
    hityper_bin = Path(args.hityper_bin).expanduser().resolve() if args.hityper_bin else hityper_root / ".venv" / "bin" / "hityper"
    if not hityper_bin.exists():
        raise RuntimeError(f"HiTyper executable not found: {hityper_bin}")

    files = _py_files(project_root)
    if args.limit_files is not None:
        files = files[: args.limit_files]
    project_log.mkdir(parents=True, exist_ok=True)
    output_root = project_log / "hityper_raw"
    predictions: dict[str, Any] = {}
    stats = {
        "files": len(files),
        "files_done": 0,
        "files_failed": 0,
        "applied": 0,
        "invalid": 0,
        "unchanged": 0,
        "locations": 0,
    }

    try:
        from tqdm import tqdm
        iterable = tqdm(files, desc=project_root.name, unit="file")
    except Exception:
        iterable = files
    for idx, file_path in enumerate(iterable):
        rel = file_path.relative_to(project_root)
        raw_dir = output_root / f"{idx:05d}"
        result_file, output = _run_hityper_file(
            hityper_bin, project_root, file_path, raw_dir, args.timeout, use_type4py=args.type4py
        )
        (raw_dir / "hityper_stdout_stderr.log").write_text(output, encoding="utf-8", errors="replace")
        if result_file is None or not result_file.exists():
            stats["files_failed"] += 1
            predictions[str(rel)] = {"error": "missing result", "log": str((raw_dir / "hityper_stdout_stderr.log").relative_to(project_log))}
            continue
        try:
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        except Exception as exc:
            stats["files_failed"] += 1
            predictions[str(rel)] = {"error": f"bad json: {exc}"}
            continue
        file_stats, records = _apply_hityper_result(project_root, file_path, payload)
        for key in ["applied", "invalid", "unchanged", "locations"]:
            stats[key] += file_stats[key]
        stats["files_done"] += 1
        predictions[str(rel)] = {"stats": file_stats, "records": records, "raw": str(result_file.relative_to(project_log))}

    (project_log / "hityper_predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def _run_once(args: argparse.Namespace, run_id: int) -> None:
    mode = f"hityper_type4py_run{run_id}" if args.type4py else f"hityper_run{run_id}"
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
    print(f"[*] Copying repo_{args.src_suffix} from {SOURCE_ROOT} ({len(allowed)} projects)...")
    copy_typybench(work_root, src_suffix=args.src_suffix, allowed=allowed)
    log_root.mkdir(parents=True, exist_ok=True)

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
        label = "HiTyper+Type4Py" if args.type4py else "HiTyper"
        print(f"[*] {project}: running {label}")
        t0 = time.time()
        try:
            result = _run_project(project_root, log_root / project, args)
            progress[project] = {
                "done": True,
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "elapsed_sec": round(time.time() - t0, 1),
                **result,
            }
        except Exception as exc:
            progress[project] = {"done": False, "elapsed_sec": round(time.time() - t0, 1), "error": str(exc)}
        progress_file.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[✓] {project}: {progress[project]}")

    print(f"\n[✓] Run {run_id} done.")
    print(f"[*] Evaluate with: python experiments/evaluate_typybench.py --mode {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HiTyper on TypyBench")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--projects", nargs="+", default=None)
    parser.add_argument("--start-project", default=None)
    parser.add_argument("--src-suffix", default="stripped")
    parser.add_argument("--hityper-root", default=str(DEFAULT_HITYPER_ROOT))
    parser.add_argument("--hityper-bin", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--type4py", action="store_true", help="Use HiTyper's native Type4Py recommendation model (-t)")
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for run_id in range(1, args.run + 1):
        _run_once(args, run_id)


if __name__ == "__main__":
    main()
