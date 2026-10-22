"""
Strip type annotations from Python source files.

Removes:
  - Function parameter annotations
  - Function return type annotations
  - Variable annotations outside class bodies (module-level and function-local)
    - x: int = 5  →  x = 5
    - x: int      →  (line removed)

Keeps:
  - Class-body annotations (TypedDict fields, dataclass fields, Protocol members, etc.)

Files that libcst cannot parse are copied unchanged (pipeline also skips them).

Usage:
    # strip all projects: original_repo → typybenchdata/{proj}/repo_stripped
    python strip_annotations.py

    # single project
    python strip_annotations.py --project flake8

    # custom output suffix (creates repo_{suffix})
    python strip_annotations.py --suffix clean
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import libcst as cst

HOME        = Path.home()
DATA_ROOT   = Path(os.environ.get("TYPYBENCH_ROOT", HOME / "typybenchdata")).expanduser().resolve()
EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git"}


# ── transformer ───────────────────────────────────────────────────────────────

class _TypeStripper(cst.CSTTransformer):
    def __init__(self) -> None:
        self._scope: list[str] = []   # 'class' | 'func'

    @property
    def _in_class(self) -> bool:
        return bool(self._scope) and self._scope[-1] == "class"

    # ── scope tracking ──────────────────────────────────────────────────────

    def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
        self._scope.append("class")

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.CSTNode:
        self._scope.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
        self._scope.append("func")

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.BaseStatement:
        self._scope.pop()
        return updated_node.with_changes(returns=None)

    # ── annotation removal ──────────────────────────────────────────────────

    def leave_Param(
        self, original_node: cst.Param, updated_node: cst.Param
    ) -> cst.Param:
        return updated_node.with_changes(annotation=None)

    def leave_AnnAssign(
        self, original_node: cst.AnnAssign, updated_node: cst.AnnAssign
    ) -> cst.BaseSmallStatement | cst.RemovalSentinel:
        if self._in_class:
            return updated_node

        if updated_node.value is not None:
            # x: int = expr  →  x = expr
            return cst.Assign(
                targets=[cst.AssignTarget(
                    target=updated_node.target,
                    whitespace_before_equal=cst.SimpleWhitespace(" "),
                    whitespace_after_equal=cst.SimpleWhitespace(" "),
                )],
                value=updated_node.value,
            )

        # x: int  →  remove line
        return cst.RemovalSentinel.REMOVE

    # ── guard against empty body ─────────────────────────────────────────────

    def leave_IndentedBlock(
        self, original_node: cst.IndentedBlock, updated_node: cst.IndentedBlock
    ) -> cst.IndentedBlock:
        if not updated_node.body:
            return updated_node.with_changes(
                body=[cst.SimpleStatementLine(body=[cst.Pass()])]
            )
        return updated_node


# ── file / project helpers ────────────────────────────────────────────────────

def strip_source(src: str) -> str:
    tree = cst.parse_module(src)
    return tree.visit(_TypeStripper()).code


def process_file(src_file: Path, dst_file: Path) -> str:
    """Returns 'ok' | 'cst_fail' | 'other'"""
    dst_file.parent.mkdir(parents=True, exist_ok=True)

    if src_file.suffix != ".py":
        shutil.copy2(src_file, dst_file)
        return "ok"

    src_text = src_file.read_text(encoding="utf-8", errors="ignore")
    try:
        dst_file.write_text(strip_source(src_text), encoding="utf-8")
        return "ok"
    except cst.ParserSyntaxError:
        shutil.copy2(src_file, dst_file)
        return "cst_fail"
    except Exception as e:
        shutil.copy2(src_file, dst_file)
        print(f"    [!] {src_file.name}: {e}")
        return "other"


def process_project(project: str, out_suffix: str = "stripped") -> None:
    src_root = DATA_ROOT / project / "original_repo"
    dst_root = DATA_ROOT / project / f"repo_{out_suffix}"

    if not src_root.exists():
        print(f"  [skip] original_repo not found: {project}")
        return

    if dst_root.exists():
        print(f"  [~] already exists, skipping: {project}")
        return

    n_ok = n_cst = n_other = 0
    for src_file in src_root.rglob("*"):
        if not src_file.is_file():
            continue
        if any(part in src_file.parts for part in EXCLUDE_DIRS):
            continue
        rel = src_file.relative_to(src_root)
        result = process_file(src_file, dst_root / rel)
        if result == "ok":
            n_ok += 1
        elif result == "cst_fail":
            n_cst += 1
        else:
            n_other += 1

    py_total = n_ok + n_cst + n_other
    print(
        f"  [✓] {project}: {n_ok}/{py_total} stripped"
        + (f", {n_cst} libcst-fail (copied as-is)" if n_cst else "")
        + (f", {n_other} other-fail" if n_other else "")
    )


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=None, help="단일 프로젝트만 처리")
    parser.add_argument("--suffix", default="stripped",
                        help="출력 디렉토리 이름: repo_{suffix} (기본: stripped)")
    args = parser.parse_args()

    projects = (
        [args.project]
        if args.project
        else sorted(d.name for d in DATA_ROOT.iterdir() if d.is_dir())
    )

    print(f"[*] Stripping annotations → repo_{args.suffix}")
    for proj in projects:
        process_project(proj, args.suffix)
    print("[*] Done.")


if __name__ == "__main__":
    main()
