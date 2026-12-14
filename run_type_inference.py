#!/usr/bin/env python3
"""
Type Inference Runner
: pyrefly + backward inference + aider (LLM) 통합 파이프라인

Usage:
    python run_type_inference.py <project_path> [options]

Example:
    python run_type_inference.py ~/myproject
    python run_type_inference.py ~/myproject --no-backward-inference
    python run_type_inference.py ~/myproject --no-pyrefly
    python run_type_inference.py ~/myproject --dry-run
"""

from __future__ import annotations

from typing import Iterable, Sequence
from libcst._nodes.statement import BaseSmallStatement
import argparse
import copy as _copy_mod
import ast as _ast_mod
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request

#: pyrefly가 sum(iterable, non_int_start)에서 잘못 추론한 -> int 제거 기능
STRIP_BAD_SUM_RETURNS: bool = True
import sys
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst

from usage_analysis import (
    FunctionSignature,
    ModuleAnalysis,
    ProjectPath,
    PythonFunction,
    PythonModule,
    PythonProject,
    UsageAnalysis,
    guess_src_root,
    parse_module_with_ast_fallback,
    remove_comments,
    get_decorator_name,
    split_import_path,
    to_abs_import_path,
)
from type_inference_pipeline import (
    BackwardInferenceEngine,
    BackwardInferenceResult,
    _CallFinder,
    FunctionScore,
    TypeInferencePipeline,
    _LocalVarTypeTracker,
    _MODULE_DICT_SENTINEL,
    _parse_union_parts,
    _simplify_union,
    _strip_type_quotes,
)
from llm_config import (
    build_llm_subprocess_env,
    resolve_llm_config,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AIDER_MODEL        = "openai/google/gemma-4-E4B-it"
API_BASE           = os.environ.get("SALT_API_BASE", "")
API_KEY            = ""
API_KEY_TARGET_ENV = "OPENAI_API_KEY"

AIDER_PROMPT_TEMPLATE = """\
### Task: Add Type Annotations to a Specific Function
- **Target Function**: {func_name}
- **Objective**: Infer and add Python type hints to the parameters and return value.

### Context from static analysis:
{static_hints}

### Instructions:
1. Use the context above (call sites, callee signatures) to infer types accurately.
2. Use exactly ONE `SEARCH/REPLACE` block.
3. Modify only the function signature — do NOT change the body.
4. Add imports (from typing import ...) only if strictly needed.
5. If a parameter already has a type annotation, you may replace it with a more accurate one.
6. Do NOT add or change default values (e.g. `= None`). Only add/change type annotations.

Please provide the type hints now.
"""

DIRECT_LLM_PROMPT_TEMPLATE = """\
You are adding Python type annotations for exactly one target function.

Target function: {func_name}

Static analysis hints:
{static_hints}

Source context:
```python
{context}
```

Return only a JSON object with this shape:
{{
  "params": {{"param_name": "type_expression"}},
  "return": "type_expression"
}}

Rules:
- Modify only the target function signature.
- Do not include self or cls in params.
- Use valid Python annotation expressions.
- Use null for "return" only if you genuinely cannot infer it.
"""

NO_HINTS_MSG = "(No static hints available — infer from function body and usage.)"


class _ModuleDictDispatchFocusCollector(cst.CSTVisitor):
    """Find concrete module functions called through a module-dict local.

    This is only used to widen incremental static focus. The actual type
    inference still happens in BackwardInferenceEngine.
    """

    def __init__(
        self,
        engine: BackwardInferenceEngine,
        mname: str,
        dict_map: dict[str, str],
        var_types: dict[str, str],
    ) -> None:
        self.engine = engine
        self.mname = mname
        self.dict_map = dict_map
        self.var_types = var_types
        self.extra: set[ProjectPath] = set()

    def visit_Call(self, node: cst.Call) -> None:
        func = node.func
        if not (
            isinstance(func, cst.Attribute)
            and isinstance(func.attr, cst.Name)
        ):
            return

        sentinel: str | None = None
        if isinstance(func.value, cst.Name):
            sentinel = self.var_types.get(func.value.value)
        elif (
            isinstance(func.value, cst.Subscript)
            and isinstance(func.value.value, cst.Name)
        ):
            sentinel = self.dict_map.get(func.value.value.value)

        if sentinel and sentinel.startswith(_MODULE_DICT_SENTINEL):
            self.extra.update(
                self.engine._resolve_module_dict_callees(
                    sentinel, func.attr.value, self.mname,
                )
            )

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


def _module_dict_dispatch_focus_extra(
    focus: set[ProjectPath],
    ua: UsageAnalysis,
    annotated_sigs: dict[ProjectPath, FunctionSignature],
) -> set[ProjectPath]:
    """Heuristically add concrete module-dict callees to incremental focus."""
    if not focus:
        return set()

    engine = BackwardInferenceEngine(ua, annotated_sigs)
    extra: set[ProjectPath] = set()
    for caller_path in list(focus):
        elem = ua.path2elem.get(caller_path)
        if not isinstance(elem, PythonFunction):
            continue
        dict_map = engine._effective_dict_maps.get(caller_path.module)
        if not dict_map:
            continue

        vt = _LocalVarTypeTracker(dict_map)
        elem.tree.body.visit(vt)
        collector = _ModuleDictDispatchFocusCollector(
            engine, caller_path.module, dict_map, vt.var_types,
        )
        elem.tree.body.visit(collector)
        extra.update(collector.extra)

    return extra - focus

BAD_ARG_PROMPT_TEMPLATE = """\
### Task: Fix Parameter Type Annotation
- **Target Function**: {func_name}
- **Problem**: pyrefly bad-argument-type errors — callers pass types that don't match the current annotation.

### Type mismatch details:
{static_hints}

### Instructions:
1. Use the context (callee body + caller call sites shown below) to determine the correct parameter type.
2. Use exactly ONE `SEARCH/REPLACE` block.
3. Only change the annotated parameter(s) listed above — do NOT change the function body.
4. Add imports (from typing import ...) only if strictly needed.
5. Replace the current (wrong) annotation with the type that callers actually pass.

Please provide the corrected type annotation now.
"""

_TOKEN_RE = re.compile(
    r"Tokens:\s+([\d,]+)\s+sent.*?\s+([\d,]+)\s+received", re.IGNORECASE
)
_REASONING_RE = re.compile(
    r"([\d,]+)\s+reasoning", re.IGNORECASE
)
_CACHED_INPUT_RE = re.compile(
    r"([\d,]+)\s+(?:cached input|cache hit)", re.IGNORECASE
)
_APPROX_INPUT_RE = re.compile(
    r"Input tokens:\s*~?([\d,]+)\s+of", re.IGNORECASE
)
_APPROX_OUTPUT_RE = re.compile(
    r"Output tokens:\s*~?([\d,]+)\s+of", re.IGNORECASE
)


def _estimate_reasoning_tokens_from_aider_output(text: str) -> int:
    marker = "► THINKING"
    idx = text.find(marker)
    if idx < 0:
        return 0
    end = text.find("► ANSWER", idx)
    chunk = text[idx:end if end >= 0 else len(text)]
    # Fallback for providers that stream reasoning but return no usage. This is
    # intentionally approximate; it keeps failed/token-limit calls from looking free.
    return max(0, len(chunk) // 4)


def _parse_aider_tokens(text: str) -> tuple[int, int, int, int]:
    """Parse aider token logs. Returns (sent, received, reasoning, cached)."""
    def to_int(val: str) -> int:
        return int(val.replace(",", ""))

    m = _TOKEN_RE.search(text)
    if m:
        reasoning = 0
        r = _REASONING_RE.search(text)
        if r:
            reasoning = to_int(r.group(1))
        c = _CACHED_INPUT_RE.search(text)
        cached = to_int(c.group(1)) if c else 0
        return to_int(m.group(1)), to_int(m.group(2)), reasoning, cached

    input_m = _APPROX_INPUT_RE.search(text)
    output_m = _APPROX_OUTPUT_RE.search(text)
    sent = to_int(input_m.group(1)) if input_m else 0
    received = to_int(output_m.group(1)) if output_m else 0
    reasoning = _estimate_reasoning_tokens_from_aider_output(text)
    if received == 0:
        received = reasoning
    return sent, received, reasoning, 0


@dataclass
class AiderResult:
    success: bool
    tokens_sent: int = 0
    tokens_received: int = 0
    tokens_reasoning: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    tokens_cached: int = 0


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


_EXCLUDE_DIRS = {".venv", ".mypy_cache", ".git", ".github", ".tox", ".pytest_cache",
                 "venv", "build", "dist", "__pycache__", "node_modules"}


def _is_project_py(p: Path, root: Path | None = None) -> bool:
    """dot-directory나 제외 디렉토리 아래 파일이면 False.

    root가 주어지면 프로젝트 루트 기준 상대 경로만 검사하여,
    상위 디렉토리(예: ~/.cache, ~/.gemini, /tmp/build 등) 이름 때문에
    프로젝트 전체가 누락되는 문제를 방지한다.
    """
    if root is not None:
        try:
            parts = p.resolve().relative_to(root.resolve()).parts
        except ValueError:
            parts = p.parts
    else:
        parts = p.parts
    return not any(part.startswith(".") or part in _EXCLUDE_DIRS for part in parts)


def _iter_project_py_files(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> Iterable[Path]:
    """Yield project Python files, optionally restricted to known changed files."""
    if files is not None:
        seen: set[Path] = set()
        for py_file in files:
            py_file = Path(py_file)
            if not py_file.is_absolute():
                # Callers pass both project-relative paths and cwd-relative
                # concrete paths. Prefer an existing concrete path before
                # interpreting it relative to proj_root.
                py_file = py_file if py_file.exists() else proj_root / py_file
            try:
                py_file = py_file.resolve()
            except Exception:
                pass
            if py_file in seen or py_file.suffix != ".py" or not py_file.exists():
                continue
            seen.add(py_file)
            if _is_project_py(py_file, root=proj_root):
                yield py_file
        return

    src_root = guess_src_root(proj_root)
    for py_file in src_root.rglob("*.py"):
        if _is_project_py(py_file, root=proj_root):
            yield py_file


def _snapshot_project_file_hashes(proj_root: Path) -> dict[Path, int]:
    result: dict[Path, int] = {}
    for py_file in _iter_project_py_files(proj_root):
        try:
            result[py_file.resolve()] = hash(py_file.read_bytes())
        except Exception:
            pass
    return result


def _changed_files_from_hashes(proj_root: Path, before: dict[Path, int]) -> set[Path]:
    changed: set[Path] = set()
    current_seen: set[Path] = set()
    for py_file in _iter_project_py_files(proj_root):
        try:
            rpath = py_file.resolve()
            current_seen.add(rpath)
            digest = hash(py_file.read_bytes())
        except Exception:
            continue
        if before.get(rpath) != digest:
            changed.add(rpath)
    changed.update(set(before) - current_seen)
    return changed


def parse_project(root: Path) -> PythonProject:
    src = guess_src_root(root)
    return PythonProject.parse_from_root(
        src,
        discard_bad_files=True,
        ignore_dirs=_EXCLUDE_DIRS,
        file_filter=lambda p: _is_project_py(p, root=root),
    )


def path_to_file(proj_root: Path, proj_path: ProjectPath) -> Path | None:
    """ProjectPath → 실제 .py 파일 경로."""
    mod_rel = proj_path.module.replace(".", "/")
    src = guess_src_root(proj_root)
    candidates = [
        src / (mod_rel + ".py"),
        src / mod_rel / "__init__.py",
        proj_root / (mod_rel + ".py"),
        proj_root / mod_rel / "__init__.py",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def read_annotated_sigs(proj: PythonProject) -> dict[ProjectPath, FunctionSignature]:
    """
    현재 파일에서 return 타입이 annotated된 함수들의 시그니처를 수집.
    (forward inference 전파의 source가 될 수 있는 함수들)
    """
    result: dict[ProjectPath, FunctionSignature] = {}
    for elem in proj.all_elems():
        if not isinstance(elem, PythonFunction):
            continue
        sig = elem.get_signature()
        if sig.returns is not None:  # return 타입만 있어도 propagation에 사용 가능
            result[elem.path] = sig
    return result


def _signature_fingerprint(sig: FunctionSignature) -> tuple[tuple[str, str | None], str | None]:
    params = tuple(
        (
            name,
            _CST_CODEGEN_MODULE.code_for_node(annot.annotation) if annot is not None else None,
        )
        for name, annot in sig.params.items()
    )
    ret = _CST_CODEGEN_MODULE.code_for_node(sig.returns.annotation) if sig.returns is not None else None
    return params, ret


def signature_fingerprints_for_dirty(
    proj: PythonProject,
) -> dict[ProjectPath, tuple[tuple[str, str | None], str | None]]:
    return {
        elem.path: _signature_fingerprint(elem.get_signature())
        for elem in proj.all_elems()
        if isinstance(elem, PythonFunction)
    }


def diff_signature_fingerprints(
    before: dict[ProjectPath, tuple[tuple[str, str | None], str | None]],
    after: dict[ProjectPath, tuple[tuple[str, str | None], str | None]],
) -> set[ProjectPath]:
    return {path for path, fp in after.items() if before.get(path) != fp} | {
        path for path in before if path not in after
    }


def count_fully_annotated(proj: PythonProject) -> int:
    """모든 param + return이 annotated된 함수 수."""
    count = 0
    for elem in proj.all_elems():
        if not isinstance(elem, PythonFunction):
            continue
        sig = elem.get_signature()
        if sig.n_annotated() == sig.n_annots() and sig.n_annots() > 0:
            count += 1
    return count


def get_fully_annotated_set(proj: PythonProject) -> set[ProjectPath]:
    """모든 param + return이 annotated된 함수의 ProjectPath 집합 반환."""
    result: set[ProjectPath] = set()
    for elem in proj.all_elems():
        if not isinstance(elem, PythonFunction):
            continue
        sig = elem.get_signature()
        if sig.n_annotated() == sig.n_annots() and sig.n_annots() > 0:
            result.add(elem.path)
    return result


# ---------------------------------------------------------------------------
# pyrefly
# ---------------------------------------------------------------------------


def run_pyrefly(proj_root: Path, parameter_types: bool = True) -> bool:
    """pyrefly infer 실행. 성공 여부 반환."""
    src = guess_src_root(proj_root)
    cmd = ["pyrefly", "infer"]
    if not parameter_types:
        cmd.append("--parameter-types=false")
    cmd.append(str(src))
    try:
        result = subprocess.run(
            cmd,
            cwd=proj_root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            print(f"  [pyrefly] warning: exit {result.returncode}")
            if result.stderr:
                print(textwrap.indent(result.stderr[:300], "    "))
        return True
    except subprocess.TimeoutExpired:
        print("  [pyrefly] timeout")
        return False
    except FileNotFoundError:
        print("  [pyrefly] not found — skipping")
        return False


# ---------------------------------------------------------------------------
# pyrefly baseline 검증
# ---------------------------------------------------------------------------

@dataclass
class PyreflyError:
    file_path: Path  # absolute
    line: int
    message: str = ""

_PYREFLY_ERROR_RE = re.compile(r"^\s*-->\s*(.+\.py):(\d+):\d+", re.MULTILINE)

# Matches: ERROR Argument `A` is not assignable to parameter `p` with type `T` in function `F` [bad-argument-type]
#          --> path/to/file.py:line:col
_PYREFLY_BAD_ARG_TYPE_RE = re.compile(
    r"ERROR Argument `([^`]+)` is not assignable to parameter `([^`]+)` with type `([^`]+)`"
    r" in function `([^`]+)` \[bad-argument-type\]\s*\n\s*-->\s*(.+?\.py):(\d+):\d+",
    re.MULTILINE,
)


@dataclass
class BadArgumentError:
    actual_type: str    # type the caller actually passes
    param_name: str     # parameter name in callee
    declared_type: str  # currently declared type in callee
    callee_func: str    # fully qualified callee function name (e.g. "mod.Class.method")
    callsite_file: Path
    callsite_line: int


def run_pyrefly_bad_arg_errors(proj_root: Path) -> list[BadArgumentError]:
    """Run pyrefly check and collect all bad-argument-type errors."""
    src = guess_src_root(proj_root)
    try:
        result = subprocess.run(
            ["pyrefly", "check", str(src)],
            cwd=proj_root, capture_output=True, text=True, timeout=120,
        )
        errors: list[BadArgumentError] = []
        text = result.stdout + result.stderr
        for m in _PYREFLY_BAD_ARG_TYPE_RE.finditer(text):
            actual_type = m.group(1)
            param_name = m.group(2)
            declared_type = m.group(3)
            callee_func = m.group(4)
            raw_path = m.group(5)
            line_str = m.group(6)
            p = Path(raw_path)
            abs_path = p if p.is_absolute() else (proj_root / p).resolve()
            errors.append(BadArgumentError(
                actual_type=actual_type,
                param_name=param_name,
                declared_type=declared_type,
                callee_func=callee_func,
                callsite_file=abs_path,
                callsite_line=int(line_str),
            ))
        return errors
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []


def run_pyrefly_update_baseline(proj_root: Path, baseline_path: Path) -> bool:
    """현재 상태를 pyrefly baseline으로 저장."""
    src = guess_src_root(proj_root)
    try:
        subprocess.run(
            ["pyrefly", "check", f"--baseline={baseline_path}", "--update-baseline", str(src)],
            cwd=proj_root, capture_output=True, text=True, timeout=120,
        )
        print(f"  [baseline] updated: {baseline_path}")
        return True
    except subprocess.TimeoutExpired:
        print("  [baseline] timeout")
        return False
    except FileNotFoundError:
        print("  [baseline] pyrefly not found")
        return False


def _pyrefly_error_key(error: PyreflyError) -> tuple[str, int, str]:
    return (str(error.file_path.resolve()), error.line, error.message)


def _is_ignored_pyrefly_error(error: PyreflyError) -> bool:
    message = error.message or ""
    ignored_codes = (
        "no-matching-overload",
        "bad-typed-dict-key",
    )
    return any(code in message for code in ignored_codes)


def _pyrefly_message_param_names(message: str) -> set[str]:
    return set(re.findall(r"parameter `([^`]+)`", message or ""))


def _is_default_wrapper_mismatch_error(message: str, params: set[str]) -> bool:
    if "[bad-function-definition]" not in (message or ""):
        return False
    if "Default `" not in message or "not assignable to parameter `" not in message:
        return False
    if "DefaultPlaceholder" not in message and "Default" not in message:
        return False
    return bool(_pyrefly_message_param_names(message) & params)


def run_pyrefly_check_new_errors(
    proj_root: Path, baseline_path: Path
) -> list[PyreflyError]:
    """baseline 대비 새로 생긴 에러 반환."""
    if not baseline_path.exists():
        return []
    src = guess_src_root(proj_root)
    try:
        result = subprocess.run(
            ["pyrefly", "check", f"--baseline={baseline_path}", str(src)],
            cwd=proj_root, capture_output=True, text=True, timeout=120,
        )
        errors: list[PyreflyError] = []
        output = result.stdout + result.stderr
        for m in _PYREFLY_ERROR_RE.finditer(output):
            raw_path, line_str = m.group(1), m.group(2)
            p = Path(raw_path)
            abs_path = p if p.is_absolute() else (proj_root / p).resolve()
            prev_line = output.rfind("\n", 0, m.start())
            prev_prev_line = output.rfind("\n", 0, prev_line)
            message = output[prev_prev_line + 1:prev_line].strip() if prev_line != -1 else ""
            error = PyreflyError(file_path=abs_path, line=int(line_str), message=message)
            if _is_ignored_pyrefly_error(error):
                continue
            errors.append(error)
        return errors
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []


# ---------------------------------------------------------------------------
# pyrefly 후처리: 함수 호출 default인 파라미터 annotation 제거
# ---------------------------------------------------------------------------


class _CallDefaultCollector(cst.CSTVisitor):
    """annotation이 있는 default 파라미터를 (func_name, param_name)으로 수집.

    default가 literal(int/str/…)이든 Call이든 무관하게 수집 — pyrefly가 default만
    보고 추가한 annotation을 식별하기 위한 before-snapshot용.
    """

    def __init__(self) -> None:
        self.found: set[tuple[str, str]] = set()
        self._func_stack: list[str] = []

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._func_stack.append(node.name.value)
        return True

    def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
        if self._func_stack:
            self._func_stack.pop()

    def visit_AsyncFunctionDef(self, node: cst.AsyncFunctionDef) -> bool:
        self._func_stack.append(node.name.value)
        return True

    def leave_AsyncFunctionDef(self, node: cst.AsyncFunctionDef) -> None:
        if self._func_stack:
            self._func_stack.pop()

    def visit_Param(self, node: cst.Param) -> None:
        if (node.annotation is not None
                and node.default is not None
                and self._func_stack):
            self.found.add((self._func_stack[-1], node.name.value))


class _CallDefaultAnnotationStripper(cst.CSTTransformer):
    """pyrefly가 default 파라미터에 새로 추가한 annotation만 제거.

    default가 literal이든 Call이든 무관하게 적용.
    skip에 있는 (func_name, param_name)은 pipeline이 이미 쓴 annotation이므로 보호.
    """

    def __init__(self, skip: set[tuple[str, str]], never_strip: set[tuple[str, str]] | None = None) -> None:
        self.skip = skip
        self.never_strip = never_strip or set()
        self._func_stack: list[str] = []
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
        if self._class_stack:
            self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._func_stack.append(node.name.value)
        return True

    def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
        if self._func_stack:
            self._func_stack.pop()
        return updated

    def visit_AsyncFunctionDef(self, node: cst.AsyncFunctionDef) -> bool:
        self._func_stack.append(node.name.value)
        return True

    def leave_AsyncFunctionDef(self, original: cst.AsyncFunctionDef, updated: cst.AsyncFunctionDef) -> cst.AsyncFunctionDef:
        if self._func_stack:
            self._func_stack.pop()
        return updated

    def leave_Param(self, _, updated: cst.Param) -> cst.Param:
        if updated.annotation is None or updated.default is None:
            return updated
        func_name = self._func_stack[-1] if self._func_stack else ""
        scoped_func_name = f"{self._class_stack[-1]}.{func_name}" if self._class_stack else func_name
        key = (func_name, updated.name.value)
        scoped_key = (scoped_func_name, updated.name.value)
        # Backward inference stores full paths such as ``Progress.open`` while
        # this CST stripper sees the current class plus local function name.
        # Match both forms so protected call-default annotations do not get
        # stripped and re-added forever across static passes.
        protected = (
            key in self.skip or key in self.never_strip
            or scoped_key in self.skip or scoped_key in self.never_strip
        )
        if not protected:
            protected = any(
                p == updated.name.value and (
                    f == scoped_func_name
                    or f.endswith("." + scoped_func_name)
                    or f.endswith("." + func_name)
                )
                for f, p in (*self.skip, *self.never_strip)
            )
        if protected:
            return updated  # pipeline이 쓴 annotation — 보호
        return updated.with_changes(annotation=None)


def snapshot_call_default_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> dict[Path, set[tuple[str, str]]]:
    """pyrefly 실행 전, annotation이 있는 call-default 파라미터 스냅샷.

    반환: {file_path: {(func_name, param_name)}}
    """
    result: dict[Path, set[tuple[str, str]]] = {}
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)
            collector = _CallDefaultCollector()
            module.visit(collector)
            if collector.found:
                result[py_file] = collector.found
        except Exception:
            pass
    return result


def strip_call_default_annotations(
    proj_root: Path,
    before: dict[Path, set[tuple[str, str]]],
    never_strip: dict[Path, set[tuple[str, str]]] | None = None,
    files: Iterable[Path] | None = None,
) -> int:
    """pyrefly가 default 파라미터에 새로 추가한 annotation만 제거.

    default가 literal(int/str/…)이든 Call이든 무관하게 적용.
    before: snapshot_call_default_annotations()로 찍은 pyrefly 실행 전 스냅샷.
    이미 있던 annotation(pipeline/LLM이 쓴 것)은 건드리지 않음.
    변경된 파일 수를 반환.
    """
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            # Fast path: this cleanup only removes annotations from parameters
            # that also have defaults, e.g. ``x: T = Foo()``.  If the file has
            # no such textual shape, avoid a LibCST parse/transform.
            if not re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=,\)]+?=", src):
                continue
            skip = before.get(py_file) or before.get(py_file.resolve()) or set()
            ns = (never_strip or {})
            file_never_strip = ns.get(py_file) or ns.get(py_file.resolve()) or set()
            module = cst.parse_module(src)
            new_module = module.visit(_CallDefaultAnnotationStripper(skip=skip, never_strip=file_never_strip))
            new_src = new_module.code
            if new_src != src:
                py_file.write_text(new_src, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed


# ---------------------------------------------------------------------------
# pyrefly 후처리: stub-body 함수에 붙은 잘못된 -> None 제거
# ---------------------------------------------------------------------------


def _is_cst_stub_smalls(smalls: Sequence[BaseSmallStatement]) -> bool:
    """pass/ellipsis/docstring/raise NotImplementedError 로만 이뤄진 small statement 시퀀스인지 확인."""
    for small in smalls:
        if isinstance(small, cst.Pass):
            continue
        elif isinstance(small, cst.Expr):
            val = small.value
            if isinstance(val, cst.Ellipsis):
                continue
            elif isinstance(val, (cst.SimpleString, cst.FormattedString, cst.ConcatenatedString)):
                continue
            else:
                return False
        elif isinstance(small, cst.Raise):
            exc = small.exc
            if exc is None:
                return False
            name = (exc.func.value if isinstance(exc, cst.Call) and isinstance(exc.func, cst.Name)
                    else (exc.value if isinstance(exc, cst.Name) else ""))
            if name in ("NotImplementedError", "NotImplemented"):
                continue
            return False
        else:
            return False
    return True


def _is_cst_stub_body(funcdef: cst.FunctionDef) -> bool:
    """CST만으로 stub 함수 판별 (pass / ... / docstring / raise NotImplementedError).
    def foo(): ...  (한 줄 바디 = SimpleStatementSuite) 도 처리."""
    for dec in funcdef.decorators:
        d = dec.decorator
        name = (d.value if isinstance(d, cst.Name)
                else (d.attr.value if isinstance(d, cst.Attribute) and isinstance(d.attr, cst.Name)
                      else ""))
        if name == "abstractmethod":
            return True
    body = funcdef.body
    if isinstance(body, cst.SimpleStatementSuite):
        return _is_cst_stub_smalls(body.body)
    if not isinstance(body, cst.IndentedBlock):
        return False
    for stmt in body.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            return False
        if not _is_cst_stub_smalls(stmt.body):
            return False
    return True


class _StubReturnAnnotationCollector(cst.CSTVisitor):
    """stub-body 함수 중 return annotation이 이미 있는 (class, func) 쌍 수집."""

    def __init__(self) -> None:
        self.found: set[tuple[str, str]] = set()
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        self._class_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if node.returns is not None and _is_cst_stub_body(node):
            cls = self._class_stack[-1] if self._class_stack else ""
            self.found.add((cls, node.name.value))
        return True


def snapshot_funcs_with_return_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> dict[Path, set[str]]:
    """pyrefly 실행 전, return annotation이 있는 모든 함수 이름 스냅샷 (stub 여부 무관).

    strip_complex_return_types의 보호 목록으로 사용: LLM이 이미 쓴 복잡한 return
    annotation이 pyrefly 이후 strip_complex_return_types에 의해 제거되는 것을 막는다.
    """
    result: dict[Path, set[str]] = {}
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            tree = _ast_mod.parse(src)
            funcs_with_ret = {
                node.name
                for node in _ast_mod.walk(tree)
                if isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef))
                and node.returns is not None
            }
            if funcs_with_ret:
                result[py_file.resolve()] = funcs_with_ret
        except Exception:
            pass
    return result


def snapshot_stub_return_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> dict[Path, set[tuple[str, str]]]:
    """pyrefly 실행 전, return annotation이 있는 stub 함수 스냅샷."""
    result: dict[Path, set[tuple[str, str]]] = {}
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)
            collector = _StubReturnAnnotationCollector()
            module.visit(collector)
            if collector.found:
                result[py_file] = collector.found
        except Exception:
            pass
    return result


class _PyreflyPreSnapshotCollector(cst.CSTVisitor):
    """Collect pyrefly pre-snapshot data in one CST traversal."""

    def __init__(self) -> None:
        self.call_defaults: set[tuple[str, str]] = set()
        self.stub_returns: set[tuple[str, str]] = set()
        self.return_funcs: set[str] = set()
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        self._class_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        cls = self._class_stack[-1] if self._class_stack else ""
        func_name = node.name.value
        if node.returns is not None:
            self.return_funcs.add(func_name)
            if _is_cst_stub_body(node):
                self.stub_returns.add((cls, func_name))
        for param in (*node.params.params, *node.params.kwonly_params):
            if param.default is None or param.annotation is None:
                continue
            if isinstance(param.default, cst.Call):
                scoped = f"{cls}.{func_name}" if cls else func_name
                self.call_defaults.add((scoped, param.name.value))
        return True


def snapshot_pyrefly_pre_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> tuple[
    dict[Path, set[tuple[str, str]]],
    dict[Path, set[tuple[str, str]]],
    dict[Path, set[str]],
]:
    """Combined pre-pyrefly snapshot for call defaults, stubs, and returns."""
    call_defaults: dict[Path, set[tuple[str, str]]] = {}
    stub_returns: dict[Path, set[tuple[str, str]]] = {}
    return_funcs: dict[Path, set[str]] = {}
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            module = cst.parse_module(py_file.read_text(encoding="utf-8"))
            collector = _PyreflyPreSnapshotCollector()
            module.visit(collector)
            if collector.call_defaults:
                call_defaults[py_file] = collector.call_defaults
            if collector.stub_returns:
                stub_returns[py_file] = collector.stub_returns
            if collector.return_funcs:
                return_funcs[py_file.resolve()] = collector.return_funcs
        except Exception:
            pass
    return call_defaults, stub_returns, return_funcs


class _OverloadNameCollector(cst.CSTVisitor):
    """scope별 @overload 함수 이름 수집."""

    def __init__(self) -> None:
        self.names: set[tuple[str, str]] = set()
        self.nullable_names: set[tuple[str, str]] = set()
        self.typevar_impl_names: set[tuple[str, str]] = set()
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        self._class_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        cls = self._class_stack[-1] if self._class_stack else ""
        key = (cls, node.name.value)
        if _is_overload_function(node):
            self.names.add(key)
            if node.returns is not None:
                ret = _CST_CODEGEN_MODULE.code_for_node(node.returns.annotation)
                if "None" in ret:
                    self.nullable_names.add(key)
        elif key in self.names and node.returns is not None:
            ret = _CST_CODEGEN_MODULE.code_for_node(node.returns.annotation)
            if "TypeVar" in ret or re.search(r"\b_[A-Za-z0-9_]*Value\b", ret):
                self.typevar_impl_names.add(key)
        return False


def _is_overload_function(node: cst.FunctionDef) -> bool:
    return any(
        (isinstance(dec.decorator, cst.Name) and dec.decorator.value == "overload")
        or (isinstance(dec.decorator, cst.Attribute)
            and isinstance(dec.decorator.attr, cst.Name)
            and dec.decorator.attr.value == "overload")
        for dec in node.decorators
    )


class _StubNoneReturnStripper(cst.CSTTransformer):
    """pyrefly가 새로 추가한 overload/stub -> None return annotation 제거."""

    def __init__(
        self,
        skip: set[tuple[str, str]],
        strip_only: set[tuple[str, str]] | None = None,
        overload_names: set[tuple[str, str]] | None = None,
    ) -> None:
        self.skip = skip
        self.strip_only = strip_only  # None이면 전부 strip, 아니면 이 집합에 속한 것만 strip
        self.overload_names = overload_names or set()
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
        if updated.returns is None:
            return updated
        annot_node = updated.returns.annotation
        if not (isinstance(annot_node, cst.Name) and annot_node.value == "None"):
            return updated

        cls = self._class_stack[-1] if self._class_stack else ""
        scoped_name = (cls, updated.name.value)
        if scoped_name in self.skip:
            return updated  # pipeline이 이미 쓴 annotation — 보호

        is_overload = _is_overload_function(updated)
        if is_overload:
            self.overload_names.add(scoped_name)
        is_overload_impl = scoped_name in self.overload_names and not is_overload
        if is_overload_impl:
            print(f"    [overload-strip] stripping -> None from implementation {cls}.{updated.name.value}")
            return updated.with_changes(returns=None)

        if not _is_cst_stub_body(updated):
            return updated
        # @overload 스텁: -> None은 절대 올바른 타입이 아니므로 strip_only 무관하게 항상 strip
        if not is_overload and self.strip_only is not None and scoped_name not in self.strip_only:
            return updated  # subclass override 없는 일반 stub — 보호
        print(f"    [stub-strip] stripping -> None from {cls}.{updated.name.value}  skip_size={len(self.skip)}")
        return updated.with_changes(returns=None)


def restore_stub_none_returns(
    proj_root: Path,
    before: dict[Path, set[tuple[str, str]]],
    files: Iterable[Path] | None = None,
) -> int:
    """pyrefly가 제거한 stub -> None annotation 복원.

    before: pyrefly 실행 전 snapshot_stub_return_annotations() 결과.
    before에 있던 (class, func) 쌍이 현재 파일에서 -> None이 사라져 있으면 복원.
    변경된 파일 수를 반환.
    """
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        expected = before.get(py_file) or before.get(py_file.resolve()) or set()
        if not expected:
            continue
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)

            # 현재 파일에서 -> None이 있는 stub (class, func) 수집
            collector = _StubReturnAnnotationCollector()
            module.visit(collector)
            current = collector.found

            # before에 있었는데 지금 없는 것 → pyrefly가 제거한 것
            to_restore = expected - current
            if not to_restore:
                continue

            restorer = _StubNoneReturnRestorer(to_restore)
            new_module = module.visit(restorer)
            new_src = new_module.code
            if new_src != src:
                py_file.write_text(new_src, encoding="utf-8")
                changed += 1
                print(f"    [stub-restore] restored -> None for: {to_restore} in {py_file.name}")
        except Exception:
            pass
    return changed


class _StubNoneReturnRestorer(cst.CSTTransformer):
    """pyrefly가 제거한 stub -> None return annotation 복원."""

    def __init__(self, restore: set[tuple[str, str]]) -> None:
        self._restore = restore
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
        if self._class_stack:
            self._class_stack.pop()
        return updated

    def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
        if updated.returns is not None:
            return updated  # 이미 annotation 있음
        if not _is_cst_stub_body(updated):
            return updated
        cls = self._class_stack[-1] if self._class_stack else ""
        if (cls, updated.name.value) not in self._restore:
            return updated
        try:
            return updated.with_changes(
                returns=cst.Annotation(annotation=cst.parse_expression("None"))
            )
        except cst.ParserSyntaxError:
            return updated


def strip_stub_none_returns(
    proj_root: Path,
    before: dict[Path, set[tuple[str, str]]],
    strip_only: dict[Path, set[tuple[str, str]]] | None = None,
    files: Iterable[Path] | None = None,
) -> int:
    """pyrefly가 stub-body 함수에 새로 추가한 -> None return annotation 제거.

    strip_only가 주어지면 해당 파일의 해당 (class, func) 집합만 strip.
    (subclass override가 없는 stub은 제외하기 위해 사용)
    변경된 파일 수를 반환.
    """
    changed = 0
    # If strip_only is provided, only those files can possibly be changed.
    # Avoid scanning the whole project every static pass.
    iter_files = files
    if iter_files is None and strip_only is not None:
        iter_files = strip_only.keys()
    for py_file in _iter_project_py_files(proj_root, iter_files):
        try:
            src = py_file.read_text(encoding="utf-8")
            # Most passes have no new stub ``-> None`` pollution in most files.
            # Avoid an expensive LibCST parse/transform when the file cannot
            # possibly contain a return annotation that this cleanup removes.
            if not re.search(r"->\s*None\b", src):
                continue
            skip = before.get(py_file) or before.get(py_file.resolve()) or set()
            file_strip_only: set[tuple[str, str]] | None = None
            if strip_only is not None:
                file_strip_only = (
                    strip_only.get(py_file) or strip_only.get(py_file.resolve()) or set()
                )
                if not file_strip_only and not re.search(r"@(?:typing\.)?overload\b", src):
                    continue
            module = cst.parse_module(src)
            new_module = module.visit(_StubNoneReturnStripper(
                skip=skip,
                strip_only=file_strip_only,
            ))
            new_src = new_module.code
            if new_src != src:
                py_file.write_text(new_src, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed


# TODO: pyrefly가 수정되면 아래 목록에서 해당 항목 삭제
# pyrefly가 내부 `ret = None` 초기화를 return type에 포함시켜 잘못 추론하는 케이스 하드코딩
_PYREFLY_BUG_STRIP: dict[str, set[str]] = {
    # urllib3: _ssl_io_loop 내 `ret = None` 초기화로 인해 return에 None이 오염됨
    # pyrefly fixed → remove entry
    "urllib3/src/urllib3/util/ssltransport.py": {"_wrap_ssl_read"},
}


def strip_overload_none_pollution(
    proj_root: Path,
    protected_funcs: dict[Path, set[tuple[str, str]]] | None = None,
    files: Iterable[Path] | None = None,
) -> int:
    """overload implementation 유래로 오염된 wrapper return annotation 제거.

    overload implementation의 실제 return type을 안정적으로 해석하지 못한 상태에서
    그 함수를 그대로 return하는 wrapper에 annotation을 남기면 downstream으로 오염된다.
    같은 파일 안에서 overload 이름 또는 이미 오염된 wrapper를 그대로 return하는 함수의
    return annotation은 통째로 삭제한다.
    """
    protected_funcs = protected_funcs or {}
    changed_files = 0

    def _called_name(expr: cst.BaseExpression) -> str | None:
        if not isinstance(expr, cst.Call):
            return None
        func = expr.func
        if isinstance(func, cst.Name):
            return func.value
        if isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name):
            return func.attr.value
        return None

    class _ReturnCallCollector(cst.CSTVisitor):
        def __init__(self) -> None:
            self.calls: dict[tuple[str, str], set[str]] = {}
            self.explicit_none_return: set[tuple[str, str]] = set()
            self._class_stack: list[str] = []
            self._func_stack: list[tuple[str, str]] = []

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            self._class_stack.append(node.name.value)
            return True

        def leave_ClassDef(self, node: cst.ClassDef) -> None:
            self._class_stack.pop()

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            cls = self._class_stack[-1] if self._class_stack else ""
            self._func_stack.append((cls, node.name.value))
            return True

        def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
            self._func_stack.pop()

        def visit_Return(self, node: cst.Return) -> bool:
            if not self._func_stack:
                return False
            current = self._func_stack[-1]
            if node.value is None:
                self.explicit_none_return.add(current)
                return False
            if isinstance(node.value, cst.Name) and node.value.value == "None":
                self.explicit_none_return.add(current)
                return False
            callee = _called_name(node.value)
            if callee:
                self.calls.setdefault(current, set()).add(callee)
            return False

    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)
        except Exception:
            continue

        file_protected = (
            protected_funcs.get(py_file)
            or protected_funcs.get(py_file.resolve())
            or set()
        )

        overload_collector = _OverloadNameCollector()
        module.visit(overload_collector)
        if not overload_collector.names:
            continue

        return_calls = _ReturnCallCollector()
        module.visit(return_calls)

        effective_nullable = overload_collector.nullable_names - overload_collector.typevar_impl_names
        polluted: set[tuple[str, str]] = set(
            overload_collector.names - effective_nullable
        )
        while True:
            added = False
            polluted_names = {name for key, name in polluted if key not in file_protected}
            for func_key, callees in return_calls.calls.items():
                if (
                    func_key in polluted
                    or func_key in file_protected
                    or func_key in return_calls.explicit_none_return
                ):
                    continue
                if callees & polluted_names:
                    polluted.add(func_key)
                    added = True
            if not added:
                break

        if not polluted or polluted <= overload_collector.names:
            continue

        class _NonePollutionStripper(cst.CSTTransformer):
            def __init__(self) -> None:
                self.changed = False
                self._class_stack: list[str] = []

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                self._class_stack.append(node.name.value)
                return True

            def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
                self._class_stack.pop()
                return updated

            def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
                if updated.returns is None:
                    return updated
                cls = self._class_stack[-1] if self._class_stack else ""
                key = (cls, updated.name.value)
                if (
                    key not in polluted
                    or key in overload_collector.names
                    or key in file_protected
                ):
                    return updated
                self.changed = True
                return updated.with_changes(returns=None)

        stripper = _NonePollutionStripper()
        try:
            new_module = module.visit(stripper)
            if stripper.changed:
                py_file.write_text(new_module.code, encoding="utf-8")
                changed_files += 1
        except Exception:
            continue

    return changed_files


def strip_known_pyrefly_bugs(proj_root: Path) -> int:
    """pyrefly 버그로 인해 잘못 달린 return annotation을 하드코딩으로 제거."""
    import libcst as cst

    src_root = guess_src_root(proj_root)
    changed = 0

    for rel_path, func_names in _PYREFLY_BUG_STRIP.items():
        py_file = proj_root / rel_path
        if not py_file.exists():
            py_file = src_root / rel_path.split("/", 1)[-1] if "/" in rel_path else src_root / rel_path
        if not py_file.exists():
            # proj_root 기준으로 재시도
            candidates = list(proj_root.rglob(rel_path.split("/")[-1]))
            py_file = next((f for f in candidates if str(f).endswith(rel_path.replace("/", str(py_file.parent.parent)[-1]))), None) or py_file
        if not py_file.exists():
            continue

        try:
            src = py_file.read_text(encoding="utf-8")
            tree = cst.parse_module(src)
        except Exception:
            continue

        class _StripReturns(cst.CSTTransformer):
            def __init__(self) -> None:
                self.changed = 0

            def leave_FunctionDef(self, original_node, updated_node):
                if original_node.name.value in func_names and updated_node.returns is not None:
                    self.changed += 1
                    return updated_node.with_changes(returns=None)
                return updated_node

        transformer = _StripReturns()
        try:
            new_tree = tree.visit(transformer)
            if transformer.changed:
                py_file.write_text(new_tree.code, encoding="utf-8")
                changed += transformer.changed
        except Exception:
            pass

    return changed


def strip_bad_sum_returns(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """pyrefly가 sum(iterable, non_int_start) 패턴에서 잘못 추론한 -> int return annotation 제거.

    sum의 generic overload(_Addable)를 파라미터 미표기 상황에서 pyrefly가 -> int로 떨어뜨리는
    케이스를 제거. sum(x, y) 형태에서 y가 정수 리터럴이 아니면 -> int를 신뢰하지 않음.
    """
    import ast as _ast

    def _direct_returns(body) -> list[_ast.Return]:
        """함수 body의 직접 return문만 수집 (중첩 함수/클래스 안은 제외)."""
        result: list[_ast.Return] = []
        for node in body:
            if isinstance(node, _ast.Return):
                result.append(node)
            elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                pass  # 중첩 함수/클래스 안은 내려가지 않음
            else:
                for child in _ast.walk(node):
                    if isinstance(child, _ast.Return):
                        result.append(child)
                    # walk는 nested function 경계를 구분하지 않으므로
                    # 직접 자식 statement 순회로 제한
        return result

    def _iter_direct_stmts(stmts):
        """statement 리스트에서 중첩 함수/클래스를 제외하고 return 수집."""
        for stmt in stmts:
            if isinstance(stmt, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                continue
            if isinstance(stmt, _ast.Return):
                yield stmt
            # if/for/with/try 등 compound statement의 하위 body를 재귀 탐색
            for child_field in ("body", "orelse", "handlers", "finalbody", "finalbody"):
                sub = getattr(stmt, child_field, None)
                if isinstance(sub, list):
                    yield from _iter_direct_stmts(sub)
            if hasattr(stmt, "handlers"):
                for h in stmt.handlers:
                    yield from _iter_direct_stmts(h.body)
            if hasattr(stmt, "finalbody"):
                yield from _iter_direct_stmts(stmt.finalbody)

    def _has_bad_sum_return(func_node: _ast.FunctionDef | _ast.AsyncFunctionDef) -> bool:
        """함수 직접 return sum(x, y) 패턴에서 y가 비-정수이면 True.
        중첩 함수/클래스 내부는 검사하지 않음."""
        for ret in _iter_direct_stmts(func_node.body):
            val = ret.value
            if not (isinstance(val, _ast.Call)
                    and isinstance(val.func, _ast.Name)
                    and val.func.id == "sum"):
                continue
            if len(val.args) >= 2:
                start = val.args[1]
                if not isinstance(start, _ast.Constant) or not isinstance(start.value, int):
                    return True
        return False

    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            tree = _ast.parse(src)
        except Exception:
            continue

        # return annotation이 'int'이고 bad sum return인 함수 이름 수집
        bad_funcs: set[str] = set()
        for node in _ast.walk(tree):
            if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                continue
            ann = node.returns
            if ann is None:
                continue
            ann_str = _ast.unparse(ann)
            if ann_str != "int":
                continue
            if _has_bad_sum_return(node):
                bad_funcs.add(node.name)

        if not bad_funcs:
            continue

        # CST로 return annotation 제거
        try:
            module = cst.parse_module(src)
        except Exception:
            continue

        class _BadSumReturnStripper(cst.CSTTransformer):
            def __init__(self, targets: set[str]) -> None:
                self._targets = targets

            def leave_FunctionDef(
                self, original: cst.FunctionDef, updated: cst.FunctionDef
            ) -> cst.FunctionDef:
                if original.name.value in self._targets and updated.returns is not None:
                    return updated.with_changes(returns=None, whitespace_before_params=updated.whitespace_before_params)
                return updated

            leave_AsyncFunctionDef = leave_FunctionDef  # type: ignore[assignment]

        new_module = module.visit(_BadSumReturnStripper(bad_funcs))
        new_src = new_module.code
        if new_src != src:
            py_file.write_text(new_src, encoding="utf-8")
            changed += 1

    return changed


def _is_complex_pyrefly_return(type_str: str) -> bool:
    """pyrefly가 추론한 return type이 LLM에 맡겨야 할 만큼 복잡한지 판단.

    복잡한 케이스:
    - PEP 646 variadic tuple: *tuple[...] 원소 포함
    - Union/| 에서 tuple 멤버가 2개 이상 (tuple | tuple[str, str] 등)
    """
    s = type_str.strip()
    if "*tuple[" in s:
        return True
    # tuple[tuple[...], ...] — 외부 tuple의 직접 원소에 tuple이 있으면 복잡
    outer_tuple = re.match(r'^tuple\[(.+)\]$', s, re.DOTALL)
    if outer_tuple:
        inner = outer_tuple.group(1)
        elems: list[str] = []
        cur: list[str] = []
        depth = 0
        for ch in inner:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            if depth == 0 and ch == ",":
                elems.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            elems.append("".join(cur).strip())
        if any(e == "tuple" or e.startswith("tuple[") for e in elems):
            return True
        # Fixed-length tuple shapes beyond small pairs tend to encode
        # structural records/aliases (for example PatchesT) poorly. Pure
        # None-like sentinel slots do not add structural complexity.
        count_elems = [
            e for e in elems
            if e.strip() not in {"None", "NoneType", "type(None)", "types.NoneType"}
        ]
        if len(count_elems) >= 3 and "..." not in elems:
            return True
    # top-level union 분리
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if depth == 0 and ch == "|":
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    # Union[A, B, ...] 형태 분해
    union_re = re.compile(r'^(?:Union|typing\.Union)\[(.+)\]$', re.DOTALL)
    m = union_re.match(s)
    if m:
        inner = m.group(1)
        parts = []
        cur = []
        depth = 0
        for ch in inner:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            if depth == 0 and ch == ",":
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
    # tuple 멤버가 2개 이상이면 복잡
    tuple_count = sum(
        1 for p in parts
        if p == "tuple" or p.startswith("tuple[")
    )
    return tuple_count >= 2


def strip_complex_return_types(
    proj_root: Path,
    before: dict[Path, set[tuple[str, str]]] | None = None,
    protected_funcs: dict[Path, set[str]] | None = None,
    files: Iterable[Path] | None = None,
) -> int:
    """pyrefly가 추론한 지나치게 복잡한 return annotation 제거.

    before: pyrefly 실행 전 stub snapshot (있으면 기존 stub annotation은 건드리지 않음).
    protected_funcs: pyrefly 실행 전 전체 함수 snapshot (있으면 이미 annotation된 함수 보호).
    반환: 제거한 함수 수.
    """
    changed = 0
    _EMPTY = cst.Module([])

    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            tree = _ast_mod.parse(src)
        except Exception:
            continue

        protected: set[str] = set()
        if before is not None:
            for func_name, ann in before.get(py_file.resolve(), set()):
                protected.add(func_name)
        if protected_funcs is not None:
            protected |= protected_funcs.get(py_file.resolve(), set())

        bad_funcs: set[str] = set()
        for node in _ast_mod.walk(tree):
            if not isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)):
                continue
            if node.name in protected:
                continue
            if node.returns is None:
                continue
            try:
                ann_str = _ast_mod.unparse(node.returns)
            except Exception:
                continue
            if _is_complex_pyrefly_return(ann_str):
                bad_funcs.add(node.name)

        if not bad_funcs:
            continue

        try:
            module = cst.parse_module(src)
        except Exception:
            continue

        class _ComplexReturnStripper(cst.CSTTransformer):
            def __init__(self, targets: set[str]) -> None:
                self._targets = targets

            def leave_FunctionDef(
                self, original: cst.FunctionDef, updated: cst.FunctionDef
            ) -> cst.FunctionDef:
                if original.name.value in self._targets and updated.returns is not None:
                    ann = _EMPTY.code_for_node(updated.returns.annotation)
                    if _is_complex_pyrefly_return(ann):
                        print(f"    [complex-return] stripped {original.name.value}: {ann}")
                        return updated.with_changes(returns=None,
                            whitespace_before_params=updated.whitespace_before_params)
                return updated

            leave_AsyncFunctionDef = leave_FunctionDef  # type: ignore[assignment]

        new_src = module.visit(_ComplexReturnStripper(bad_funcs)).code
        if new_src != src:
            py_file.write_text(new_src, encoding="utf-8")
            changed += 1

    return changed



def _contains_self_type(type_str: str) -> bool:
    pattern = r'(^|[\s\[\(,|])(?:typing\.|typing_extensions\.)?Self($|[\s\]\),|])'
    return bool(re.search(pattern, type_str))


def _is_self_type_part(type_part: str) -> bool:
    return type_part.strip() in {"Self", "typing.Self", "typing_extensions.Self"}


def _bare_type_name(type_part: str) -> str:
    return type_part.split("[", 1)[0].strip().strip('"\'').rsplit(".", 1)[-1]


def _split_union_for_self(type_str: str) -> list[str]:
    s = type_str.strip().strip('"\'')
    if not s:
        return []
    m = re.match(r'^(?:Union|typing\.Union)\[(.+)\]$', s, re.DOTALL)
    if m:
        return _split_top_level_commas(m.group(1))
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "|" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _file_class_base_names(module: cst.Module) -> dict[str, set[str]]:
    class _Collector(cst.CSTVisitor):
        def __init__(self) -> None:
            self.bases: dict[str, set[str]] = {}

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            bases = {node.name.value}
            for base in node.bases:
                raw = _CST_CODEGEN_MODULE.code_for_node(base.value).strip()
                bases.add(_bare_type_name(raw))
            self.bases[node.name.value] = bases
            return False

    collector = _Collector()
    module.visit(collector)

    changed = True
    while changed:
        changed = False
        for cls, bases in list(collector.bases.items()):
            expanded = set(bases)
            for base in list(bases):
                expanded.update(collector.bases.get(base, set()))
            if expanded != bases:
                collector.bases[cls] = expanded
                changed = True
    return collector.bases


def _simplify_self_union_for_class(type_str: str, class_names: set[str]) -> str:
    parts = _split_union_for_self(type_str)
    if len(parts) <= 1 or not any(_is_self_type_part(p) for p in parts):
        return type_str
    non_self = [p for p in parts if not _is_self_type_part(p)]
    if any(_bare_type_name(p) in class_names for p in non_self):
        return " | ".join(dict.fromkeys(non_self))
    return type_str


def simplify_self_union_return_types(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """Simplify return unions where ``Self`` is absorbed by the enclosing class/base.

    ``Self`` alone is preserved. ``Style | Self`` inside ``Style`` (or a subclass
    of ``Style`` in the same file) becomes ``Style``.
    """
    changed = 0
    _EMPTY = cst.Module([])

    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)
        except Exception:
            continue

        class_bases = _file_class_base_names(module)

        class _SelfUnionReturnSimplifier(cst.CSTTransformer):
            def __init__(self) -> None:
                self.changed = False
                self._class_stack: list[str] = []

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                self._class_stack.append(node.name.value)
                return True

            def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
                self._class_stack.pop()
                return updated

            def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
                if updated.returns is None or not self._class_stack:
                    return updated
                raw = _EMPTY.code_for_node(updated.returns.annotation).strip()
                if not _contains_self_type(raw):
                    return updated
                cls = self._class_stack[-1]
                simplified = _simplify_self_union_for_class(raw, class_bases.get(cls, {cls}))
                if simplified == raw:
                    return updated
                self.changed = True
                return updated.with_changes(
                    returns=cst.Annotation(annotation=cst.parse_expression(simplified)),
                )

            leave_AsyncFunctionDef = leave_FunctionDef  # type: ignore[assignment]

        transformer = _SelfUnionReturnSimplifier()
        try:
            new_module = module.visit(transformer)
        except Exception:
            continue
        if transformer.changed:
            py_file.write_text(new_module.code, encoding="utf-8")
            changed += 1

    return changed

def _build_private_to_public_map(src: str) -> dict[str, str]:
    """파일 소스에서 `PublicName = Module._PrivateName` 패턴 수집.

    예) COORD = wintypes._COORD  →  {'_COORD': 'COORD'}
    return annotation의 private name을 public alias로 치환할 때 사용.
    """
    result: dict[str, str] = {}
    try:
        import ast as _ast
        tree = _ast.parse(src)
        for node in tree.body:
            if not isinstance(node, _ast.Assign):
                continue
            if len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, _ast.Name):
                continue
            public_name = target.id
            if public_name.startswith("_"):
                continue  # public alias여야 함
            # 오른쪽: Module._PrivateName 또는 _PrivateName
            val = node.value
            private_name: str | None = None
            if isinstance(val, _ast.Attribute) and val.attr.startswith("_"):
                private_name = val.attr
            elif isinstance(val, _ast.Name) and val.id.startswith("_"):
                private_name = val.id
            if private_name:
                result[private_name] = public_name
    except Exception:
        pass
    return result


class _PrivateReturnTypeReplacer(cst.CSTTransformer):
    """return annotation의 private name(_로 시작)을 파일 내 public alias로 치환."""

    def __init__(self, private_to_public: dict[str, str]) -> None:
        self._map = private_to_public

    def leave_Annotation(
        self, original: cst.Annotation, updated: cst.Annotation
    ) -> cst.Annotation:
        if not self._map:
            return updated
        ann = updated.annotation
        new_ann = self._replace_in_expr(ann)
        if new_ann is ann:
            return updated
        return updated.with_changes(annotation=new_ann)

    def _replace_in_expr(self, node: cst.BaseExpression) -> cst.BaseExpression:
        if isinstance(node, cst.Name) and node.value in self._map:
            return node.with_changes(value=self._map[node.value])
        return node


class _InvalidRuntimeAnnotationStripper(cst.CSTTransformer):
    def __init__(self) -> None:
        self.changed = False

    def _is_invalid(self, ann: cst.Annotation | None) -> bool:
        if ann is None:
            return False
        raw = _CST_CODEGEN_MODULE.code_for_node(ann.annotation).strip()
        return _is_invalid_runtime_annotation_type(raw)

    def leave_Param(self, original: cst.Param, updated: cst.Param) -> cst.Param:
        if self._is_invalid(updated.annotation):
            self.changed = True
            return updated.with_changes(annotation=None)
        return updated

    def leave_FunctionDef(
        self, original: cst.FunctionDef, updated: cst.FunctionDef
    ) -> cst.FunctionDef:
        if self._is_invalid(updated.returns):
            self.changed = True
            return updated.with_changes(returns=None)
        return updated

    leave_AsyncFunctionDef = leave_FunctionDef  # type: ignore[assignment]


def strip_invalid_runtime_annotation_types(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """Remove invalid annotations such as self.QueueCls / cls.T."""
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            if "self." not in src and "cls." not in src:
                continue
            module = cst.parse_module(src)
            stripper = _InvalidRuntimeAnnotationStripper()
            new_module = module.visit(stripper)
            if stripper.changed and new_module.code != src:
                py_file.write_text(new_module.code, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed


_INVALID_PROCESSED_IMPORT_RE = re.compile(
    r"^from\s+\S*(?:processed_typybench|cerebras-gpt)[\w.-]*\S*\s+import\s+.+$"
)


def strip_invalid_processed_root_imports(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """Remove pyrefly-added imports whose module path includes run directory names.

    pyrefly can occasionally materialize a source path as an import, e.g.
    ``from cerebras.processed_typybench_direct_llm_cerebras-gpt_run1...``.
    The run id contains ``-``, so the file becomes unparsable.  These imports are
    redundant when the project already has the local relative import, and unsafe
    otherwise, so drop them before later CST passes parse the file.
    """
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
        except Exception:
            continue
        if "processed_typybench" not in src and "cerebras-gpt" not in src:
            continue
        lines = src.splitlines(keepends=True)
        new_lines = [line for line in lines if not _INVALID_PROCESSED_IMPORT_RE.match(line.strip())]
        if len(new_lines) != len(lines):
            py_file.write_text("".join(new_lines), encoding="utf-8")
            changed += 1
    return changed


class _StaticExcludedParamAnnotationStripper(cst.CSTTransformer):
    def __init__(self, protected_funcs: set[tuple[str, str]] | None = None) -> None:
        self.changed = False
        self._protected_funcs = protected_funcs or set()
        self._class_stack: list[str] = []
        self._func_stack: list[bool] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        cls = self._class_stack[-1] if self._class_stack else ""
        self._func_stack.append((cls, node.name.value) in self._protected_funcs)
        return True

    def leave_FunctionDef(
        self, original: cst.FunctionDef, updated: cst.FunctionDef
    ) -> cst.FunctionDef:
        if self._func_stack:
            self._func_stack.pop()
        return updated

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]
    leave_AsyncFunctionDef = leave_FunctionDef  # type: ignore[assignment]

    def leave_Param(self, original: cst.Param, updated: cst.Param) -> cst.Param:
        if self._func_stack and self._func_stack[-1]:
            return updated
        if (
            updated.annotation is not None
            and _is_static_excluded_param_name(updated.name.value)
        ):
            self.changed = True
            return updated.with_changes(annotation=None)
        return updated


def strip_static_excluded_param_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
    protected_funcs: dict[Path, set[tuple[str, str]]] | None = None,
) -> int:
    """Remove static-risky parameter annotations configured by name.

    ``protected_funcs`` are functions annotated by the LLM; those annotations
    should survive pyrefly/static cleanup.
    """
    changed = 0
    protected_funcs = protected_funcs or {}
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            if "node" not in src:
                continue
            module = cst.parse_module(src)
            protected = (
                protected_funcs.get(py_file)
                or protected_funcs.get(py_file.resolve())
                or set()
            )
            stripper = _StaticExcludedParamAnnotationStripper(protected)
            new_module = module.visit(stripper)
            if stripper.changed and new_module.code != src:
                py_file.write_text(new_module.code, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed


def replace_private_return_types(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """return annotation의 private name을 파일 내 public alias로 치환.

    예) `-> _COORD` + `COORD = wintypes._COORD`  →  `-> COORD`
    """
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            priv_map = _build_private_to_public_map(src)
            if not priv_map:
                continue
            module = cst.parse_module(src)
            new_module = module.visit(_PrivateReturnTypeReplacer(priv_map))
            new_src = new_module.code
            if new_src != src:
                py_file.write_text(new_src, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    part = "".join(cur).strip()
    if part:
        parts.append(part)
    return parts


def _dict_value_type(type_str: str) -> str | None:
    s = type_str.strip()
    m = re.match(r"^(?:dict|Dict|typing\.Dict)\[(.+)\]$", s)
    if not m:
        return None
    args = _split_top_level_commas(m.group(1))
    if len(args) != 2:
        return None
    value_t = args[1].strip()
    return value_t if value_t and value_t != "int" else None


class _MaxDictValueReturnAliasRewriter(cst.CSTTransformer):
    """Recover alias returns like `Priority = int` from dict value annotations.

    pyrefly often renders `return max(v for ..., v in self.d.items())` as `-> int`.
    If the class body says `d: dict[..., Priority]`, keeping `Priority` is the
    more faithful source-level annotation.
    """

    def __init__(self) -> None:
        self._class_stack: list[dict[str, str]] = []
        self._int_aliases: set[str] = set()
        self._return_aliases_by_func_name: dict[str, set[str]] = {}
        self._constant_aliases: dict[str, str] = {}
        self.changed = False

    def visit_Module(self, node: cst.Module) -> bool | None:
        pending_constants: list[str] = []
        for stmt in node.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                target: cst.BaseAssignTargetExpression | None = None
                value: cst.BaseExpression | None = None
                if isinstance(small, cst.Assign) and len(small.targets) == 1:
                    target = small.targets[0].target
                    value = small.value
                elif isinstance(small, cst.AnnAssign):
                    target = small.target
                    value = small.value
                if not isinstance(target, cst.Name):
                    continue
                if isinstance(value, cst.Name) and value.value == "int":
                    self._int_aliases.add(target.value)
                elif isinstance(value, (cst.Integer, cst.Dict)):
                    pending_constants.append(target.value)
        for name in pending_constants:
            alias = self._alias_from_constant_name(name)
            if alias:
                self._constant_aliases[name] = alias
        return True

    def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
        attrs: dict[str, str] = {}
        for stmt in node.body.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if not isinstance(small, cst.AnnAssign):
                    continue
                if not isinstance(small.target, cst.Name):
                    continue
                value_type = _dict_value_type(_CST_CODEGEN_MODULE.code_for_node(small.annotation.annotation))
                if value_type:
                    attrs[small.target.value] = value_type
        self._class_stack.append(attrs)
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
        # Nested functions should not see the surrounding method's class context.
        return True

    def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
        if updated.returns is None:
            return updated
        ret = _CST_CODEGEN_MODULE.code_for_node(updated.returns.annotation).strip()
        if ret != "int":
            if ret in self._int_aliases:
                self._return_aliases_by_func_name.setdefault(original.name.value, set()).add(ret)
            return updated
        attrs = self._class_stack[-1] if self._class_stack else {}
        inferred = self._return_alias_from_body(original.body, attrs)
        if not inferred:
            return updated
        try:
            annot = cst.Annotation(annotation=cst.parse_expression(inferred))
        except Exception:
            return updated
        self._return_aliases_by_func_name.setdefault(original.name.value, set()).add(inferred)
        self.changed = True
        return updated.with_changes(returns=annot)

    def _return_alias_from_body(self, body: cst.BaseSuite, attrs: dict[str, str]) -> str | None:
        returns: list[str | None] = []

        class _Collector(cst.CSTVisitor):
            def __init__(self, outer: "_MaxDictValueReturnAliasRewriter") -> None:
                self.outer = outer
                self.depth = 0

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
                self.depth += 1
                return self.depth == 1

            def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
                self.depth -= 1

            def visit_Return(self, node: cst.Return) -> bool | None:
                if self.depth > 1:
                    return False
                returns.append(self.outer._return_value_alias_or_int(node.value, attrs))
                return False

        body.visit(_Collector(self))
        if not returns or any(r is None for r in returns):
            return None
        aliases = [r for r in returns if r != "int"]
        if not aliases:
            return None
        unique = list(dict.fromkeys(aliases))
        return unique[0] if len(unique) == 1 else None

    def _return_value_alias_or_int(self, expr: cst.BaseExpression | None, attrs: dict[str, str]) -> str | None:
        if expr is None:
            return None
        if isinstance(expr, cst.Integer):
            return "int"
        alias = self._constant_return_alias(expr)
        if alias:
            return alias
        alias = self._max_dict_value_alias(expr, attrs)
        if alias:
            return alias
        return self._call_return_alias(expr)

    def _alias_from_constant_name(self, name: str) -> str | None:
        normalized = name.upper()
        variants = {normalized}
        if normalized.endswith("IES"):
            variants.add(normalized[:-3] + "Y")
        elif normalized.endswith("S"):
            variants.add(normalized[:-1])
        for alias in sorted(self._int_aliases, key=len, reverse=True):
            suffix = alias.upper()
            if any(v == suffix or v.endswith("_" + suffix) for v in variants):
                return alias
        return None

    def _constant_return_alias(self, expr: cst.BaseExpression) -> str | None:
        if isinstance(expr, cst.Name):
            return self._constant_aliases.get(expr.value)
        if isinstance(expr, cst.Subscript) and isinstance(expr.value, cst.Name):
            return self._constant_aliases.get(expr.value.value)
        return None

    def _call_return_alias(self, expr: cst.BaseExpression) -> str | None:
        if not isinstance(expr, cst.Call):
            return None
        func = expr.func
        name: str | None = None
        if isinstance(func, cst.Name):
            name = func.value
        elif isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name):
            name = func.attr.value
        if not name:
            return None
        aliases = self._return_aliases_by_func_name.get(name)
        if not aliases or len(aliases) != 1:
            return None
        return next(iter(aliases))

    def _max_dict_value_alias(self, expr: cst.BaseExpression | None, attrs: dict[str, str]) -> str | None:
        if not isinstance(expr, cst.Call):
            return None
        if not isinstance(expr.func, cst.Name) or expr.func.value != "max":
            return None
        if not expr.args:
            return None
        arg = expr.args[0].value
        direct = self._self_dict_values_alias(arg, attrs)
        if direct:
            return direct
        if not isinstance(arg, cst.GeneratorExp):
            return None
        elt = arg.elt
        if not isinstance(elt, cst.Name):
            return None
        for_in = arg.for_in
        target = for_in.target
        iter_expr = for_in.iter
        if isinstance(target, cst.Name):
            if target.value == elt.value:
                return self._self_dict_values_alias(iter_expr, attrs)
            return None
        if not isinstance(target, cst.Tuple) or len(target.elements) != 2:
            return None
        value_target = target.elements[1].value
        if not isinstance(value_target, cst.Name) or value_target.value != elt.value:
            return None
        return self._self_dict_items_alias(iter_expr, attrs)

    def _self_dict_values_alias(self, expr: cst.BaseExpression, attrs: dict[str, str]) -> str | None:
        if not isinstance(expr, cst.Call):
            return None
        func = expr.func
        if not (isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name)):
            return None
        if func.attr.value != "values":
            return None
        obj = func.value
        if not (isinstance(obj, cst.Attribute)
                and isinstance(obj.value, cst.Name)
                and obj.value.value == "self"
                and isinstance(obj.attr, cst.Name)):
            return None
        return attrs.get(obj.attr.value)

    def _self_dict_items_alias(self, expr: cst.BaseExpression, attrs: dict[str, str]) -> str | None:
        if not isinstance(expr, cst.Call):
            return None
        func = expr.func
        if not (isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name)):
            return None
        if func.attr.value != "items":
            return None
        obj = func.value
        if not (isinstance(obj, cst.Attribute)
                and isinstance(obj.value, cst.Name)
                and obj.value.value == "self"
                and isinstance(obj.attr, cst.Name)):
            return None
        return attrs.get(obj.attr.value)


def restore_max_dict_value_alias_returns(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    """Replace pyrefly `-> int` with dict value alias for max(self.attr.items())."""
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
            module = cst.parse_module(src)
            rewriter = _MaxDictValueReturnAliasRewriter()
            new_module = module.visit(rewriter)
            if rewriter.changed:
                py_file.write_text(new_module.code, encoding="utf-8")
                changed += 1
        except Exception:
            pass
    return changed



# ---------------------------------------------------------------------------
# Literal default alias promotion
# ---------------------------------------------------------------------------


def _expr_code(expr: cst.CSTNode) -> str:
    return cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=expr)])]).code.strip()


def _dotted_cst_name(node: cst.CSTNode | None) -> str:
    if node is None:
        return ""
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        left = _dotted_cst_name(node.value)
        return f"{left}.{node.attr.value}" if left else node.attr.value
    return ""


def _resolve_import_module_file(current_file: Path, module_name: str, relative_dots: int) -> Path | None:
    parts = [p for p in module_name.split(".") if p]
    if relative_dots:
        base = current_file.parent
        for _ in range(max(0, relative_dots - 1)):
            base = base.parent
        candidate = base.joinpath(*parts).with_suffix(".py") if parts else base / "__init__.py"
        if candidate.exists():
            return candidate
        package_candidate = base.joinpath(*parts) / "__init__.py"
        return package_candidate if package_candidate.exists() else None

    for base in [current_file.parent, *current_file.parents]:
        candidate = base.joinpath(*parts).with_suffix(".py") if parts else base / "__init__.py"
        if candidate.exists():
            return candidate
        package_candidate = base.joinpath(*parts) / "__init__.py"
        if package_candidate.exists():
            return package_candidate
    return None


def _literal_values_from_ast(node: _ast_mod.AST) -> set[object] | None:
    if not isinstance(node, _ast_mod.Subscript):
        return None
    value = node.value
    is_literal = (
        isinstance(value, _ast_mod.Name) and value.id == "Literal"
    ) or (
        isinstance(value, _ast_mod.Attribute) and value.attr == "Literal"
    )
    if not is_literal:
        return None
    slice_node = node.slice
    elts = slice_node.elts if isinstance(slice_node, _ast_mod.Tuple) else [slice_node]
    values: set[object] = set()
    for elt in elts:
        if isinstance(elt, _ast_mod.Constant) and isinstance(elt.value, (str, int, bool)):
            values.add(elt.value)
    return values or None


def _literal_alias_values_in_file(alias_file: Path, wanted: set[str]) -> dict[str, set[object]]:
    try:
        tree = _ast_mod.parse(alias_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    values: dict[str, set[object]] = {}
    for stmt in tree.body:
        target_name: str | None = None
        rhs: _ast_mod.AST | None = None
        if isinstance(stmt, _ast_mod.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, _ast_mod.Name):
                target_name = target.id
                rhs = stmt.value
        elif isinstance(stmt, _ast_mod.AnnAssign) and isinstance(stmt.target, _ast_mod.Name):
            target_name = stmt.target.id
            rhs = stmt.value
        if target_name not in wanted or rhs is None:
            continue
        literal_values = _literal_values_from_ast(rhs)
        if literal_values is not None:
            values[target_name] = literal_values
    return values


def _type_expr_parts_from_ast(node: _ast_mod.AST) -> set[str] | None:
    if isinstance(node, _ast_mod.BinOp) and isinstance(node.op, _ast_mod.BitOr):
        left = _type_expr_parts_from_ast(node.left)
        right = _type_expr_parts_from_ast(node.right)
        if left is None or right is None:
            return None
        return left | right
    if isinstance(node, _ast_mod.Subscript):
        value = node.value
        name = ""
        if isinstance(value, _ast_mod.Name):
            name = value.id
        elif isinstance(value, _ast_mod.Attribute):
            name = value.attr
        if name in {"Union", "Optional"}:
            slice_node = node.slice
            elts = slice_node.elts if isinstance(slice_node, _ast_mod.Tuple) else [slice_node]
            parts: set[str] = set()
            for elt in elts:
                sub = _type_expr_parts_from_ast(elt)
                if sub is None:
                    return None
                parts.update(sub)
            if name == "Optional":
                parts.add("None")
            return parts
    if isinstance(node, _ast_mod.Constant):
        if node.value is None:
            return {"None"}
        if isinstance(node.value, str):
            return {_strip_type_quotes(node.value).rsplit(".", 1)[-1]}
    try:
        return {_strip_type_quotes(_ast_mod.unparse(node)).rsplit(".", 1)[-1]}
    except Exception:
        return None


def _alias_type_parts_in_file(alias_file: Path, wanted: set[str]) -> dict[str, set[str]]:
    try:
        tree = _ast_mod.parse(alias_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    values: dict[str, set[str]] = {}
    for stmt in tree.body:
        target_name: str | None = None
        rhs: _ast_mod.AST | None = None
        if isinstance(stmt, _ast_mod.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, _ast_mod.Name):
                target_name = target.id
                rhs = stmt.value
        elif isinstance(stmt, _ast_mod.AnnAssign) and isinstance(stmt.target, _ast_mod.Name):
            target_name = stmt.target.id
            rhs = stmt.value
        if target_name not in wanted or rhs is None:
            continue
        parts = _type_expr_parts_from_ast(rhs)
        if parts is not None and len(parts) > 1:
            values[target_name] = parts
    return values


class _ImportedAliasCoverageCollector(cst.CSTVisitor):
    def __init__(self, current_file: Path) -> None:
        self.current_file = current_file
        self.alias_parts: dict[str, set[str]] = {}

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if isinstance(node.names, cst.ImportStar):
            return
        imported: set[str] = set()
        local_to_imported: dict[str, str] = {}
        for alias in node.names:
            name = _dotted_cst_name(alias.name)
            if not name:
                continue
            imported_name = name.rsplit(".", 1)[-1]
            local_name = alias.asname.name.value if alias.asname is not None else imported_name
            imported.add(imported_name)
            local_to_imported[local_name] = imported_name
        if not imported:
            return
        relative_dots = len(node.relative or ())
        module_name = _dotted_cst_name(node.module)
        module_file = _resolve_import_module_file(self.current_file, module_name, relative_dots)
        if module_file is None:
            return
        imported_parts = _alias_type_parts_in_file(module_file, imported)
        for local_name, imported_name in local_to_imported.items():
            parts = imported_parts.get(imported_name)
            if parts is not None:
                self.alias_parts[local_name] = parts


def _static_annotation_covers_type(current_type: str, new_type: str, file_path: Path) -> bool:
    if current_type == new_type:
        return True
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        collector = _ImportedAliasCoverageCollector(file_path)
        module.visit(collector)
    except Exception:
        collector = None
    alias_parts = collector.alias_parts if collector is not None else {}

    def _canon(part: str) -> str:
        return _strip_type_quotes(part).strip().rsplit(".", 1)[-1]

    current_parts = [_canon(p) for p in _parse_union_parts(current_type)]
    new_parts = [_canon(p) for p in _parse_union_parts(new_type)]
    if not current_parts or not new_parts:
        return False

    def _part_covers(cur: str, new: str) -> bool:
        if cur == new:
            return True
        parts = alias_parts.get(cur)
        if parts is not None and new in {_canon(p) for p in parts}:
            return True
        return False

    return all(any(_part_covers(cur, new) for cur in current_parts) for new in new_parts)


def _drop_static_params_covered_by_existing(
    file_path: Path,
    current_params: dict[str, str],
    new_params: dict[str, str],
) -> dict[str, str]:
    if not current_params or not new_params:
        return new_params
    return {
        param: typ
        for param, typ in new_params.items()
        if not (
            param in current_params
            and _static_annotation_covers_type(current_params[param], typ, file_path)
        )
    }


class _ImportedLiteralAliasCollector(cst.CSTVisitor):
    def __init__(self, current_file: Path) -> None:
        self.current_file = current_file
        self.alias_values: dict[str, set[object]] = {}

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if isinstance(node.names, cst.ImportStar):
            return
        imported: set[str] = set()
        for alias in node.names:
            name = _dotted_cst_name(alias.name)
            if name:
                imported.add(name.rsplit(".", 1)[-1])
        if not imported:
            return
        relative_dots = len(node.relative or ())
        module_name = _dotted_cst_name(node.module)
        module_file = _resolve_import_module_file(self.current_file, module_name, relative_dots)
        if module_file is None:
            return
        self.alias_values.update(_literal_alias_values_in_file(module_file, imported))


def _literal_alias_matches_param_name(alias_name: str, param_name: str) -> bool:
    alias = alias_name.rsplit(".", 1)[-1].lower()
    param = param_name.lower()
    for suffix in ("method", "type", "kind", "mode"):
        if alias.endswith(suffix):
            alias = alias[: -len(suffix)]
            break
    return alias == param or alias.endswith(param) or param in alias.split("_")


def _string_literal_default(node: cst.BaseExpression | None) -> str | None:
    if not isinstance(node, cst.SimpleString):
        return None
    try:
        value = _ast_mod.literal_eval(node.value)
    except Exception:
        return None
    return value if isinstance(value, str) else None


def _is_bare_str_annotation(annotation: cst.Annotation | None) -> bool:
    if annotation is None:
        return False
    code = _expr_code(annotation.annotation)
    return code in {"str", "builtins.str"}


class _LiteralDefaultAliasPromoter(cst.CSTTransformer):
    def __init__(self, func_path: str, alias_values: dict[str, set[object]]) -> None:
        parts = func_path.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func = parts[-1]
        self.alias_values = alias_values
        self._class_stack: list[str] = []
        self._in_target = False
        self.promoted: dict[str, str] = {}

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original: cst.ClassDef, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if node.name.value != self._target_func:
            self._in_target = False
            return True
        self._in_target = (
            self._target_class is None
            or bool(self._class_stack and self._class_stack[-1] == self._target_class)
        )
        return True

    def leave_FunctionDef(self, original: cst.FunctionDef, updated: cst.FunctionDef) -> cst.FunctionDef:
        self._in_target = False
        return updated

    def leave_Param(self, original: cst.Param, updated: cst.Param) -> cst.Param:
        if not self._in_target or not _is_bare_str_annotation(updated.annotation):
            return updated
        default_value = _string_literal_default(updated.default)
        if default_value is None:
            return updated
        matches = [
            alias for alias, values in self.alias_values.items()
            if default_value in values
        ]
        matches = list(dict.fromkeys(matches))
        if len(matches) > 1:
            named = [
                alias for alias in matches
                if _literal_alias_matches_param_name(alias, updated.name.value)
            ]
            matches = named if len(named) == 1 else matches
        if len(matches) != 1:
            return updated
        alias = matches[0]
        try:
            annotation = cst.Annotation(annotation=cst.parse_expression(alias))
        except cst.ParserSyntaxError:
            return updated
        self.promoted[updated.name.value] = alias
        return updated.with_changes(annotation=annotation)


def promote_literal_default_str_aliases_in_file(file_path: Path, func_name: str) -> dict[str, str]:
    """Promote `param: str = "x"` to an imported Literal alias when unique.

    This intentionally only rewrites existing bare `str` annotations. It is a
    narrow cleanup for LLM/static output such as Rich's `JustifyMethod` and
    `OverflowMethod` aliases.
    """
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        collector = _ImportedLiteralAliasCollector(file_path)
        module.visit(collector)
        if not collector.alias_values:
            return {}
        promoter = _LiteralDefaultAliasPromoter(func_name, collector.alias_values)
        new_module = module.visit(promoter)
        if not promoter.promoted or new_module.code == src:
            return {}
        file_path.write_text(new_module.code, encoding="utf-8")
        return promoter.promoted
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Backward inference → file 적용
# ---------------------------------------------------------------------------


class _ParamAnnotator(cst.CSTTransformer):
    """특정 함수의 unannotated 파라미터에 타입을 추가.

    func_path: "method" 또는 "ClassName.method" 형태.
               동명 메서드가 여러 클래스에 있을 때 올바른 클래스만 타겟.
    allow_overwrite: 정적 분석이 이전에 쓴 param 이름 집합.
    """

    def __init__(
        self,
        func_path: str,
        new_params: dict[str, str],
        allow_overwrite: set[str] | None = None,
    ) -> None:
        parts = func_path.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func: str = parts[-1]
        self.new_params = new_params
        self.allow_overwrite = allow_overwrite or set()
        self._class_stack: list[str] = []
        self._in_target = False
        self.written_params: set[str] = set()

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if node.name.value == self._target_func:
            if self._target_class is None:
                self._in_target = True
            else:
                self._in_target = bool(self._class_stack and self._class_stack[-1] == self._target_class)
        else:
            self._in_target = False
        return True

    def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
        self._in_target = False
        return updated

    def leave_Param(self, _, updated: cst.Param) -> cst.Param:
        if not self._in_target:
            return updated
        pname = updated.name.value
        if pname == "self" or pname not in self.new_params:
            return updated
        if updated.annotation is not None and pname not in self.allow_overwrite:
            return updated  # LLM/외부가 쓴 annotation은 건드리지 않음
        try:
            annot_node = cst.parse_expression(self.new_params[pname])
            # 기존 annotation과 동일하면 skip — allow_overwrite라도 같은 값이면 무한루프 방지
            if updated.annotation is not None:
                existing_code = cst.Module(body=[
                    cst.SimpleStatementLine(body=[cst.Expr(value=updated.annotation.annotation)])
                ]).code.strip()
                if _same_type_annotation(existing_code, self.new_params[pname]):
                    return updated
            self.written_params.add(pname)
            return updated.with_changes(
                annotation=cst.Annotation(annotation=annot_node)
            )
        except cst.ParserSyntaxError:
            return updated


class _ParamAnnotationRemover(cst.CSTTransformer):
    """특정 함수의 특정 파라미터에서 annotation을 제거.

    func_path: "method" 또는 "ClassName.method" 형태 (full path).
    """

    def __init__(self, func_path: str, param_names: set[str]) -> None:
        parts = func_path.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func: str = parts[-1]
        self.param_names = param_names
        self._class_stack: list[str] = []
        self._in_target = False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if node.name.value == self._target_func:
            if self._target_class is None:
                self._in_target = True
            else:
                self._in_target = bool(self._class_stack and self._class_stack[-1] == self._target_class)
        else:
            self._in_target = False
        return True

    def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
        self._in_target = False
        return updated

    def leave_Param(self, _, updated: cst.Param) -> cst.Param:
        if not self._in_target or updated.name.value not in self.param_names:
            return updated
        return updated.with_changes(annotation=None)


_PRIMITIVE_TYPES = frozenset({
    "None", "str", "int", "float", "bool", "bytes", "bytearray",
    "list", "dict", "set", "frozenset", "tuple", "type",
    "Any", "object",
})

_STATIC_EXCLUDED_PARAM_NAMES = frozenset({"node", "leaf"})


def _is_static_excluded_param_name(name: str) -> bool:
    return name in _STATIC_EXCLUDED_PARAM_NAMES


def _is_class_type_name(name: str) -> bool:
    """PascalCase이거나 모듈.PascalCase 형태인 이름을 class type으로 판단."""
    last = name.rsplit(".", 1)[-1]
    return last[0].isupper() if last else False

def _too_many_class_types(type_str: str, threshold: int = 3) -> bool:
    """Union 멤버 중 class type(PascalCase)이 threshold개 이상이면 True.
    전파 신뢰도가 낮은 넓은 Union을 걸러내기 위한 휴리스틱."""
    import re as _re
    stripped = type_str.strip()
    # Union[X, Y, Z] 또는 X | Y | Z 양쪽 형식 지원
    if stripped.startswith("Union[") and stripped.endswith("]"):
        stripped = stripped[6:-1]
    # | 와 , 로 분할, 브래킷 포함 부분(복합 타입)은 제외
    parts = _re.split(r"[|,]", stripped)
    class_count = sum(
        1 for raw in parts
        if (p := raw.strip()) and "[" not in p and "]" not in p
        and _is_class_type_name(p) and p not in _PRIMITIVE_TYPES
    )
    return class_count >= threshold


_DOTTED_NAME_RE = re.compile(r'\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b')
_NIT_RE = re.compile(r'\btypes\.NotImplementedType\b|\bNotImplementedType\b')
_CST_CODEGEN_MODULE = cst.Module([])


def _strip_not_implemented_type(type_str: str) -> str:
    """타입 문자열에서 NotImplementedType을 제거.

    LLM이 `return NotImplemented` 패턴을 보고 NotImplementedType을 union에 추가하는
    오판을 보정. 원본 typybench 데이터에는 NotImplementedType annotation이 없음.
    """
    if "NotImplementedType" not in type_str:
        return type_str

    def _clean_union_args(m: re.Match) -> str:
        args = [a.strip() for a in m.group(1).split(",")]
        filtered = [a for a in args if not _NIT_RE.fullmatch(a)]
        if not filtered:
            return "None"
        if len(filtered) == 1:
            return filtered[0]
        return "Union[" + ", ".join(filtered) + "]"

    result = re.sub(r"Union\[([^\[\]]*)\]", _clean_union_args, type_str)

    # PEP 604 (A | B) 형태
    if "NotImplementedType" in result:
        parts = [p.strip() for p in result.split("|")]
        filtered = [p for p in parts if not _NIT_RE.fullmatch(p)]
        result = " | ".join(filtered) if filtered else "None"

    return result.strip() or type_str



_IO_ANYSTR_PARTS: frozenset[str] = frozenset({"_io.BufferedReader", "_io.TextIOWrapper"})
_IO_BUFFERED_READER_NAMES: frozenset[str] = frozenset({"BufferedReader", "_io.BufferedReader", "io.BufferedReader"})
_IO_TEXT_WRAPPER_NAMES: frozenset[str] = frozenset({"TextIOWrapper", "_io.TextIOWrapper", "io.TextIOWrapper"})


def _io_type_base(type_part: str) -> str:
    return type_part.strip().split("[", 1)[0].strip()


def _split_pipe_union_top_level(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "|" and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    part = "".join(cur).strip()
    if part:
        parts.append(part)
    return parts


def _canonical_type_for_compare(type_str: str) -> str:
    s = type_str.strip()
    if s.startswith("Union[") and s.endswith("]"):
        parts = _split_top_level_commas(s[len("Union["):-1])
    elif "|" in s:
        parts = _split_pipe_union_top_level(s)
    else:
        return s.replace(" ", "")
    normalized = sorted({p.strip().replace(" ", "") for p in parts if p.strip()})
    return "|".join(normalized)


def _same_type_annotation(left: str, right: str) -> bool:
    return _canonical_type_for_compare(left) == _canonical_type_for_compare(right)


def _collapse_none_bool_str_union_to_any(type_str: str) -> str | None:
    s = type_str.strip()
    if s.startswith("Union[") and s.endswith("]"):
        parts = _split_top_level_commas(s[len("Union["):-1])
    elif s.startswith("typing.Union[") and s.endswith("]"):
        parts = _split_top_level_commas(s[len("typing.Union["):-1])
    elif "|" in s:
        parts = _split_pipe_union_top_level(s)
    else:
        return None
    normalized = {p.strip().replace(" ", "") for p in parts if p.strip()}
    if normalized == {"None", "bool", "str"}:
        return "Any"
    return None


def _collapse_io_anystr_type(type_str: str) -> str | None:
    s = type_str.strip()
    if not any(name in s for name in (*_IO_BUFFERED_READER_NAMES, *_IO_TEXT_WRAPPER_NAMES)):
        return None

    if s.startswith("Union[") and s.endswith("]"):
        parts = _split_top_level_commas(s[len("Union["):-1])
    elif "|" in s:
        parts = _split_pipe_union_top_level(s)
    else:
        return None

    normalized = [p.strip() for p in parts]
    bases = {_io_type_base(p) for p in normalized}
    has_buffered = bool(bases & _IO_BUFFERED_READER_NAMES)
    has_text = bool(bases & _IO_TEXT_WRAPPER_NAMES)
    if not (has_buffered and has_text):
        return None

    def _is_io_part(part: str) -> bool:
        base = _io_type_base(part)
        return base in _IO_BUFFERED_READER_NAMES or base in _IO_TEXT_WRAPPER_NAMES

    new_parts = ["IO[AnyStr]"]
    new_parts.extend(p for p in normalized if not _is_io_part(p) and p != "IO[AnyStr]")
    return " | ".join(dict.fromkeys(new_parts))


class _TypingImportCollector(cst.CSTVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool | None:
        if not isinstance(node.module, cst.Name) or node.module.value != "typing":
            return False
        if not isinstance(node.names, (list, tuple)):
            return False
        for alias in node.names:
            if isinstance(alias, cst.ImportAlias) and isinstance(alias.name, cst.Name):
                self.names.add(alias.asname.name.value if alias.asname else alias.name.value)
        return False


class _TypingImportAdder(cst.CSTTransformer):
    def __init__(self, missing: set[str]) -> None:
        self.missing = missing

    def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
        if not self.missing:
            return updated_node
        aliases = [cst.ImportAlias(name=cst.Name(name)) for name in sorted(self.missing)]
        import_line = cst.SimpleStatementLine(
            body=[cst.ImportFrom(module=cst.Name("typing"), names=aliases)]
        )
        body = list(updated_node.body)
        idx = 0
        if body and isinstance(body[0], cst.SimpleStatementLine):
            first = body[0].body[0] if body[0].body else None
            if isinstance(first, cst.Expr) and isinstance(first.value, cst.SimpleString):
                idx = 1
        while idx < len(body):
            stmt = body[idx]
            if not isinstance(stmt, cst.SimpleStatementLine) or not stmt.body:
                break
            small = stmt.body[0]
            if (isinstance(small, cst.ImportFrom)
                    and isinstance(small.module, cst.Name)
                    and small.module.value == "__future__"):
                idx += 1
                continue
            break
        body.insert(idx, import_line)
        return updated_node.with_changes(body=tuple(body))


class _IOAnyStrUnionCollapser(cst.CSTTransformer):
    def __init__(self) -> None:
        self.modified = False

    def leave_Annotation(self, original: cst.Annotation, updated: cst.Annotation) -> cst.Annotation:
        raw = _CST_CODEGEN_MODULE.code_for_node(updated.annotation)
        collapsed = _collapse_io_anystr_type(raw)
        if not collapsed or collapsed == raw:
            return updated
        try:
            self.modified = True
            return updated.with_changes(annotation=cst.parse_expression(collapsed))
        except Exception:
            return updated


def collapse_io_anystr_unions(proj_root: Path) -> int:
    """Collapse `_io.BufferedReader | _io.TextIOWrapper` to `IO[AnyStr]`."""
    src_root = guess_src_root(proj_root)
    changed = 0
    for py_file in src_root.rglob("*.py"):
        if not _is_project_py(py_file, root=proj_root):
            continue
        try:
            src = py_file.read_text(encoding="utf-8")
        except Exception:
            continue
        if not (
            ("BufferedReader" in src or "_io.BufferedReader" in src or "io.BufferedReader" in src)
            and ("TextIOWrapper" in src or "_io.TextIOWrapper" in src or "io.TextIOWrapper" in src)
        ):
            continue
        try:
            module = cst.parse_module(src)
            collapser = _IOAnyStrUnionCollapser()
            new_module = module.visit(collapser)
            if not collapser.modified:
                continue
            collector = _TypingImportCollector()
            new_module.visit(collector)
            missing = {"AnyStr", "IO"} - collector.names
            if missing:
                new_module = new_module.visit(_TypingImportAdder(missing))
            py_file.write_text(new_module.code, encoding="utf-8")
            changed += 1
        except Exception:
            continue
    return changed

def _project_class_for_type(
    proj: PythonProject, type_part: str, context_module: str
):
    ua = getattr(proj, "ua", None)
    path2class = getattr(ua, "path2class", {})
    bare = type_part.strip().strip('"\'').split("[", 1)[0].strip()
    if not bare or bare in {"None", "Any", "object", "Self"}:
        return None
    candidates: list[ProjectPath] = []
    if "." in bare:
        mod, _, name = bare.rpartition(".")
        if mod and name:
            candidates.append(ProjectPath(mod, name))
    short = bare.rsplit(".", 1)[-1]
    candidates.append(ProjectPath(context_module, short))
    for cand in candidates:
        cls = path2class.get(cand)
        if cls is not None:
            return cls

    by_name_cache = getattr(proj, "_static_typer_class_by_short_name", None)
    if by_name_cache is None:
        by_name_cache = {}
        for cls in path2class.values():
            by_name_cache.setdefault(cls.name, []).append(cls)
        setattr(proj, "_static_typer_class_by_short_name", by_name_cache)
    by_name = by_name_cache.get(short, [])
    unique = {cls.path: cls for cls in by_name}
    return next(iter(unique.values())) if len(unique) == 1 else None


def _generic_base_and_args(type_part: str) -> tuple[str, str | None]:
    part = type_part.strip().strip('"\'')
    m = re.match(r"^([A-Za-z_][\w.]*)\[(.*)\]$", part)
    if not m:
        return part.rsplit(".", 1)[-1], None
    return m.group(1).rsplit(".", 1)[-1], m.group(2).strip()


def _project_parent_class(proj: PythonProject, cur, qname):
    parent = proj.ua.find_class(cur.path.module, qname) if hasattr(proj, "ua") else None
    if parent is not None:
        return parent
    base_name = qname.name.rsplit(".", 1)[-1].split("[", 1)[0]
    by_name_cache = getattr(proj, "_static_typer_class_by_short_name", None)
    if by_name_cache is None:
        path2class = getattr(getattr(proj, "ua", None), "path2class", {})
        by_name_cache = {}
        for cls in path2class.values():
            by_name_cache.setdefault(cls.name, []).append(cls)
        setattr(proj, "_static_typer_class_by_short_name", by_name_cache)
    matches = by_name_cache.get(base_name, [])
    uniq = {c.path: c for c in matches}
    return next(iter(uniq.values())) if len(uniq) == 1 else None


def _mutable_mapping_args_for_project_class(
    proj: PythonProject, type_part: str, context_module: str
) -> str | None:
    cls = _project_class_for_type(proj, type_part, context_module)
    if cls is None:
        return None
    seen: set[ProjectPath] = set()

    def visit(cur) -> str | None:
        if cur.path in seen:
            return None
        seen.add(cur.path)
        for base_arg in getattr(cur.tree, "bases", ()):
            try:
                raw_base = _CST_CODEGEN_MODULE.code_for_node(base_arg.value)
            except Exception:
                continue
            base, args = _generic_base_and_args(raw_base)
            if base == "MutableMapping" and args:
                return args
        for qname in cur.superclasses or []:
            base, args = _generic_base_and_args(qname.name)
            if base == "MutableMapping" and args:
                return args
            parent = _project_parent_class(proj, cur, qname)
            if parent is not None:
                found = visit(parent)
                if found:
                    return found
        return None

    return visit(cls)


def _collapse_dict_mutable_mapping_union_lub(
    parts: list[str], proj: PythonProject, context_module: str
) -> str | None:
    non_none = [p for p in parts if p.strip() != "None"]
    has_none = len(non_none) != len(parts)
    if len(non_none) < 2:
        return None

    dict_args: str | None = None
    has_mutable_mapping_class = False
    for part in non_none:
        base, args = _generic_base_and_args(part)
        if base == "dict" and args:
            current = args
            if dict_args is None:
                dict_args = current
            elif dict_args != current:
                return None
        else:
            current = _mutable_mapping_args_for_project_class(proj, part, context_module)
            if not current:
                return None
            has_mutable_mapping_class = True

        if dict_args is not None and current != dict_args:
            return None

    if dict_args is None or not has_mutable_mapping_class:
        return None
    collapsed = f"Mapping[{dict_args}]"
    return f"{collapsed} | None" if has_none else collapsed


def _project_is_subtype(
    proj: PythonProject, child_type: str, parent_type: str, context_module: str
) -> bool:
    cache = getattr(proj, "_static_typer_subtype_cache", None)
    if cache is None:
        cache = {}
        setattr(proj, "_static_typer_subtype_cache", cache)
    key = (context_module, child_type, parent_type)
    cached = cache.get(key)
    if cached is not None:
        return cached

    child = _project_class_for_type(proj, child_type, context_module)
    parent = _project_class_for_type(proj, parent_type, context_module)
    if child is None or parent is None:
        cache[key] = False
        return False
    if child.path == parent.path:
        cache[key] = True
        return True
    seen: set[ProjectPath] = set()

    def visit(cls) -> bool:
        if cls.path in seen:
            return False
        seen.add(cls.path)
        for qname in cls.superclasses or []:
            base = _project_parent_class(proj, cls, qname)
            if base is None:
                continue
            if base.path == parent.path or visit(base):
                return True
        return False

    result = visit(child)
    cache[key] = result
    return result


def _simplify_project_union(
    type_str: str, proj: PythonProject, context_module: str
) -> str:
    if " | " not in type_str:
        return type_str
    parts = _split_pipe_union_top_level(type_str)
    if len(parts) <= 1:
        return type_str
    to_remove: set[int] = set()
    for i, child in enumerate(parts):
        for j, parent in enumerate(parts):
            if i == j or i in to_remove:
                continue
            if _project_is_subtype(proj, child, parent, context_module):
                to_remove.add(i)
                break
    remaining = [p for i, p in enumerate(parts) if i not in to_remove]
    mapping_lub = _collapse_dict_mutable_mapping_union_lub(remaining, proj, context_module)
    if mapping_lub is not None:
        return mapping_lub
    if not to_remove:
        return type_str
    return " | ".join(remaining)


def simplify_redundant_union_annotations(
    proj_root: Path,
    proj_for_subtypes: "PythonProject | None" = None,
    alias_engine: "BackwardInferenceEngine | None" = None,
    files: Iterable[Path] | None = None,
) -> int:
    """프로젝트 전체 annotation에서 subtype으로 흡수되는 union 멤버 제거.

    예) pathlib.Path | pathlib.PurePath -> pathlib.PurePath
        Grammar | PgenGrammar -> Grammar  (project-local inheritance)
    pyrefly가 직접 쓴 annotation도 정적 추론의 union simplification 규칙을 타게 한다.
    반환: 수정한 파일 수.

    `proj_for_subtypes`/`alias_engine`가 주어지면 기존 파이프라인 캐시를
    재사용한다. 없으면 union annotation이 실제로 있는 파일을 발견한 뒤에만
    lazy하게 프로젝트 분석을 만든다.
    """
    src_root = guess_src_root(proj_root)
    changed = 0
    files_with_union: list[tuple[Path, str]] = []

    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
        except Exception:
            continue
        if " | " not in src and "Union[" not in src and "typing.Union[" not in src:
            continue
        files_with_union.append((py_file, src))

    if not files_with_union:
        return 0

    if proj_for_subtypes is not None and not hasattr(proj_for_subtypes, "ua"):
        try:
            proj_for_subtypes.ua = UsageAnalysis(proj_for_subtypes, add_override_usages=True)  # type: ignore[attr-defined]
        except Exception:
            proj_for_subtypes = None

    if proj_for_subtypes is None or alias_engine is None:
        try:
            if proj_for_subtypes is None:
                proj_for_subtypes = parse_project(proj_root)
                proj_for_subtypes.ua = UsageAnalysis(proj_for_subtypes, add_override_usages=True)  # type: ignore[attr-defined]
            if alias_engine is None:
                alias_engine = BackwardInferenceEngine(
                    proj_for_subtypes.ua,  # type: ignore[attr-defined]
                    read_annotated_sigs(proj_for_subtypes),
                )
        except Exception:
            proj_for_subtypes = None
            alias_engine = None

    for py_file, src in files_with_union:
        try:
            class _RedundantUnionSimplifier(cst.CSTTransformer):
                def __init__(self) -> None:
                    self.modified = False
                    self.needs_any = False
                    self.needs_mapping = False

                def leave_Annotation(
                    self, original_node: cst.Annotation, updated_node: cst.Annotation
                ) -> cst.Annotation:
                    raw = _CST_CODEGEN_MODULE.code_for_node(updated_node.annotation)
                    cleaned = _collapse_none_bool_str_union_to_any(raw)
                    if cleaned is not None:
                        self.needs_any = True
                    elif " | " in raw:
                        cleaned = _simplify_union(raw)
                    elif raw.startswith("Union[") and raw.endswith("]"):
                        cleaned = _simplify_union(raw)
                    elif raw.startswith("typing.Union[") and raw.endswith("]"):
                        cleaned = _simplify_union(raw)
                    else:
                        return updated_node
                    if proj_for_subtypes is not None and " | " in cleaned:
                        try:
                            rel = py_file.relative_to(src_root).with_suffix("")
                            context_module = ".".join(rel.parts)
                            before_project = cleaned
                            cleaned = _simplify_project_union(cleaned, proj_for_subtypes, context_module)
                            if cleaned.startswith("Mapping[") and cleaned != before_project:
                                self.needs_mapping = True
                            if alias_engine is not None:
                                alias_collapsed = alias_engine._collapse_type_to_user_alias(
                                    cleaned, context_module
                                )
                                if alias_collapsed is not None:
                                    cleaned = alias_collapsed
                        except Exception:
                            pass
                    if cleaned == raw:
                        return updated_node
                    try:
                        self.modified = True
                        return updated_node.with_changes(
                            annotation=cst.parse_expression(cleaned)
                        )
                    except Exception:
                        return updated_node

            module = cst.parse_module(src)
            simplifier = _RedundantUnionSimplifier()
            new_module = module.visit(simplifier)
            if simplifier.modified:
                if simplifier.needs_any or simplifier.needs_mapping:
                    collector = _TypingImportCollector()
                    new_module.visit(collector)
                    missing = set()
                    if simplifier.needs_any and "Any" not in collector.names:
                        missing.add("Any")
                    if simplifier.needs_mapping and "Mapping" not in collector.names:
                        missing.add("Mapping")
                    if missing:
                        new_module = new_module.visit(_TypingImportAdder(missing))
                py_file.write_text(new_module.code, encoding="utf-8")
                changed += 1
        except Exception:
            continue

    return changed


def strip_not_implemented_type_annotations(proj_root: Path) -> int:
    """프로젝트 전체에서 NotImplementedType을 포함한 return/param annotation 제거/축약.

    pyrefly가 `return NotImplemented` 패턴에서 types.NotImplementedType을 추론하는
    경우를 처리. Union에서 제거하고, 단독이면 annotation 자체를 삭제.
    반환: 수정한 함수 수.
    """
    src_root = guess_src_root(proj_root)
    changed = 0

    for py_file in src_root.rglob("*.py"):
        if not _is_project_py(py_file, root=proj_root):
            continue
        try:
            src = py_file.read_text(encoding="utf-8")
        except Exception:
            continue
        if "NotImplementedType" not in src:
            continue
        try:
            import libcst as _cst

            class _NitUseCollector(_cst.CSTVisitor):
                def __init__(self) -> None:
                    self.has_runtime_use = False

                def visit_ImportAlias(self, node: _cst.ImportAlias) -> bool:
                    return False

                def visit_Name(self, node: _cst.Name) -> None:
                    if node.value == "NotImplementedType":
                        self.has_runtime_use = True

            class _NitImportStripper(_cst.CSTTransformer):
                def __init__(self) -> None:
                    self.modified = False

                def leave_ImportFrom(self, original_node, updated_node):
                    module = updated_node.module
                    if not (
                        isinstance(module, _cst.Name)
                        and module.value == "types"
                        and isinstance(updated_node.names, (list, tuple))
                    ):
                        return updated_node

                    kept = [
                        alias
                        for alias in updated_node.names
                        if not (
                            isinstance(alias.name, _cst.Name)
                            and alias.name.value == "NotImplementedType"
                        )
                    ]
                    if len(kept) == len(updated_node.names):
                        return updated_node
                    self.modified = True
                    if not kept:
                        return _cst.RemoveFromParent()
                    kept[-1] = kept[-1].with_changes(comma=_cst.MaybeSentinel.DEFAULT)
                    return updated_node.with_changes(names=kept)

            class _NitStripper(_cst.CSTTransformer):
                def __init__(self) -> None:
                    self.modified = False

                def _strip(self, ann: "_cst.Annotation | None") -> "_cst.Annotation | None":
                    if ann is None:
                        return None
                    raw = _CST_CODEGEN_MODULE.code_for_node(ann.annotation)
                    cleaned = _strip_not_implemented_type(raw)
                    if cleaned == raw:
                        return ann
                    if not cleaned or cleaned == "None":
                        self.modified = True
                        return None
                    try:
                        new_ann = _cst.Annotation(annotation=_cst.parse_expression(cleaned))
                        self.modified = True
                        return new_ann
                    except Exception:
                        return ann

                def leave_FunctionDef(self, original_node, updated_node):
                    new_ret = self._strip(updated_node.returns)
                    if new_ret is not updated_node.returns:
                        return updated_node.with_changes(returns=new_ret)
                    return updated_node

                def leave_Param(self, original_node, updated_node):
                    new_ann = self._strip(updated_node.annotation)
                    if new_ann is not updated_node.annotation:
                        return updated_node.with_changes(annotation=new_ann)
                    return updated_node

            tree = _cst.parse_module(src)
            stripper = _NitStripper()
            new_tree = tree.visit(stripper)
            if stripper.modified:
                use_collector = _NitUseCollector()
                new_tree.visit(use_collector)
                if not use_collector.has_runtime_use:
                    import_stripper = _NitImportStripper()
                    new_tree = new_tree.visit(import_stripper)
                py_file.write_text(new_tree.code, encoding="utf-8")
                changed += 1
        except Exception:
            continue

    return changed


_BAD_CALLABLE_RE = re.compile(r"\(\(\s*\)\s*->\s*([^()]+?)\s*\)")
_BAD_DEF_RETURN_CALLABLE_RE = re.compile(
    r"(?m)^(?P<head>\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\([^\n]*?\)\s*->\s*)"
    r"\((?P<args>[^()\n]*)\)\s*->\s*(?P<ret>[^:\n]+):"
)


def _normalize_bad_callable_syntax(type_str: str, typing_prefix: str = "Callable") -> str:
    """Convert pyright-style ``(() -> T)`` snippets to Python annotations."""
    def _replace(m: re.Match) -> str:
        ret = m.group(1).strip()
        return f"{typing_prefix}[[], {ret}]"

    return _BAD_CALLABLE_RE.sub(_replace, type_str)


def _normalize_bad_def_return_callable_syntax(src: str, typing_prefix: str = "Callable") -> str:
    """Convert ``def f(...) -> (A, B) -> C:`` to a valid Callable annotation."""
    def _replace(m: re.Match) -> str:
        args = [part.strip() for part in m.group("args").split(",") if part.strip()]
        ret = m.group("ret").strip()
        if not ret:
            return m.group(0)
        return f"{m.group('head')}{typing_prefix}[[{', '.join(args)}], {ret}]:"

    return _BAD_DEF_RETURN_CALLABLE_RE.sub(_replace, src)


def _ensure_callable_import(src: str) -> str:
    if "Callable[[" not in src:
        return src
    if re.search(r"^from\s+typing\s+import\s+.*\bCallable\b", src, re.M):
        return src
    lines = src.splitlines(keepends=True)
    for i, line in enumerate(lines):
        m = re.match(r"^(from\s+typing\s+import\s+)(.+?)(\s*(?:#.*)?\n?)$", line)
        if not m:
            continue
        names = [n.strip() for n in m.group(2).split(",")]
        if "Callable" not in names:
            names.append("Callable")
            lines[i] = m.group(1) + ", ".join(sorted(names)) + m.group(3)
        return "".join(lines)

    insert_at = 0
    if lines and lines[0].startswith("#!"):
        insert_at = 1
    if insert_at < len(lines) and "from __future__ import" in lines[insert_at]:
        insert_at += 1
        while insert_at < len(lines) and not lines[insert_at].strip():
            insert_at += 1
    lines.insert(insert_at, "from typing import Callable\n")
    return "".join(lines)


def repair_invalid_callable_annotations_in_text(src: str) -> tuple[str, bool]:
    if "() ->" not in src and ") -> (" not in src:
        return src, False
    typing_prefix = "t.Callable" if re.search(r"^import\s+typing\s+as\s+t\b", src, re.M) else "Callable"
    repaired = _normalize_bad_callable_syntax(src, typing_prefix=typing_prefix)
    repaired = _normalize_bad_def_return_callable_syntax(repaired, typing_prefix=typing_prefix)
    if repaired == src:
        return src, False
    if typing_prefix == "Callable":
        repaired = _ensure_callable_import(repaired)
    return repaired, True


def repair_invalid_callable_annotations_in_file(file_path: Path) -> bool:
    try:
        src = file_path.read_text(encoding="utf-8")
    except OSError:
        return False
    repaired, changed = repair_invalid_callable_annotations_in_text(src)
    if changed:
        file_path.write_text(repaired, encoding="utf-8")
    return changed


def repair_invalid_callable_annotations(
    proj_root: Path,
    files: Iterable[Path] | None = None,
) -> int:
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        if repair_invalid_callable_annotations_in_file(py_file):
            changed += 1
    return changed



def _split_top_level_type_args(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    for i, ch in enumerate(s):
        if ch in "[":
            depth += 1
        elif ch in "]":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return [p for p in parts if p]


def _union_type_parts(type_str: str) -> list[str]:
    s = type_str.strip()
    if s.startswith("Union[") and s.endswith("]"):
        return _split_top_level_type_args(s[len("Union["):-1])
    if s.startswith("typing.Union[") and s.endswith("]"):
        return _split_top_level_type_args(s[len("typing.Union["):-1])
    if " | " in s:
        return [p.strip() for p in s.split(" | ") if p.strip()]
    return [s]


def _is_pathlike_type_part(part: str) -> bool:
    base = part.strip().split("[", 1)[0]
    return base in {"PathLike", "os.PathLike", "pathlib.PathLike"}


def _is_bytes_type_part(part: str) -> bool:
    return part.strip().split("[", 1)[0] == "bytes"


def _is_fstring_str_compatible_part(part: str) -> bool:
    return part == "str" or _is_bytes_type_part(part) or _is_pathlike_type_part(part)


def _narrow_fstring_str_pathlike_type(type_str: str) -> str:
    parts = _union_type_parts(type_str)
    non_none = [p for p in parts if p != "None"]
    if not non_none:
        return type_str
    has_str = any(p == "str" for p in non_none)
    has_other_fstring_part = any(
        _is_bytes_type_part(p) or _is_pathlike_type_part(p) for p in non_none
    )
    only_fstring_str_compatible = all(_is_fstring_str_compatible_part(p) for p in non_none)
    if not (has_str and has_other_fstring_part and only_fstring_str_compatible):
        return type_str
    return "str | None" if len(non_none) != len(parts) else "str"


def _find_ast_function(tree: _ast_mod.Module, func_name: str) -> _ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef | None:
    parts = func_name.split(".")
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and node.name == parts[0]:
                return node
        return None

    class_name, method_name = parts[-2], parts[-1]
    for node in _ast_mod.walk(tree):
        if isinstance(node, _ast_mod.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and item.name == method_name:
                    return item
    return None


def _params_used_directly_in_fstrings(file_path: Path, func_name: str) -> set[str]:
    try:
        tree = _ast_mod.parse(file_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    func_node = _find_ast_function(tree, func_name)
    if func_node is None:
        return set()

    param_names = {
        arg.arg
        for arg in (
            list(func_node.args.posonlyargs)
            + list(func_node.args.args)
            + list(func_node.args.kwonlyargs)
        )
    }
    if func_node.args.vararg:
        param_names.add(func_node.args.vararg.arg)
    if func_node.args.kwarg:
        param_names.add(func_node.args.kwarg.arg)

    used: set[str] = set()
    for node in _ast_mod.walk(func_node):
        if not isinstance(node, _ast_mod.JoinedStr):
            continue
        for value in node.values:
            if not isinstance(value, _ast_mod.FormattedValue):
                continue
            for child in _ast_mod.walk(value.value):
                if isinstance(child, _ast_mod.Name) and child.id in param_names:
                    used.add(child.id)
    return used


def _ast_type_name(expr: _ast_mod.AST) -> str | None:
    if isinstance(expr, _ast_mod.Name):
        return expr.id
    if isinstance(expr, _ast_mod.Attribute):
        base = _ast_type_name(expr.value)
        return f"{base}.{expr.attr}" if base else expr.attr
    return None


def _ast_is_input_normalization_type(expr: _ast_mod.AST) -> bool:
    if isinstance(expr, _ast_mod.Tuple):
        return any(_ast_is_input_normalization_type(elt) for elt in expr.elts)
    name = _ast_type_name(expr)
    if name is None:
        return False
    return name in {"bytes", "os.PathLike", "PathLike", "pathlib.PathLike"}


def _params_with_input_normalization_guards(file_path: Path, func_name: str) -> set[str]:
    try:
        tree = _ast_mod.parse(file_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    func_node = _find_ast_function(tree, func_name)
    if func_node is None:
        return set()

    guarded: set[str] = set()
    for node in _ast_mod.walk(func_node):
        if not (
            isinstance(node, _ast_mod.Call)
            and isinstance(node.func, _ast_mod.Name)
            and node.func.id == "isinstance"
            and len(node.args) >= 2
            and isinstance(node.args[0], _ast_mod.Name)
        ):
            continue
        if _ast_is_input_normalization_type(node.args[1]):
            guarded.add(node.args[0].id)
    return guarded


def _fstring_narrowable_params(file_path: Path, func_name: str) -> set[str]:
    return (
        _params_used_directly_in_fstrings(file_path, func_name)
        - _params_with_input_normalization_guards(file_path, func_name)
    )


def _narrow_fstring_str_pathlike_annotations_in_file(file_path: Path, func_name: str) -> bool:
    """Narrow existing LLM-written str|bytes|PathLike annotations for f-string params."""
    annotations = _read_function_annotations(file_path, func_name)
    if not annotations:
        return False
    fstring_params = _fstring_narrowable_params(file_path, func_name)
    if not fstring_params:
        return False

    current_params: dict[str, str] = annotations.get("params", {})
    narrowed = {
        param: narrowed_type
        for param in fstring_params & current_params.keys()
        for narrowed_type in [_narrow_fstring_str_pathlike_type(current_params[param])]
        if narrowed_type != current_params[param]
    }
    if not narrowed:
        return False

    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        annotator = _ParamAnnotator(
            func_name, narrowed, allow_overwrite=set(narrowed.keys()),
        )
        new_module = module.visit(annotator)
        if not annotator.written_params or new_module.code == src:
            return False
        file_path.write_text(new_module.code, encoding="utf-8")
        return True
    except Exception:
        return False


_INVALID_SELF_CLS_TYPE_RE = re.compile(r'(?<![A-Za-z0-9_])(?:self|cls)\s*\.')


def _is_invalid_runtime_annotation_type(type_str: str) -> bool:
    """Reject expression-like annotations such as self.QueueCls or cls.T.

    These names are runtime object attributes, not importable/static type names,
    and are invalid in module/function annotation positions.
    """
    return bool(_INVALID_SELF_CLS_TYPE_RE.search(type_str))


def _unwrap_annotated_type(type_str: str) -> str:
    """Replace Annotated[T, ...] with T wherever it appears in a type expression."""
    current = (type_str or "").strip()
    if "Annotated" not in current:
        return current

    class _AnnotatedUnwrapper(cst.CSTTransformer):
        def __init__(self) -> None:
            self.modified = False

        def leave_Subscript(
            self, original_node: cst.Subscript, updated_node: cst.Subscript
        ) -> cst.BaseExpression:
            value = updated_node.value
            is_annotated = (
                isinstance(value, cst.Name)
                and value.value == "Annotated"
            ) or (
                isinstance(value, cst.Attribute)
                and value.attr.value == "Annotated"
            )
            if not is_annotated or not updated_node.slice:
                return updated_node
            first = updated_node.slice[0].slice
            if isinstance(first, cst.Index):
                self.modified = True
                return first.value
            return updated_node

    try:
        expr = cst.parse_expression(current)
    except Exception:
        return current
    unwrapper = _AnnotatedUnwrapper()
    updated = expr.visit(unwrapper)
    if not unwrapper.modified:
        return current
    return cst.Module([]).code_for_node(updated).strip()


def _normalize_type_for_file(type_str: str, file_path: Path) -> str:
    """파일의 import 맵 기반으로 타입 이름을 정규화.

    inferred type이 'manager.OptionManager'이지만 해당 파일에 'manager'가 import 안 되고
    'OptionManager'가 직접 import 되어 있으면 → 'OptionManager'로 교체.
    """
    type_str = _unwrap_annotated_type(type_str)
    try:
        src = file_path.read_text(encoding="utf-8")
        tree = _ast_mod.parse(src)
    except Exception:
        return type_str

    # {local_name: qualified_name}
    imap: dict[str, str] = {}
    for node in _ast_mod.walk(tree):
        if isinstance(node, _ast_mod.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                imap[local] = alias.name
        elif isinstance(node, _ast_mod.ImportFrom) and node.module:
            for alias in node.names:
                local = alias.asname or alias.name
                imap[local] = f"{node.module}.{alias.name}"

    def _replace(m: re.Match) -> str:
        dotted = m.group(1)
        first = dotted.split(".")[0]
        last  = dotted.rsplit(".", 1)[-1]
        if first in imap:
            return dotted          # 첫 컴포넌트가 import되어 있으면 그대로
        if last in imap:
            return last            # 마지막 컴포넌트가 직접 import되어 있으면 bare name 사용
        return dotted              # 둘 다 없으면 그대로

    normalized = _strip_not_implemented_type(_DOTTED_NAME_RE.sub(_replace, type_str))
    normalized = _normalize_bad_callable_syntax(normalized)
    normalized = _collapse_none_bool_str_union_to_any(normalized) or normalized
    return _simplify_union(normalized) if " | " in normalized else normalized


def _type_part_set_for_static_widening(type_str: str) -> set[str]:
    parts = _union_type_parts(type_str)
    result: set[str] = set()
    for part in parts:
        p = part.strip().replace(" ", "")
        if p.startswith("typing."):
            p = p[len("typing."):]
        if p.startswith("builtins."):
            p = p[len("builtins."):]
        if p in {"NoneType", "types.NoneType", "type(None)"}:
            p = "None"
        if p:
            result.add(p)
    return result


def _is_static_widening_update(current_type: str, new_type: str) -> bool:
    """Allow static inference to replace an existing narrower annotation.

    This covers stale static annotations from a previous pass/run, e.g.
    ``str | None`` updated to ``bytes | str | None``.  Unrelated rewrites such
    as ``int`` -> ``str`` are still rejected by _ParamAnnotator.
    """
    current_parts = _type_part_set_for_static_widening(current_type)
    new_parts = _type_part_set_for_static_widening(new_type)
    return bool(current_parts) and current_parts < new_parts


def apply_override_assert_parent_hints_to_file(
    file_path: Path,
    func_name: str,
    hints: list[BackwardInferenceResult],
) -> set[str]:
    """Apply override-compatible parent parameter hints even after LLM edits.

    These hints encode an override contract: a child method narrowed a parameter
    with ``assert isinstance`` in the body, but its signature should keep the
    parent method's wider parameter type. Since LLMs often choose the narrowed
    assert type, allow this specific static result to overwrite the LLM edit.
    """
    override_hints = [
        h for h in hints
        if not h.hint_only and "from_override_assert_parent" in h.source
    ]
    if not override_hints:
        return set()
    return apply_backward_inference_to_file(
        file_path,
        func_name,
        override_hints,
        allow_overwrite={h.param_name for h in override_hints},
    )



def _prepare_backward_params_for_file(
    file_path: Path,
    func_name: str,
    hints: list[BackwardInferenceResult],
) -> dict[str, str]:
    if not hints:
        return {}
    fstring_params = _fstring_narrowable_params(file_path, func_name)
    new_params: dict[str, str] = {}
    for h in hints:
        if _is_static_excluded_param_name(h.param_name):
            continue
        normalized = _normalize_type_for_file(h.inferred_type, file_path)
        narrowed = (
            _narrow_fstring_str_pathlike_type(normalized)
            if h.param_name in fstring_params
            else normalized
        )
        fstring_narrowed = narrowed != normalized and narrowed in {"str", "str | None"}
        if h.hint_only and not fstring_narrowed:
            continue
        if _is_invalid_runtime_annotation_type(narrowed):
            continue
        if _too_many_class_types(narrowed):
            continue
        new_params[h.param_name] = narrowed
    return new_params


def apply_backward_inference_batch_to_file(
    file_path: Path,
    items: list[tuple[str, list[BackwardInferenceResult], set[str] | None]],
) -> dict[str, set[str]]:
    """Apply backward hints for multiple functions in one file parse/write."""
    prepared: list[tuple[str, dict[str, str], set[str]]] = []
    if not items:
        return {}
    try:
        repair_invalid_callable_annotations_in_file(file_path)
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        for func_name, hints, allow_overwrite in items:
            new_params = _prepare_backward_params_for_file(file_path, func_name, hints)
            if not new_params:
                continue
            reader = _FuncAnnotReader(func_name)
            module.visit(reader)
            current_params = reader.params if reader._done else {}
            new_params = _drop_static_params_covered_by_existing(file_path, current_params, new_params)
            if not new_params:
                continue
            widening_overwrite = {
                param for param, typ in new_params.items()
                if param in current_params
                and _is_static_widening_update(current_params[param], typ)
            }
            effective_allow_overwrite = set(allow_overwrite or set()) | widening_overwrite
            prepared.append((func_name, new_params, effective_allow_overwrite))
        if not prepared:
            return {}

        written_by_func: dict[str, set[str]] = {}
        new_module = module
        for func_name, new_params, allow_overwrite in prepared:
            annotator = _ParamAnnotator(
                func_name, new_params, allow_overwrite=allow_overwrite,
            )
            new_module = new_module.visit(annotator)
            if annotator.written_params:
                written_by_func[func_name] = annotator.written_params
        new_src = new_module.code
        if not written_by_func or new_src == src:
            return {}
        file_path.write_text(new_src, encoding="utf-8")
        return written_by_func
    except Exception as e:
        print(f"    [backward] failed batch apply to {file_path.name}: {e}")
        return {}

def apply_backward_inference_to_file(
    file_path: Path,
    func_name: str,
    hints: list[BackwardInferenceResult],
    allow_overwrite: set[str] | None = None,
) -> set[str]:
    """backward inference 결과를 실제 파일에 적용. 실제로 쓴 param 이름 집합 반환."""
    if not hints:
        return set()

    new_params = _prepare_backward_params_for_file(file_path, func_name, hints)
    if not new_params:
        return set()

    try:
        repair_invalid_callable_annotations_in_file(file_path)
        current_annotations = _read_function_annotations(file_path, func_name) or {}
        current_params = current_annotations.get("params", {}) or {}
        new_params = _drop_static_params_covered_by_existing(file_path, current_params, new_params)
        if not new_params:
            return set()
        widening_overwrite = {
            param for param, typ in new_params.items()
            if param in current_params
            and _is_static_widening_update(current_params[param], typ)
        }
        effective_allow_overwrite = set(allow_overwrite or set()) | widening_overwrite

        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        annotator = _ParamAnnotator(
            func_name, new_params, allow_overwrite=effective_allow_overwrite,
        )
        new_module = module.visit(annotator)
        new_src = new_module.code
        if new_src == src:
            return set()
        file_path.write_text(new_src, encoding="utf-8")
        return annotator.written_params
    except Exception as e:
        print(f"    [backward] failed to apply to {file_path.name}: {e}")
        return set()


def revert_param_annotations(
    file_path: Path,
    func_name: str,
    param_names: set[str],
) -> bool:
    """특정 함수의 파라미터 annotation 제거. 변경 여부 반환."""
    if not param_names:
        return False
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        remover = _ParamAnnotationRemover(func_name, param_names)
        new_src = module.visit(remover).code
        if new_src == src:
            return False
        file_path.write_text(new_src, encoding="utf-8")
        return True
    except Exception as e:
        print(f"    [revert] failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Subclass return type inference
# ---------------------------------------------------------------------------

def _is_property_setter(node: cst.FunctionDef) -> bool:
    """@<name>.setter / @<name>.deleter 데코레이터가 있는 함수인지 확인."""
    for dec in node.decorators:
        d = dec.decorator
        if isinstance(d, cst.Attribute) and d.attr.value in ("setter", "deleter"):
            return True
    return False


class _ReturnAnnotator(cst.CSTTransformer):
    """특정 함수의 return type annotation 추가 (기존 annotation이 없는 경우에만).

    func_path: "method" 또는 "ClassName.method" 형태.
    """

    def __init__(self, func_path: str, return_type: str) -> None:
        parts = func_path.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func: str = parts[-1]
        self.return_type = return_type
        self._class_stack: list[str] = []
        self._in_target = False
        self._nested_depth = 0  # nested function depth while inside target
        self.written = False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if self._in_target:
            # nested function inside target — track depth, don't reset flag
            self._nested_depth += 1
        elif node.name.value == self._target_func and not _is_property_setter(node):
            # setter는 return type annotation 대상에서 제외 (항상 -> None이므로)
            if self._target_class is None:
                self._in_target = True
            else:
                self._in_target = bool(self._class_stack and self._class_stack[-1] == self._target_class)
            self._nested_depth = 0
        return True

    def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
        if self._in_target and self._nested_depth > 0:
            # leaving a nested function, not the target itself
            self._nested_depth -= 1
            return updated
        if not self._in_target:
            return updated
        self._in_target = False
        if updated.returns is not None:
            return updated  # already annotated, preserve
        try:
            annot_node = cst.parse_expression(self.return_type)
            self.written = True
            return updated.with_changes(
                returns=cst.Annotation(annotation=annot_node)
            )
        except cst.ParserSyntaxError:
            return updated


class _ReturnAnnotatorOverwrite(_ReturnAnnotator):
    """_ReturnAnnotator와 동일하지만 기존 return annotation도 덮어씀 (LLM 전용)."""

    def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
        if self._in_target and self._nested_depth > 0:
            self._nested_depth -= 1
            return updated
        if not self._in_target:
            return updated
        self._in_target = False
        try:
            annot_node = cst.parse_expression(self.return_type)
            self.written = True
            return updated.with_changes(returns=cst.Annotation(annotation=annot_node))
        except cst.ParserSyntaxError:
            return updated


def apply_subclass_return_to_file(
    file_path: Path,
    func_name: str,
    return_type: str,
) -> bool:
    """subclass return inference 결과를 실제 파일에 적용. 성공 여부 반환."""
    try:
        repair_invalid_callable_annotations_in_file(file_path)
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        annotator = _ReturnAnnotator(func_name, return_type)
        new_src = module.visit(annotator).code
        if not annotator.written or new_src == src:
            return False
        file_path.write_text(new_src, encoding="utf-8")
        return True
    except Exception as e:
        print(f"    [subclass-return] failed to apply to {file_path.name}: {e}")
        return False


# TA-Lib stub map for functions used by vn.py's ArrayManager wrappers.
# In talib/_ta_lib.pyi these return NDArray[np.float64], so wrapper returns
# are ndarray for array=True and float for result[-1].
_TALIB_NDARRAY_FLOAT_RETURNS: frozenset[str] = frozenset({
    "AD", "ADOSC", "ADX", "ADXR", "APO", "AROONOSC", "ATR", "BOP",
    "CCI", "CMO", "DX", "EMA", "KAMA", "MAX", "MFI", "MIN",
    "MINUS_DI", "MINUS_DM", "MOM", "NATR", "OBV", "PLUS_DI",
    "PLUS_DM", "PPO", "ROC", "ROCP", "ROCR", "ROCR100", "RSI",
    "SMA", "STDDEV", "TRANGE", "TRIX", "ULTOSC", "WILLR", "WMA",
})

_TALIB_TUPLE_NDARRAY_FLOAT_RETURNS: dict[str, int] = {
    "AROON": 2,
    "MACD": 3,
    "STOCH": 2,
}


def _talib_call_name(expr: cst.BaseExpression) -> str | None:
    if not isinstance(expr, cst.Call):
        return None
    func = expr.func
    if (
        isinstance(func, cst.Attribute)
        and isinstance(func.value, cst.Name)
        and func.value.value == "talib"
    ):
        return func.attr.value
    return None


def _talib_return_expr_type(expr: cst.BaseExpression, talib_vars: dict[str, str]) -> str | None:
    if isinstance(expr, cst.Name):
        return talib_vars.get(expr.value)
    if isinstance(expr, cst.Subscript) and isinstance(expr.value, cst.Name):
        base = talib_vars.get(expr.value.value)
        if base == "ndarray":
            return "float"
    if isinstance(expr, cst.Tuple):
        elem_types: list[str] = []
        for elem in expr.elements:
            if isinstance(elem, cst.StarredElement):
                return None
            typ = _talib_return_expr_type(elem.value, talib_vars)
            if typ is None:
                return None
            elem_types.append(typ)
        if elem_types:
            return f"tuple[{', '.join(elem_types)}]"
    return None


def _merge_talib_return_types(types: list[str]) -> str | None:
    unique = list(dict.fromkeys(types))
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    tuple_parts: list[list[str]] = []
    for typ in unique:
        if not typ.startswith("tuple[") or not typ.endswith("]"):
            break
        parts = _split_top_level_type_args(typ[len("tuple["):-1])
        tuple_parts.append(parts)
    else:
        if tuple_parts and len({len(parts) for parts in tuple_parts}) == 1:
            merged: list[str] = []
            for idx in range(len(tuple_parts[0])):
                elem_unique = list(dict.fromkeys(parts[idx] for parts in tuple_parts))
                merged.append(_simplify_union(" | ".join(elem_unique)))
            return f"tuple[{', '.join(merged)}]"
    return _simplify_union(" | ".join(unique))


def _should_overwrite_talib_return(current: cst.Annotation | None, inferred: str) -> bool:
    if current is None:
        return True
    raw = cst.Module([]).code_for_node(current.annotation).strip()
    if raw == inferred:
        return False
    return any(marker in raw for marker in ("generic", "Any", "object", "Unknown"))


class _TalibReturnRepairer(cst.CSTTransformer):
    def __init__(self) -> None:
        self.modified = False

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        if "array" not in {p.name.value for p in original_node.params.params}:
            return updated_node
        talib_vars: dict[str, str] = {}
        returns: list[str] = []
        saw_talib = False

        def scan_stmt(stmt: cst.CSTNode) -> None:
            nonlocal saw_talib
            if isinstance(stmt, cst.SimpleStatementLine):
                for small in stmt.body:
                    if isinstance(small, cst.Assign):
                        call_name = _talib_call_name(small.value)
                        if call_name is None:
                            continue
                        for target in small.targets:
                            t = target.target
                            if (
                                call_name in _TALIB_NDARRAY_FLOAT_RETURNS
                                and isinstance(t, cst.Name)
                            ):
                                saw_talib = True
                                talib_vars[t.value] = "ndarray"
                            elif (
                                call_name in _TALIB_TUPLE_NDARRAY_FLOAT_RETURNS
                                and isinstance(t, cst.Tuple)
                                and len(t.elements) == _TALIB_TUPLE_NDARRAY_FLOAT_RETURNS[call_name]
                            ):
                                names: list[str] = []
                                for elem in t.elements:
                                    if (
                                        not isinstance(elem, cst.StarredElement)
                                        and isinstance(elem.value, cst.Name)
                                    ):
                                        names.append(elem.value.value)
                                if len(names) == len(t.elements):
                                    saw_talib = True
                                    for name in names:
                                        talib_vars[name] = "ndarray"
                    elif isinstance(small, cst.Return) and small.value is not None:
                        typ = _talib_return_expr_type(small.value, talib_vars)
                        if typ is not None:
                            returns.append(typ)
            elif isinstance(stmt, cst.If):
                for child in stmt.body.body:
                    scan_stmt(child)
                if stmt.orelse is not None:
                    if isinstance(stmt.orelse, cst.Else):
                        for child in stmt.orelse.body.body:
                            scan_stmt(child)
                    elif isinstance(stmt.orelse, cst.If):
                        scan_stmt(stmt.orelse)

        for stmt in original_node.body.body:
            scan_stmt(stmt)

        if not saw_talib or not returns:
            return updated_node
        inferred = _merge_talib_return_types(returns)
        if inferred is None or not _should_overwrite_talib_return(original_node.returns, inferred):
            return updated_node
        try:
            annot = cst.Annotation(annotation=cst.parse_expression(inferred))
        except cst.ParserSyntaxError:
            return updated_node
        self.modified = True
        return updated_node.with_changes(returns=annot)


def repair_talib_wrapper_return_types(
    proj_root: Path, files: Iterable[Path] | None = None
) -> int:
    changed = 0
    for py_file in _iter_project_py_files(proj_root, files):
        try:
            src = py_file.read_text(encoding="utf-8")
        except Exception:
            continue
        if "talib." not in src or "array" not in src:
            continue
        try:
            module = cst.parse_module(src)
            repairer = _TalibReturnRepairer()
            new_module = module.visit(repairer)
        except Exception:
            continue
        if repairer.modified and new_module.code != src:
            py_file.write_text(new_module.code, encoding="utf-8")
            changed += 1
    return changed


def apply_subclass_param_to_file(
    file_path: Path,
    func_name: str,
    params: dict[str, str],
) -> bool:
    """subclass param inference 결과를 실제 파일에 적용. 성공 여부 반환."""
    try:
        repair_invalid_callable_annotations_in_file(file_path)
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        annotator = _ParamAnnotator(func_name, params)
        new_src = module.visit(annotator).code
        if not annotator.written_params or new_src == src:
            return False
        file_path.write_text(new_src, encoding="utf-8")
        return True
    except Exception as e:
        print(f"    [subclass-param] failed to apply to {file_path.name}: {e}")
        return False


# ---------------------------------------------------------------------------
# Isolated stub annotation lock: LLM 결과를 pyrefly 재실행 후에도 복원
# ---------------------------------------------------------------------------


class _FuncAnnotReader(cst.CSTVisitor):
    """특정 함수의 현재 param+return annotation을 수집하는 visitor."""

    def __init__(self, func_path: str) -> None:
        parts = func_path.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func: str = parts[-1]
        self._class_stack: list[str] = []
        self.params: dict[str, str] = {}
        self.return_type: str | None = None
        self._done = False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        self._class_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if self._done or node.name.value != self._target_func:
            return not self._done
        if self._target_class is not None:
            if not self._class_stack or self._class_stack[-1] != self._target_class:
                return True
        self._done = True
        all_params = (
            list(node.params.posonly_params)
            + list(node.params.params)
            + list(node.params.kwonly_params)
        )
        if node.params.star_kwarg:
            all_params.append(node.params.star_kwarg)
        for param in all_params:
            if param.name.value in ("self", "cls") or param.annotation is None:
                continue
            try:
                ann_str = cst.Module(body=[
                    cst.SimpleStatementLine(body=[cst.Expr(value=param.annotation.annotation)])
                ]).code.strip()
                self.params[param.name.value] = ann_str
            except Exception:
                pass
        if node.returns is not None:
            try:
                self.return_type = cst.Module(body=[
                    cst.SimpleStatementLine(body=[cst.Expr(value=node.returns.annotation)])
                ]).code.strip()
            except Exception:
                pass
        return False  # target 내부 중첩 함수는 방문 불필요


def _read_function_annotations(file_path: Path, func_name: str) -> dict | None:
    """파일에서 함수의 현재 annotation 읽기. {"params": {name: type}, "return": type|None}"""
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        reader = _FuncAnnotReader(func_name)
        module.visit(reader)
        if not reader._done:
            return None
        return {"params": reader.params, "return": reader.return_type}
    except Exception:
        return None


def _apply_locked_annotation(file_path: Path, func_name: str, locked: dict) -> bool:
    """locked annotation을 파일에 강제 복원 (기존 annotation 덮어씀). 변경 여부 반환."""
    changed = False
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        locked_params = locked.get("params", {})
        locked_return = locked.get("return")
        if locked_params:
            annotator = _ParamAnnotator(
                func_name, locked_params,
                allow_overwrite=set(locked_params.keys()),
            )
            new_module = module.visit(annotator)
            if annotator.written_params:
                module = new_module
                changed = True
        if locked_return is not None:
            ret_annotator = _ReturnAnnotatorOverwrite(func_name, locked_return)
            new_module = module.visit(ret_annotator)
            if ret_annotator.written:
                module = new_module
                changed = True
        if changed:
            file_path.write_text(module.code, encoding="utf-8")
    except Exception as e:
        print(f"    [lock] failed to restore {file_path.name}: {e}")
    return changed


# ---------------------------------------------------------------------------
# aider
# ---------------------------------------------------------------------------


_STATIC_HINT_SOURCE_LABELS: dict[str, str] = {
    "from_callees": "callee",
    "from_external_callees": "external_callee",
    "from_callsites": "callsite",
    "from_isinstance": "isinstance",
    "from_user_alias": "user_alias",
    "from_member_attr": "member_attr",
    "from_receiver_method": "receiver_method",
    "from_name_pattern": "name_pattern",
    "from_dataclass": "dataclass",
}


def _format_static_hint_source(source: str) -> str:
    parts = [p for p in source.split("+") if p]
    labels = [_STATIC_HINT_SOURCE_LABELS.get(p, p.removeprefix("from_")) for p in parts]
    return "+".join(dict.fromkeys(labels)) if labels else "unknown"


def _static_hint_has_unknown(hint: BackwardInferenceResult) -> bool:
    return hint.hint_only or any(
        part.strip() == "Unknown"
        for part in hint.inferred_type.split("|")
    )


def _static_hint_has_invalid_type_text(hint: BackwardInferenceResult) -> bool:
    type_str = hint.inferred_type or ""
    return "\x00" in type_str or any(
        ord(ch) < 32 and ch not in {"\t", "\n", "\r"}
        for ch in type_str
    )


def _format_static_apply_debug(hint: BackwardInferenceResult) -> str:
    meta = [
        f"source={_format_static_hint_source(hint.source)}",
        f"call_sites={hint.call_site_count}",
        f"unknown={_static_hint_has_unknown(hint)}",
    ]
    if hint.richness_weight != 1.0:
        meta.append(f"richness_weight={hint.richness_weight:.2f}")
    return (
        f"{hint.param_name}: result={hint.inferred_type} "
        f"[{', '.join(meta)}]"
    )


def _format_static_hints(
    score: FunctionScore,
    include_hints: bool = True,
    annotated_params: set[str] | None = None,
) -> str:
    lines = []
    annotated_params = annotated_params or set()
    if include_hints and score.backward_hints:
        hints = [
            h for h in score.backward_hints
            if h.param_name not in annotated_params
            and not _is_static_excluded_param_name(h.param_name)
            and not _static_hint_has_invalid_type_text(h)
        ]
        if hints:
            lines.append("Static analysis candidate hints (use as reference; verify before annotating):")
            for h in hints:
                meta = [f"source={_format_static_hint_source(h.source)}"]
                if _static_hint_has_unknown(h):
                    meta.append("Unknown present")
                meta.append(f"{h.call_site_count} call site(s)")
                lines.append(
                    f"  - {h.param_name}: candidate type {h.inferred_type}"
                    f"  [{', '.join(meta)}]"
                )
    if score.cascade_paths:
        lines.append(f"Annotating this function will unlock {score.cascade_count} downstream function(s):")
        for p in list(score.cascade_paths)[:5]:
            lines.append(f"  - {p}")
        if score.cascade_count > 5:
            lines.append(f"  ... and {score.cascade_count - 5} more")
    return "\n".join(lines) if lines else NO_HINTS_MSG


def _iter_module_level_stmts(stmts: list) -> "Iterator[_ast_mod.stmt]":
    """module-level statement를 if/else/try/with 안까지 재귀적으로 순회.
    FunctionDef/ClassDef 내부는 들어가지 않는다."""
    for node in stmts:
        yield node
        if isinstance(node, _ast_mod.If):
            yield from _iter_module_level_stmts(node.body)
            yield from _iter_module_level_stmts(node.orelse)
        elif isinstance(node, _ast_mod.Try):
            yield from _iter_module_level_stmts(node.body)
            for h in node.handlers:
                yield from _iter_module_level_stmts(h.body)
            yield from _iter_module_level_stmts(node.orelse)
            yield from _iter_module_level_stmts(node.finalbody)
        elif isinstance(node, _ast_mod.With):
            yield from _iter_module_level_stmts(node.body)


def _get_func_line_range(
    tree: _ast_mod.Module,
    func_path: str,
) -> tuple[int, int] | None:
    """AST에서 func_path("ClassName.method" 또는 "func_name")의 (start_line, end_line) 반환.
    1-indexed, inclusive."""
    parts = func_path.split(".", 1)
    if len(parts) == 2:
        class_name, method_name = parts[0], parts[1]
        for node in _ast_mod.walk(tree):
            if isinstance(node, _ast_mod.ClassDef) and node.name == class_name:
                for item in node.body:
                    if (
                        isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef))
                        and item.name == method_name
                    ):
                        start = item.decorator_list[0].lineno if item.decorator_list else item.lineno
                        return start, item.end_lineno
    else:
        func_name = parts[0]
        for node in _iter_module_level_stmts(tree.body):
            if (
                isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef))
                and node.name == func_name
            ):
                start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
                return start, node.end_lineno
    return None


def _get_import_lines(tree: _ast_mod.Module, source_lines: list[str]) -> list[str]:
    """최상위 import/from-import 블록의 소스 라인들 반환."""
    result: list[str] = []
    for node in tree.body:
        if isinstance(node, (_ast_mod.Import, _ast_mod.ImportFrom)):
            # end_lineno may be None for old Pythons, but Python 3.8+ always has it
            start = node.lineno - 1
            end = (node.end_lineno or node.lineno)
            result.extend(source_lines[start:end])
        elif isinstance(node, _ast_mod.Expr) and isinstance(node.value, _ast_mod.Constant):
            # module-level docstring — skip
            continue
        else:
            # stop at first non-import top-level statement
            break
    # Also collect any later top-level imports scattered after other code
    # (common in Python files). Use a separate pass.
    extra: list[str] = []
    seen_non_import = False
    for node in tree.body:
        if isinstance(node, (_ast_mod.Import, _ast_mod.ImportFrom)):
            if seen_non_import:
                start = node.lineno - 1
                end = (node.end_lineno or node.lineno)
                extra.extend(source_lines[start:end])
        elif isinstance(node, _ast_mod.Expr) and isinstance(node.value, _ast_mod.Constant):
            continue
        else:
            seen_non_import = True
    # Deduplicate while preserving order
    seen: set[str] = set()
    combined: list[str] = []
    for line in result + extra:
        if line not in seen:
            seen.add(line)
            combined.append(line)
    return combined


def _func_sig_from_annotated(pp: "ProjectPath", annotated_sigs: dict) -> str | None:
    """annotated_sigs에서 FunctionSignature를 찾아 'def func(...) -> ...: ...' 형태로 반환.
    returns annotation이 없으면 None."""
    sig = annotated_sigs.get(pp)
    if sig is None or sig.returns is None:
        return None
    # Build a synthetic signature string using libcst
    try:
        ret_str = cst.Module(body=[
            cst.SimpleStatementLine(body=[cst.Expr(value=sig.returns.annotation)])
        ]).code.strip()
        func_name = pp.path.split(".")[-1]
        # Collect param strings (FunctionSignature.params is dict[str, cst.Annotation | None])
        param_parts: list[str] = []
        for param_name, annot in (sig.params or {}).items():
            if annot is None:
                param_parts.append(param_name)
            else:
                try:
                    ann_str = cst.Module(body=[
                        cst.SimpleStatementLine(body=[cst.Expr(value=annot.annotation)])
                    ]).code.strip()
                    param_parts.append(f"{param_name}: {ann_str}")
                except Exception:
                    param_parts.append(param_name)
        params_str = ", ".join(param_parts)
        return f"def {func_name}({params_str}) -> {ret_str}: ..."
    except Exception:
        return None


def _get_return_obj_attrs(
    func_node: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef",
) -> "dict[str, set[str]]":
    """return 문에서 `obj.attr` 패턴을 추출 → {obj_name: {attr_name, ...}}.

    예: `return visitor.builtin_type_calls` → {"visitor": {"builtin_type_calls"}}
    """
    result: dict[str, set[str]] = {}
    for node in _ast_mod.walk(func_node):
        if isinstance(node, _ast_mod.Return) and node.value is not None:
            val = node.value
            if isinstance(val, _ast_mod.Attribute) and isinstance(val.value, _ast_mod.Name):
                result.setdefault(val.value.id, set()).add(val.attr)
    return result


def _get_local_class_instances(
    func_node: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef",
) -> "dict[str, str]":
    """함수 body에서 `var = ClassName(...)` 패턴 → {var_name: class_name}.

    예: `visitor = Visitor(...)` → {"visitor": "Visitor"}
    """
    result: dict[str, str] = {}
    for node in _ast_mod.walk(func_node):
        if isinstance(node, _ast_mod.Assign):
            if isinstance(node.value, _ast_mod.Call) and isinstance(node.value.func, _ast_mod.Name):
                cls_name = node.value.func.id
                for target in node.targets:
                    if isinstance(target, _ast_mod.Name):
                        result[target.id] = cls_name
        elif isinstance(node, _ast_mod.AnnAssign):
            if (
                node.value is not None
                and isinstance(node.value, _ast_mod.Call)
                and isinstance(node.value.func, _ast_mod.Name)
                and isinstance(node.target, _ast_mod.Name)
            ):
                result[node.target.id] = node.value.func.id
    return result


def _is_func_fully_annotated(tree: _ast_mod.Module, func_path: str) -> bool:
    """AST에서 함수가 fully annotated인지 확인.

    Python 관례 수신자 파라미터만 annotation 없어도 OK:
      - 인스턴스 메서드 첫 번째 인자 `self`
      - @classmethod 첫 번째 인자 `cls`
    kwonlyargs의 `cls`나 모듈 레벨 함수의 `cls`는 타입 추론 대상으로 취급.
    """
    parts = func_path.split(".", 1)
    func_node: _ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef | None = None
    if len(parts) == 2:
        cls_name, method_name = parts
        for node in _ast_mod.walk(tree):
            if isinstance(node, _ast_mod.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and item.name == method_name:
                        func_node = item
                        break
    else:
        for node in tree.body:
            if isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and node.name == parts[0]:
                func_node = node
                break
    if func_node is None or func_node.returns is None:
        return False

    # 관례 수신자: 첫 번째 positional arg이고 이름이 self 또는 (classmethod면) cls
    first_positional = (func_node.args.args or func_node.args.posonlyargs)
    is_classmethod = any(
        (isinstance(d, _ast_mod.Name) and d.id == "classmethod")
        or (isinstance(d, _ast_mod.Attribute) and d.attr == "classmethod")
        for d in func_node.decorator_list
    )
    convention_arg: str | None = None
    if first_positional:
        name = first_positional[0].arg
        if name == "self" or (name == "cls" and is_classmethod):
            convention_arg = name

    args = func_node.args
    for arg in args.args + args.posonlyargs + args.kwonlyargs:
        if arg.arg == convention_arg:
            continue
        if arg.annotation is None:
            return False
    if args.vararg and args.vararg.arg != convention_arg and args.vararg.annotation is None:
        return False
    if args.kwarg and args.kwarg.arg != convention_arg and args.kwarg.annotation is None:
        return False
    return True


def _func_sig_stub(
    source_lines: list[str],
    func_path: str,
    tree: _ast_mod.Module,
) -> str | None:
    """함수의 def 시그니처 줄(들)만 추출하고 바디를 ... 으로 치환.

    multi-line 시그니처(파라미터가 여러 줄에 걸친 경우)도 처리한다.
    """
    parts = func_path.split(".", 1)
    func_node: _ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef | None = None
    if len(parts) == 2:
        cls_name, method_name = parts
        for node in _ast_mod.walk(tree):
            if isinstance(node, _ast_mod.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and item.name == method_name:
                        func_node = item
                        break
    else:
        for node in tree.body:
            if isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and node.name == parts[0]:
                func_node = node
                break
    if func_node is None or not func_node.body:
        return None
    # 시그니처: 데코레이터(있으면)부터 body 첫 statement 직전 줄까지
    sig_start = func_node.decorator_list[0].lineno if func_node.decorator_list else func_node.lineno
    sig_end = func_node.body[0].lineno - 1
    sig_lines = source_lines[sig_start - 1 : sig_end]
    if not sig_lines:
        return None
    indent = len(sig_lines[0]) - len(sig_lines[0].lstrip())
    return "".join(sig_lines).rstrip() + "\n" + " " * (indent + 4) + "..."


def _get_func_self_attr_names(
    func_node: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef",
) -> set[str]:
    """첫 번째 파라미터(self/cls)를 통해 접근하는 모든 attr 이름을 반환."""
    args = func_node.args
    first_args = args.args or args.posonlyargs
    if not first_args:
        return set()
    self_name = first_args[0].arg
    return {
        n.attr
        for n in _ast_mod.walk(func_node)
        if (
            isinstance(n, _ast_mod.Attribute)
            and isinstance(n.value, _ast_mod.Name)
            and n.value.id == self_name
        )
    }


def _build_prune_sets(
    tree: "_ast_mod.Module",
    target_proj_path: "ProjectPath",
    ua: "UsageAnalysis",
) -> tuple[set[str], set[str]]:
    """BFS로 각 함수의 body 표시 여부 결정.

    Rules:
      - Target: 항상 show_body
      - Target의 callee: fully-annotated → show_stub, 아니면 show_body + 재귀
      - Target의 caller(callsite): 항상 show_body, 재귀 (rule 2)
      - 큐에 있는 함수에 대해:
          · callee: annotated → show_stub, 아니면 show_body + 재귀 (rule 3)
          · caller: 해당 함수가 unannotated일 때만 show_body + 재귀 (rule 3-2)
      - Target이 class method면 __init__은 항상 show_body

    Returns:
        (show_body, show_stub) — 함수 경로 문자열 집합 ("func" or "Class.method")
    """
    from collections import deque

    target_path = target_proj_path.path
    target_module = target_proj_path.module
    target_parts = target_path.split(".", 1)
    target_class: "str | None" = target_parts[0] if len(target_parts) == 2 else None

    # target이 class method면 self.attrs를 수집 (annotated callee의 sharing 판단에 사용)
    target_self_attrs: "set[str]" = set()
    if target_class is not None:
        for _cls in _ast_mod.walk(tree):
            if isinstance(_cls, _ast_mod.ClassDef) and _cls.name == target_class:
                for _st in _cls.body:
                    if (
                        isinstance(_st, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef))
                        and _st.name == target_parts[1]
                    ):
                        target_self_attrs = _get_func_self_attr_names(_st)
                        break
                break

    def _shares_target_self_attrs(path: str) -> bool:
        """path (Class.method)이 target과 같은 클래스이고 self.attr을 공유하는지."""
        pp = path.split(".", 1)
        if len(pp) != 2 or pp[0] != target_class:
            return False
        cls_name, method_name = pp
        for _cls in _ast_mod.walk(tree):
            if isinstance(_cls, _ast_mod.ClassDef) and _cls.name == cls_name:
                for _st in _cls.body:
                    if (
                        isinstance(_st, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef))
                        and _st.name == method_name
                    ):
                        return bool(_get_func_self_attr_names(_st) & target_self_attrs)
                break
        return False

    show_body: set[str] = {target_path}
    show_stub: set[str] = set()
    visited: set[str] = {target_path}
    queue: "deque[str]" = deque()

    def same_module_func(np: "ProjectPath") -> bool:
        return np.module == target_module and np.path != target_path

    def add_callee(np: "ProjectPath") -> None:
        if not same_module_func(np):
            return
        path = np.path
        if path in visited:
            return
        if _get_func_line_range(tree, path) is None:
            return  # 함수가 아닌 심볼 (변수 등) skip
        visited.add(path)
        if _is_func_fully_annotated(tree, path):
            # annotated callee라도 target과 같은 클래스에서 self.attr을 공유하면
            # member variable 타입 컨텍스트를 위해 body 포함
            if target_self_attrs and _shares_target_self_attrs(path):
                show_body.add(path)
                queue.append(path)
            else:
                show_stub.add(path)
        else:
            show_body.add(path)
            queue.append(path)

    def add_caller(np: "ProjectPath") -> None:
        if not same_module_func(np):
            return
        path = np.path
        if path in visited:
            return
        if _get_func_line_range(tree, path) is None:
            return
        visited.add(path)
        show_body.add(path)
        queue.append(path)

    # Seed: target의 callees
    for usage in ua.user2used.get(target_proj_path, []):
        add_callee(usage.used)

    # Seed: target의 callers — 항상 body 포함 (rule 2)
    for usage in ua.used2user.get(target_proj_path, []):
        add_caller(usage.user)

    # BFS
    while queue:
        path = queue.popleft()
        path_pp = ProjectPath(target_module, path)
        is_annotated = _is_func_fully_annotated(tree, path)

        # callee 추가 (항상)
        for usage in ua.user2used.get(path_pp, []):
            add_callee(usage.used)

        # caller 추가: unannotated일 때만 (rule 3-2)
        if not is_annotated:
            for usage in ua.used2user.get(path_pp, []):
                add_caller(usage.user)

    # target이 class method면:
    # 1) __init__ 항상 show_body
    # 2) 같은 클래스에서 self.attr을 공유하는 모든 메서드 → show_body
    #    (usage graph에 없는 sibling도 포함 — is_complete 등)
    if target_class is not None:
        init_path = f"{target_class}.__init__"
        if init_path != target_path and init_path not in visited:
            if _get_func_line_range(tree, init_path) is not None:
                show_body.add(init_path)
                visited.add(init_path)

    # context에 포함된 class method가 있으면 해당 클래스의 __init__도 show_body에 추가.
    # target이 module-level 함수여도 callee/caller가 class method이면 self._attr 컨텍스트를 위해 필요.
    for _p in list(show_body) + list(show_stub):
        _pp = _p.split(".", 1)
        if len(_pp) != 2:
            continue
        _cls_name, _method_name = _pp
        if _method_name == "__init__":
            continue
        _init_p = f"{_cls_name}.__init__"
        if _init_p not in visited and _get_func_line_range(tree, _init_p) is not None:
            show_body.add(_init_p)
            visited.add(_init_p)

    # target과 self.attr을 공유하는 sibling 메서드를 show_body에 추가.
    # 루프 밖에 배치: target이 __init__일 때도 동작해야 함
    # (루프 안에 두면 _method_name=="__init__" continue로 건너뜀)
    if target_self_attrs and target_class is not None:
        for _cls in _ast_mod.walk(tree):
            if isinstance(_cls, _ast_mod.ClassDef) and _cls.name == target_class:
                for _st in _cls.body:
                    if not isinstance(
                        _st, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)
                    ):
                        continue
                    mpath = f"{target_class}.{_st.name}"
                    if mpath == target_path or mpath in visited:
                        continue
                    if _get_func_self_attr_names(_st) & target_self_attrs:
                        visited.add(mpath)
                        show_body.add(mpath)
                break

    return show_body, show_stub


class _BodyPruner(cst.CSTTransformer):
    """전체 파일 소스에서 함수 body를 선택적으로 pruning하는 CST transformer.

    - show_body: body 그대로 유지
    - show_stub: body를 `...`으로 교체
    - 모듈 레벨 함수이면서 둘 다 아닌 경우: 완전 제거 (rule 4)
    - 클래스 내 메서드이면서 둘 다 아닌 경우: stub으로 변환 (rule 6)
    """

    def __init__(self, show_body: set[str], show_stub: set[str]) -> None:
        super().__init__()
        self._show_body = show_body
        self._show_stub = show_stub
        self._class_stack: list[str] = []
        self._func_depth = 0

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(
        self, original: cst.ClassDef, updated: cst.ClassDef
    ) -> "cst.BaseStatement":
        self._class_stack.pop()
        return updated

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._func_depth += 1
        return True

    def leave_FunctionDef(
        self, original: cst.FunctionDef, updated: cst.FunctionDef
    ) -> "cst.BaseStatement | cst.RemovalSentinel":
        self._func_depth -= 1

        # 중첩 함수는 부모 body 결정에 맡김
        if self._func_depth > 0:
            return updated

        func_name = updated.name.value
        func_path = (
            f"{self._class_stack[-1]}.{func_name}"
            if self._class_stack
            else func_name
        )

        if func_path in self._show_body:
            return updated  # 전체 body 유지

        # show_stub이거나 클래스 메서드 → stub
        if func_path in self._show_stub or self._class_stack:
            return self._to_stub(updated)

        # 모듈 레벨 무관 함수 → 완전 제거
        return cst.RemovalSentinel.REMOVE

    @staticmethod
    def _to_stub(node: cst.FunctionDef) -> cst.FunctionDef:
        """함수 body를 `...`으로 교체 (decorator 유지)."""
        body = node.body
        if isinstance(body, cst.IndentedBlock):
            stub_body = body.with_changes(
                body=[cst.SimpleStatementLine(body=[cst.Expr(value=cst.Ellipsis())])]
            )
        else:
            stub_body = cst.SimpleStatementLine(
                body=[cst.Expr(value=cst.Ellipsis())]
            )
        return node.with_changes(body=stub_body)


def _is_type_alias_stmt(stmt: "_ast_mod.stmt", name: str) -> "str | None":
    """stmt가 name의 TypeAlias 정의이면 'name = <rhs>' 문자열 반환, 아니면 None."""
    if (isinstance(stmt, _ast_mod.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], _ast_mod.Name)
            and stmt.targets[0].id == name):
        try:
            rhs = _ast_mod.unparse(stmt.value)
            # RHS가 타입 표현식인지 휴리스틱 확인
            if any(kw in rhs for kw in (
                "Union", "Optional", "Literal", "Callable", "Tuple",
                "List", "Dict", "Set", "Sequence", "Iterable", "|",
                "typing.", "Type[",
            )):
                return f"{name} = {rhs}"
        except Exception:
            pass
    elif (isinstance(stmt, _ast_mod.AnnAssign)
            and isinstance(stmt.target, _ast_mod.Name)
            and stmt.target.id == name
            and stmt.value is not None):
        try:
            ann = _ast_mod.unparse(stmt.annotation)
            # TypeAlias 또는 typing.TypeAlias annotation
            if "TypeAlias" in ann:
                return f"{name}: {ann} = {_ast_mod.unparse(stmt.value)}"
        except Exception:
            pass
    # Python 3.12+ type alias statement
    if hasattr(_ast_mod, "TypeAlias") and isinstance(stmt, _ast_mod.TypeAlias):  # type: ignore[attr-defined]
        try:
            if stmt.name.id == name:  # type: ignore[attr-defined]
                return f"type {name} = {_ast_mod.unparse(stmt.value)}"
        except Exception:
            pass
    return None


def _collect_imported_type_aliases(
    file_path: Path,
    tree: "_ast_mod.Module",
    ua: "UsageAnalysis",
) -> str:
    """파일에서 import된 이름 중 실제 TypeAlias인 것의 정의를 수집해 반환.

    소스 모듈에서 top-level TypeAlias 정의(X = Union[...], X: TypeAlias = ...)인지
    확인해서 포함 여부 결정 — 네이밍 규칙 없이 정의 기반으로만 판단.
    """
    proj = getattr(ua, "project", None) or getattr(ua, "proj", None)
    if proj is None:
        return ""

    # 현재 파일의 모듈 prefix 파악 (상대 import 해석용)
    file_module_prefix = ""
    for mod_name, rel in proj.module2src_file.items():
        try:
            if (proj.root_dir / rel).resolve() == file_path.resolve():
                parts = mod_name.rsplit(".", 1)
                file_module_prefix = parts[0] if len(parts) == 2 else ""
                break
        except Exception:
            pass

    # from X import A, B → {name: abs_module}
    import_origins: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, _ast_mod.ImportFrom) or not node.module:
            continue
        if node.level and node.level > 0 and file_module_prefix:
            parts = file_module_prefix.split(".")
            parent = ".".join(parts[:max(0, len(parts) - (node.level - 1))])
            abs_module = f"{parent}.{node.module}" if parent else node.module
        else:
            abs_module = node.module
        for alias in node.names:
            iname = alias.asname or alias.name
            import_origins[iname] = abs_module

    if not import_origins:
        return ""

    # 소스 파일 캐시 (같은 모듈 여러 이름 import 시 재파싱 방지)
    src_tree_cache: dict[str, "_ast_mod.Module"] = {}

    defs: list[str] = []
    for name, mod_dotted in import_origins.items():
        if mod_dotted in src_tree_cache:
            src_tree_mod = src_tree_cache[mod_dotted]
        else:
            src_file: Path | None = None
            for mod_name, rel in proj.module2src_file.items():
                if mod_name == mod_dotted:
                    candidate = proj.root_dir / rel
                    if candidate.exists():
                        src_file = candidate
                    break
            if src_file is None:
                src_tree_cache[mod_dotted] = None  # type: ignore[assignment]
                continue
            try:
                src_text = src_file.read_text(encoding="utf-8", errors="replace")
                src_tree_mod = _ast_mod.parse(src_text)
                src_tree_cache[mod_dotted] = src_tree_mod
            except Exception:
                src_tree_cache[mod_dotted] = None  # type: ignore[assignment]
                continue

        if src_tree_mod is None:
            continue

        for stmt in _iter_module_level_stmts(src_tree_mod.body):
            def_line = _is_type_alias_stmt(stmt, name)
            if def_line:
                defs.append(def_line)
                break

    if not defs:
        return ""
    # This block is written into the temporary filtered-context .py file, so
    # keep it valid Python. The comments also tell the LLM that these aliases
    # are contextual facts, not source definitions to move or edit.
    lines = [
        "# ----",
        "# Additional type alias information (not source code)",
        "# These alias names are already imported/available in this file; "
        "use them directly in annotations when appropriate.",
    ]
    lines.extend(f"# {line}" for line in defs)
    lines.append("# ----")
    return "\n" + "\n".join(lines)


def build_filtered_context(
    file_path: Path,
    target_proj_path: "ProjectPath",
    ua: "UsageAnalysis",
    annotated_sigs: dict,
) -> str:
    """전체 파일에서 관련 없는 body를 pruning해 LLM 컨텍스트를 생성.

    Algorithm:
      1. BFS로 show_body / show_stub 집합 결정 (_build_prune_sets)
      2. CST transformer로 원본 파일에서 body를 선택적으로 제거 (_BodyPruner)

    Args:
        file_path: 대상 함수가 있는 실제 .py 파일 경로 (절대 경로).
        target_proj_path: 대상 함수의 ProjectPath (.module, .path 보유).
        ua: UsageAnalysis 인스턴스.
        annotated_sigs: {ProjectPath: FunctionSignature} — annotated 함수 시그니처 맵.

    Returns:
        LLM 컨텍스트로 사용할 Python 소스 문자열.
    """
    try:
        source = file_path.read_text(encoding="utf-8")
    except Exception:
        return ""

    try:
        tree = _ast_mod.parse(source)
    except SyntaxError:
        return source  # fallback: full file

    if _get_func_line_range(tree, target_proj_path.path) is None:
        return source  # target 함수를 찾을 수 없으면 전체 파일 반환

    # BFS로 show_body/show_stub 결정
    show_body, show_stub = _build_prune_sets(tree, target_proj_path, ua)

    # CST로 pruning 적용
    try:
        cst_tree = cst.parse_module(source)
        pruner = _BodyPruner(show_body, show_stub)
        pruned = cst_tree.visit(pruner)
        pruned_code = pruned.code
    except Exception:
        return source

    # import된 타입 alias 정의를 context 끝에 추가 (보조 정보)
    alias_block = _collect_imported_type_aliases(file_path, tree, ua)
    if alias_block:
        pruned_code = pruned_code.rstrip() + "\n\n" + alias_block + "\n"
    return pruned_code


def _ast_stmt_to_stub(stmt: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef") -> "_ast_mod.stmt":
    stub = _ast_mod.AsyncFunctionDef(**stmt.__dict__) if isinstance(stmt, _ast_mod.AsyncFunctionDef) else _ast_mod.FunctionDef(**stmt.__dict__)
    stub.body = [_ast_mod.Expr(value=_ast_mod.Constant(value=Ellipsis))]
    return _ast_mod.fix_missing_locations(stub)


def _ast_node_mentions_self_attrs(node: "_ast_mod.AST", attrs: set[str]) -> bool:
    if not attrs:
        return False
    for child in _ast_mod.walk(node):
        if (
            isinstance(child, _ast_mod.Attribute)
            and child.attr in attrs
            and isinstance(child.value, _ast_mod.Name)
            and child.value.id == "self"
        ):
            return True
    return False


def _prune_stmt_to_self_attrs(stmt: "_ast_mod.stmt", attrs: set[str]) -> "_ast_mod.stmt | None":
    if isinstance(stmt, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef, _ast_mod.ClassDef)):
        return None
    if not _ast_node_mentions_self_attrs(stmt, attrs):
        return None
    updated = _copy_mod.deepcopy(stmt)

    def prune_list(items: list["_ast_mod.stmt"]) -> list["_ast_mod.stmt"]:
        pruned = [_prune_stmt_to_self_attrs(item, attrs) for item in items]
        kept = [item for item in pruned if item is not None]
        return kept or [_ast_mod.Expr(value=_ast_mod.Constant(value=Ellipsis))]

    for field in ("body", "orelse", "finalbody"):
        value = getattr(updated, field, None)
        if isinstance(value, list):
            setattr(updated, field, prune_list(value))
    handlers = getattr(updated, "handlers", None)
    if isinstance(handlers, list):
        for handler in handlers:
            if hasattr(handler, "body"):
                handler.body = prune_list(handler.body)
    return _ast_mod.fix_missing_locations(updated)


def _function_with_self_attr_body(
    func: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef",
    attrs: set[str],
) -> "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef":
    updated = _copy_mod.deepcopy(func)
    body = [_prune_stmt_to_self_attrs(stmt, attrs) for stmt in func.body]
    kept = [stmt for stmt in body if stmt is not None]
    updated.body = kept or [_ast_mod.Expr(value=_ast_mod.Constant(value=Ellipsis))]
    return _ast_mod.fix_missing_locations(updated)


def _external_symbol_context(
    file_path: Path,
    func_path: str,
    *,
    signature_only: bool = False,
    focus_self_attrs: bool = False,
) -> str:
    """Return a compact source snippet for an external related function.

    For class methods, preserve class-level facts, __init__, the selected method,
    and self-attr-sharing sibling methods. Other methods are kept as stubs so the
    LLM can see the class surface without pulling the entire file. When
    signature_only is requested, each included function is checked independently;
    only fully annotated function bodies are stubbed. When focus_self_attrs is
    requested, included method bodies are pruned to statements mentioning the
    selected method's self attributes.
    """
    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        tree = _ast_mod.parse(source)
    except Exception:
        return ""

    parts = func_path.rsplit(".", 1)
    if len(parts) == 1:
        target = parts[0]
        for stmt in tree.body:
            if isinstance(stmt, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and stmt.name == target:
                try:
                    node = _ast_stmt_to_stub(stmt) if signature_only and _is_func_fully_annotated(tree, func_path) else stmt
                    return _ast_mod.unparse(node)
                except Exception:
                    return ""
        return ""

    cls_name, method_name = parts[-2], parts[-1]
    for stmt in tree.body:
        if not isinstance(stmt, _ast_mod.ClassDef) or stmt.name != cls_name:
            continue
        target_node = None
        for item in stmt.body:
            if isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)) and item.name == method_name:
                target_node = item
                break
        if target_node is None:
            return ""
        target_attrs = _get_func_self_attr_names(target_node)
        new_body: list[_ast_mod.stmt] = []
        for item in stmt.body:
            if isinstance(item, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)):
                if focus_self_attrs:
                    include_body = item.name in {method_name, "__init__"}
                else:
                    include_body = (
                        item.name == method_name
                        or item.name == "__init__"
                        or bool(target_attrs and (_get_func_self_attr_names(item) & target_attrs))
                    )
                item_path = f"{cls_name}.{item.name}"
                stub_body = (
                    not include_body
                    or (signature_only and _is_func_fully_annotated(tree, item_path))
                )
                if stub_body:
                    new_body.append(_ast_stmt_to_stub(item))
                elif focus_self_attrs and target_attrs:
                    new_body.append(_function_with_self_attr_body(item, target_attrs))
                else:
                    new_body.append(item)
            elif isinstance(item, (_ast_mod.Assign, _ast_mod.AnnAssign, _ast_mod.AugAssign, _ast_mod.Expr)):
                new_body.append(item)
        if not new_body:
            new_body = [_ast_mod.Pass()]
        cls = _ast_mod.ClassDef(
            name=stmt.name,
            bases=stmt.bases,
            keywords=stmt.keywords,
            body=new_body,
            decorator_list=stmt.decorator_list,
            type_params=getattr(stmt, "type_params", []),
        ) if hasattr(_ast_mod.ClassDef, "_fields") and "type_params" in getattr(_ast_mod.ClassDef, "_fields", ()) else _ast_mod.ClassDef(
            name=stmt.name,
            bases=stmt.bases,
            keywords=stmt.keywords,
            body=new_body,
            decorator_list=stmt.decorator_list,
        )
        try:
            return _ast_mod.unparse(_ast_mod.fix_missing_locations(cls))
        except Exception:
            return ""
    return ""


@dataclass(frozen=True)
class _ContextEdge:
    relation: str
    user: "ProjectPath"
    used: "ProjectPath"
    certainty: str


def _usage_certainty_label(edge: "_ContextEdge") -> str:
    return edge.certainty


def _edge_related_path(edge: "_ContextEdge", target_proj_path: "ProjectPath") -> "ProjectPath":
    if edge.relation in {"callee", "typed-callee", "potential-callee", "caller-callee", "typed-caller-callee"}:
        return edge.used
    return edge.user


def _initial_local_var_types_for_func(func: "PythonFunction") -> dict[str, str]:
    initial: dict[str, str] = {}
    if (
        func.parent_class is not None
        and any(get_decorator_name(dec) == "classmethod" for dec in func.tree.decorators)
        and func.tree.params.params
        and func.tree.params.params[0].name.value == "cls"
    ):
        class_name = func.parent_class.path.split(".")[-1]
        initial["cls"] = f"type[{class_name}]"
    sig = func.get_signature()
    for name, annot in sig.params.items():
        if annot is not None:
            try:
                initial[name] = _CST_CODEGEN_MODULE.code_for_node(annot.annotation).strip()
            except Exception:
                pass
    return initial


def _resolve_local_var_method_call_for_context(
    func_expr: cst.BaseExpression,
    module_name: str,
    local_vars: dict[str, str],
    ua: "UsageAnalysis",
) -> "ProjectPath | None":
    if not (
        isinstance(func_expr, cst.Attribute)
        and isinstance(func_expr.value, cst.Name)
        and isinstance(func_expr.attr, cst.Name)
    ):
        return None
    var_name = func_expr.value.value
    if var_name in {"self", "cls"}:
        return None
    var_type = local_vars.get(var_name)
    if not var_type or var_type.startswith(_MODULE_DICT_SENTINEL):
        return None
    if var_type.endswith(".__init__"):
        var_type = var_type[: -len(".__init__")]
    method_name = func_expr.attr.value
    virtual_qname = f"{var_type}.{method_name}"
    local_path = ProjectPath(module_name, virtual_qname)
    if local_path in ua.path2elem:
        return local_path
    for abs_p in to_abs_import_path(module_name, virtual_qname):
        segs = split_import_path(abs_p)
        callee = ua.ns_hier.resolve_path(segs)
        if callee and callee in ua.path2elem:
            return callee
    return None


def _typed_resolved_callees_for_func(
    func_path: "ProjectPath",
    ua: "UsageAnalysis",
    typed_engine: "BackwardInferenceEngine | None",
) -> list["ProjectPath"]:
    if typed_engine is None:
        return []
    func = ua.path2elem.get(func_path)
    if not isinstance(func, PythonFunction):
        return []
    ma = ua.mod2analysis.get(func_path.module)
    if ma is None:
        return []
    vt = _LocalVarTypeTracker(ma.module_dict_map, initial_var_types=_initial_local_var_types_for_func(func))
    try:
        func.tree.body.visit(vt)
    except Exception:
        pass
    finder = _CallFinder(include_nested=True)
    try:
        func.tree.body.visit(finder)
    except Exception:
        return []
    class_path = func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None
    resolved: list[ProjectPath] = []
    seen: set[ProjectPath] = set()
    for call_node in finder.calls:
        callee = _resolve_local_var_method_call_for_context(
            call_node.func, func_path.module, vt.var_types, ua
        )
        if callee is None:
            try:
                callee = typed_engine._resolve_call_expr(
                    call_node.func,
                    ma,
                    func_path.module,
                    class_path=class_path,
                    local_vars=vt.var_types,
                )
            except Exception:
                callee = None
        if callee is None or callee not in ua.path2elem or callee in seen:
            continue
        seen.add(callee)
        resolved.append(callee)
    return resolved


def _collect_typed_context_edges(
    target_proj_path: "ProjectPath",
    ua: "UsageAnalysis",
    typed_engine: "BackwardInferenceEngine | None",
    max_items: int,
) -> list["_ContextEdge"]:
    if typed_engine is None:
        return []
    edges: list[_ContextEdge] = []
    seen: set[tuple[str, ProjectPath, ProjectPath]] = set()

    def add(relation: str, user: ProjectPath, used: ProjectPath) -> None:
        if len(edges) >= max_items:
            return
        key = (relation, user, used)
        if key in seen:
            return
        seen.add(key)
        edges.append(_ContextEdge(relation, user, used, "typed_certain"))

    # 1) Re-resolve target's outgoing calls with receiver/local variable types.
    for callee in _typed_resolved_callees_for_func(target_proj_path, ua, typed_engine):
        if callee != target_proj_path:
            add("typed-callee", target_proj_path, callee)

    # 2) Promote uncertain callers of this target when typed call resolution points
    # exactly to the target. UsageAnalysis already gives us a bounded candidate
    # set via same method-name potential edges.
    typed_callers: list[ProjectPath] = []
    candidate_callers = {u.user for u in ua.used2user.get(target_proj_path, []) if not getattr(u, "is_certain", False)}
    for caller in sorted(candidate_callers, key=str):
        callees = _typed_resolved_callees_for_func(caller, ua, typed_engine)
        if target_proj_path in callees:
            add("typed-caller", caller, target_proj_path)
            typed_callers.append(caller)

    # 3) For typed callers, include their other typed-resolved callees as
    # caller-callee context. This captures the caller's local flow without
    # globally mutating UsageAnalysis.
    for caller in typed_callers:
        for downstream in _typed_resolved_callees_for_func(caller, ua, typed_engine):
            if downstream != target_proj_path:
                add("typed-caller-callee", caller, downstream)
    return edges


def _collect_project_context_edges(
    target_proj_path: "ProjectPath",
    ua: "UsageAnalysis",
    max_items: int = 12,
    typed_engine: "BackwardInferenceEngine | None" = None,
    enable_typed_edges: bool = False,
) -> list["_ContextEdge"]:
    """Collect caller/callee relations for project-filtered LLM context.

    Certain UsageAnalysis edges come first. In the direct LLM mode, typed_certain
    edges are added by re-resolving call expressions with local receiver types.
    Potential attr edges remain a capped fallback.
    """
    selected: list[_ContextEdge] = []
    seen: set[tuple[str, ProjectPath, ProjectPath]] = set()

    def add(edge: _ContextEdge) -> None:
        if len(selected) >= max_items:
            return
        key = (edge.relation, edge.user, edge.used)
        if key in seen:
            return
        seen.add(key)
        selected.append(edge)

    certain_callees = [u for u in ua.user2used.get(target_proj_path, []) if getattr(u, "is_certain", False)]
    certain_callers = [u for u in ua.used2user.get(target_proj_path, []) if getattr(u, "is_certain", False)]
    for usage in certain_callees:
        add(_ContextEdge("callee", usage.user, usage.used, "certain"))
    for usage in certain_callers:
        add(_ContextEdge("caller", usage.user, usage.used, "certain"))
    for caller_usage in certain_callers:
        caller = caller_usage.user
        for downstream in ua.user2used.get(caller, []):
            if downstream.used == target_proj_path or not getattr(downstream, "is_certain", False):
                continue
            add(_ContextEdge("caller-callee", downstream.user, downstream.used, "certain"))

    if enable_typed_edges:
        for edge in _collect_typed_context_edges(target_proj_path, ua, typed_engine, max_items=max_items):
            add(edge)

    for usage in ua.user2used.get(target_proj_path, []):
        if not getattr(usage, "is_certain", False):
            add(_ContextEdge("potential-callee", usage.user, usage.used, "potential"))
    for usage in ua.used2user.get(target_proj_path, []):
        if not getattr(usage, "is_certain", False):
            add(_ContextEdge("potential-caller", usage.user, usage.used, "potential"))
    return selected


def build_project_filtered_context(
    proj_root: Path,
    file_path: Path,
    target_proj_path: "ProjectPath",
    ua: "UsageAnalysis",
    annotated_sigs: dict,
    max_external: int = 12,
    typed_engine: "BackwardInferenceEngine | None" = None,
    enable_typed_edges: bool = False,
) -> str:
    local_context = build_filtered_context(file_path, target_proj_path, ua, annotated_sigs)
    chunks: list[str] = [local_context.rstrip()]
    external_chunks: list[str] = []
    edges = _collect_project_context_edges(
        target_proj_path,
        ua,
        max_items=max_external,
        typed_engine=typed_engine,
        enable_typed_edges=enable_typed_edges,
    )
    for edge in edges:
        related = _edge_related_path(edge, target_proj_path)
        if related == target_proj_path or related.module == target_proj_path.module:
            continue
        related_file = path_to_file(proj_root, related)
        if related_file is None:
            continue
        snippet = _external_symbol_context(
            related_file,
            related.path,
            signature_only=edge.relation == "potential-callee",
            focus_self_attrs=edge.relation == "potential-caller",
        )
        if not snippet:
            continue
        try:
            rel_name = str(related_file.relative_to(proj_root))
        except Exception:
            rel_name = str(related_file)
        label = _usage_certainty_label(edge)
        external_chunks.append(
            f"# ---- external {edge.relation} ({label}) ----\n"
            f"# file: {rel_name}\n"
            f"# symbol: {related.module}.{related.path}\n"
            f"{snippet.rstrip()}"
        )
        if len(external_chunks) >= max_external:
            break
    if external_chunks:
        chunks.append("\n\n".join(external_chunks))
    context = "\n\n".join(c for c in chunks if c).rstrip() + "\n"
    max_chars = 120_000
    if len(context) > max_chars:
        context = context[:max_chars] + "\n# ---- context truncated ----\n"
    return context


def _direct_api_model_name(model: str) -> str:
    if model.startswith("openai/"):
        return model[len("openai/"):]
    if model.startswith("cerebras/"):
        return model[len("cerebras/"):]
    return model


def _direct_api_base(model: str) -> str:
    if API_BASE:
        return API_BASE.rstrip("/")
    env_base = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
    if env_base:
        return env_base.rstrip("/")
    if model.startswith("cerebras/"):
        return "https://api.cerebras.ai/v1"
    return ""


def _direct_api_key(model: str) -> str:
    if API_KEY:
        return API_KEY
    resolved = resolve_llm_config(model, api_base=API_BASE, require_api_key=False)
    return resolved.api_key


def _extract_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _clean_direct_annotation_value(type_str: str) -> str:
    cleaned = str(type_str).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    cleaned = cleaned.strip().strip("`").strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    expr_lines = [
        line for line in lines
        if not line.startswith("from ") and not line.startswith("import ")
    ]
    if lines and not expr_lines:
        return ""
    if expr_lines:
        cleaned = " ".join(expr_lines).strip()
    return cleaned


def _valid_annotation_expr(type_str: str) -> str | None:
    cleaned = _clean_direct_annotation_value(type_str)
    if not cleaned or cleaned.lower() in {"unknown", "null", "none?"}:
        return None
    if cleaned.startswith("from ") or cleaned.startswith("import "):
        return None
    try:
        cst.parse_expression(cleaned)
        _ast_mod.parse(cleaned, mode="eval")
    except Exception:
        return None
    return cleaned


def _parse_direct_signature_response(text: str) -> tuple[dict[str, str], str | None] | None:
    obj = _extract_json_object(text)
    if obj is None:
        return None
    raw_params = obj.get("params") or {}
    params: dict[str, str] = {}
    if isinstance(raw_params, dict):
        for name, type_str in raw_params.items():
            if not isinstance(name, str) or name in {"self", "cls"} or type_str is None:
                continue
            valid = _valid_annotation_expr(str(type_str))
            if valid:
                params[name] = valid
    ret = None
    if obj.get("return") is not None:
        ret = _valid_annotation_expr(str(obj.get("return")))
    if not params and ret is None:
        return None
    return params, ret


def _apply_direct_signature_to_file(file_path: Path, func_name: str, params: dict[str, str], return_type: str | None) -> bool:
    params = {
        name: valid
        for name, type_str in params.items()
        if (valid := _valid_annotation_expr(type_str))
    }
    return_type = _valid_annotation_expr(return_type) if return_type is not None else None
    if not params and return_type is None:
        return False
    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        changed = False
        if params:
            annotator = _ParamAnnotator(func_name, params, allow_overwrite=set(params))
            module = module.visit(annotator)
            changed = changed or bool(annotator.written_params)
        if return_type is not None:
            ret_annotator = _ReturnAnnotatorOverwrite(func_name, return_type)
            module = module.visit(ret_annotator)
            changed = changed or ret_annotator.written
        if not changed:
            return False
        new_src = module.code
        _ast_mod.parse(new_src)
        file_path.write_text(new_src, encoding="utf-8")
        _strip_speculative_none(file_path, func_name)
        _ensure_none_for_none_defaults(file_path, func_name)
        return True
    except Exception as exc:
        print(f"    [direct-llm] failed to apply signature: {exc}")
        return False


def run_direct_llm(
    proj_root: Path,
    rel_file: str,
    func_name: str,
    static_hints: str,
    model: str = AIDER_MODEL,
    log_file=None,
    timeout: int = 300,
    context_content: str | None = None,
    temperature: float | None = 0.0,
) -> AiderResult:
    timings: dict[str, float] = {}
    setup_t0 = time.perf_counter()
    orig_file = proj_root / rel_file
    if context_content is None:
        try:
            context_content = orig_file.read_text(encoding="utf-8")
        except Exception:
            context_content = ""
    prompt = DIRECT_LLM_PROMPT_TEMPLATE.format(
        func_name=func_name,
        static_hints=static_hints,
        context=context_content,
    )
    base = _direct_api_base(model)
    if not base:
        print("    [direct-llm] missing API base")
        return AiderResult(False, timings={"setup": time.perf_counter() - setup_t0})
    payload = {
        "model": _direct_api_model_name(model),
        "messages": [
            {"role": "system", "content": "Return only valid JSON for Python type annotations."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0 if temperature is None else temperature,
        "max_tokens": 4096,
    }
    timings["setup"] = time.perf_counter() - setup_t0
    if model.startswith("cerebras/"):
        try:
            from cerebras.cloud.sdk import Cerebras
        except Exception:
            print("    [direct-llm] cerebras-cloud-sdk is not installed")
            return AiderResult(False, timings=dict(timings))
        api_key = _direct_api_key(model)
        if not api_key:
            print("    [direct-llm] CEREBRAS_API_KEY (or SALT_API_KEY) is not set")
            return AiderResult(False, timings=dict(timings))
        try:
            api_t0 = time.perf_counter()
            client = Cerebras(api_key=api_key)
            response = client.chat.completions.create(
                messages=payload["messages"],
                model=payload["model"],
                temperature=payload["temperature"],
                max_tokens=payload["max_tokens"],
            )
            timings["api"] = time.perf_counter() - api_t0
            choice0 = response.choices[0]
            message = choice0.message
            content = getattr(message, "content", "") or ""
            usage = getattr(response, "usage", None)
            sent = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
            received = int(getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
            if usage is not None:
                details = (
                    getattr(usage, "completion_tokens_details", None)
                    or getattr(usage, "output_tokens_details", None)
                )
            else:
                details = None
            reasoning = int(getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0
        except Exception as exc:
            print(f"    [direct-llm] Cerebras query failed: {exc}")
            return AiderResult(False, timings=dict(timings))
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {_direct_api_key(model)}",
            },
            method="POST",
        )
        try:
            api_t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            timings["api"] = time.perf_counter() - api_t0
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            print(f"    [direct-llm] HTTP {exc.code}: {body[:300]}")
            if log_file:
                log_file.write(f"\n[direct-llm HTTP {exc.code}] {body}\n")
                log_file.flush()
            return AiderResult(False, timings=dict(timings))
        except Exception as exc:
            print(f"    [direct-llm] query failed: {exc}")
            return AiderResult(False, timings=dict(timings))

        try:
            obj = json.loads(raw)
            content = obj.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = obj.get("usage") or {}
            sent = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            received = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
            reasoning = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
        except Exception as exc:
            print(f"    [direct-llm] bad response JSON: {exc}")
            return AiderResult(False, timings=dict(timings))

    if log_file:
        log_file.write(
            f"\n{'='*60}\n[DIRECT PROMPT] {func_name}  (file={rel_file})\n{'='*60}\n"
            f"{prompt}\n{'='*60}\n[DIRECT RESPONSE]\n{content}\n"
        )
        log_file.flush()

    parse_t0 = time.perf_counter()
    parsed = _parse_direct_signature_response(content)
    timings["parse"] = time.perf_counter() - parse_t0
    if parsed is None:
        print("    [direct-llm] no valid annotation JSON")
        return AiderResult(False, sent, received, reasoning, dict(timings))
    params, return_type = parsed
    apply_t0 = time.perf_counter()
    applied = _apply_direct_signature_to_file(orig_file, func_name, params, return_type)
    timings["apply"] = time.perf_counter() - apply_t0
    print(f"    [direct-llm] {'✓ applied' if applied else '✗ nothing changed'} → {rel_file}::{func_name}")
    return AiderResult(applied, sent, received, reasoning, dict(timings))


def _normalize_aider_block(text: str) -> str:
    """aider 출력 블록에서 trailing 공백 제거 + leading space 1칸 제거.

    aider는 출력을 fixed-width 패널로 감싸 각 줄 앞에 공백 1칸을 붙이고
    뒤를 공백으로 패딩한다. 원본 파일과 매칭하려면 이를 제거해야 한다.
    패널 폭 초과로 인해 -> 뒤에서 줄이 잘린 경우(return annotation wrap)는
    다음 줄과 합쳐 단일 줄로 복원한다.
    """
    lines = [l.rstrip() for l in text.splitlines()]
    if all(l.startswith(" ") or l == "" for l in lines):
        lines = [l[1:] if l.startswith(" ") else l for l in lines]
    # aider 패널 폭 초과로 `def f(...) ->` 뒤 줄이 잘린 경우 합치기
    joined: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].endswith("->") and i + 1 < len(lines):
            joined.append(lines[i] + " " + lines[i + 1].lstrip())
            i += 2
        else:
            joined.append(lines[i])
            i += 1
    return "\n".join(joined)


def _split_chunks(block: str) -> list[str]:
    """빈 줄로 구분된 non-empty 청크 리스트 반환."""
    chunks = []
    current: list[str] = []
    for line in block.splitlines():
        if line == "":
            if current:
                chunks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _strip_extra_indent(text: str, amount: int = 4) -> str:
    """각 줄에서 amount칸 만큼의 leading 공백을 제거.

    textwrap.indent(text, "    ")의 역연산 — class method double-indent 복구에 사용.
    """
    lines = []
    for line in text.splitlines():
        if line.startswith(" " * amount):
            lines.append(line[amount:])
        else:
            lines.append(line)
    return "\n".join(lines)


def _try_match_and_replace(search: str, replace: str, orig: str) -> str | None:
    """search를 orig에서 찾아 replace로 교체한 새 문자열 반환. 실패 시 None."""
    if search in orig:
        return orig.replace(search, replace, 1)
    # fallback 1: 빈 줄로 나눈 청크별 독립 적용
    # (import+def 혼합 또는 class method + body 분리)
    s_chunks = _split_chunks(search)
    r_chunks = _split_chunks(replace)
    if len(s_chunks) > 1:
        result = orig
        any_hit = False
        for sc, rc in zip(s_chunks, r_chunks):
            if sc != rc and sc in result:
                result = result.replace(sc, rc, 1)
                any_hit = True
        if any_hit:
            return result
    # fallback 2: 4칸 extra indent 제거 (class method double-indent 복구)
    # build_filtered_context 버그로 textwrap.indent가 이중 적용됐을 때 역산
    stripped_s = _strip_extra_indent(search, 4)
    stripped_r = _strip_extra_indent(replace, 4)
    if stripped_s != search and stripped_s in orig:
        return orig.replace(stripped_s, stripped_r, 1)
    return None


def _apply_search_replace(output: str, orig_file: Path) -> bool:
    """aider stdout에서 SEARCH/REPLACE 블록을 파싱해 orig_file에 적용."""
    pattern = re.compile(
        r"^ *<<<<<<< SEARCH *\n(.*?)\n^ *======= *\n(.*?)\n^ *>>>>>>> REPLACE",
        re.DOTALL | re.MULTILINE,
    )
    orig_text = orig_file.read_text(encoding="utf-8")
    changed = False
    for m in pattern.finditer(output):
        search = _normalize_aider_block(m.group(1))
        replace = _normalize_aider_block(m.group(2))
        new_text = _try_match_and_replace(search, replace, orig_text)
        if new_text is not None:
            orig_text = new_text
            changed = True
    if changed:
        try:
            _ast_mod.parse(orig_text)
        except SyntaxError as e:
            print(f"    [warn] SEARCH/REPLACE result is invalid Python ({e}) — skipping write")
            return False
        orig_file.write_text(orig_text, encoding="utf-8")
    return changed


# ---------------------------------------------------------------------------
# annotation 추출·전달 (SEARCH/REPLACE 대체)
# ---------------------------------------------------------------------------


class _AnnotationExtractor(cst.CSTVisitor):
    """aider가 annotate한 temp 파일에서 target 함수의 param/return annotation 추출."""

    def __init__(self, func_name: str) -> None:
        parts = func_name.rsplit(".", 1)
        self._target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
        self._target_func: str = parts[-1]
        self._class_stack: list[str] = []
        self.params: dict[str, str] = {}  # param_name → type_str (self/cls 제외)
        self.returns: str | None = None

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original: cst.ClassDef) -> None:
        if self._class_stack:
            self._class_stack.pop()

    def _extract_from_func(self, node: cst.FunctionDef) -> None:
        if node.name.value != self._target_func:
            return
        in_right = (self._target_class is None or
                    (self._class_stack and self._class_stack[-1] == self._target_class))
        # returns: target class 우선, fallback으로 동명 함수에서도 수집.
        # setter는 제외 — setter의 -> None은 항상 mechanical이므로 getter의 return type을 덮어쓰지 않음.
        if node.returns is not None and not _is_property_setter(node):
            try:
                ret_str = cst.Module(body=[
                    cst.SimpleStatementLine(body=[cst.Expr(value=node.returns.annotation)])
                ]).code.strip()
                if in_right or self.returns is None:
                    self.returns = _strip_not_implemented_type(ret_str)
            except Exception:
                pass
        # 모든 param 타입 수집: positional / *args / keyword-only / **kwargs
        all_params: list[cst.Param] = list(node.params.params)
        star = node.params.star_arg
        if isinstance(star, cst.Param):
            all_params.append(star)
        all_params.extend(node.params.kwonly_params)
        if node.params.star_kwarg is not None:
            all_params.append(node.params.star_kwarg)
        for param in all_params:
            if param.name.value in ("self", "cls") or param.annotation is None:
                continue
            try:
                type_str = cst.Module(body=[
                    cst.SimpleStatementLine(body=[cst.Expr(value=param.annotation.annotation)])
                ]).code.strip()
                # target class 우선; 아직 없으면 fallback으로 저장
                if in_right or param.name.value not in self.params:
                    self.params[param.name.value] = _strip_not_implemented_type(type_str)
            except Exception:
                pass

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._extract_from_func(node)
        return True

    def visit_AsyncFunctionDef(self, node: cst.AsyncFunctionDef) -> bool:
        self._extract_from_func(node)  # type: ignore[arg-type]
        return True


def _transfer_new_imports(temp_src: str, orig_src: str) -> str:
    """temp 파일에만 있는 import name을 orig_src의 마지막 import 뒤에 삽입.

    statement 단위가 아닌 name 단위로 비교하므로 LLM이 기존 import를
    재조합해 새 이름을 추가해도 이미 import된 이름은 중복 추가되지 않는다.
    예: orig에 `from typing import Sequence`가 있고 temp에
    `from typing import Sequence, Iterable`이 있으면 `Iterable`만 추가.
    """
    try:
        temp_tree = _ast_mod.parse(temp_src)
        orig_tree = _ast_mod.parse(orig_src)
    except SyntaxError:
        return orig_src

    # 원본에서 이미 import된 (module, name) 쌍 수집
    # `import os` → {("", "os")}, `from typing import Sequence` → {("typing", "Sequence")}
    orig_imported: set[tuple[str, str]] = set()
    last_import_line = 0
    for stmt in orig_tree.body:
        if isinstance(stmt, _ast_mod.Import):
            for alias in stmt.names:
                orig_imported.add(("", alias.name))
            last_import_line = getattr(stmt, "end_lineno", stmt.lineno)
        elif isinstance(stmt, _ast_mod.ImportFrom):
            module = stmt.module or ""
            for alias in stmt.names:
                orig_imported.add((module, alias.name))
            last_import_line = getattr(stmt, "end_lineno", stmt.lineno)

    # temp에 있는 import 중 원본에 없는 name만 모아 최소 import 문 생성
    new_import_lines: list[str] = []
    for stmt in temp_tree.body:
        if isinstance(stmt, _ast_mod.Import):
            missing = [a.name for a in stmt.names if ("", a.name) not in orig_imported]
            if missing:
                new_import_lines.append("import " + ", ".join(missing))
        elif isinstance(stmt, _ast_mod.ImportFrom):
            module = stmt.module or ""
            missing = [a.name for a in stmt.names if (module, a.name) not in orig_imported]
            if missing:
                new_import_lines.append(f"from {module} import " + ", ".join(missing))

    if not new_import_lines:
        return orig_src

    orig_split = orig_src.splitlines(keepends=True)
    insert_block = "\n".join(new_import_lines) + "\n"
    return "".join(orig_split[:last_import_line]) + insert_block + "".join(orig_split[last_import_line:])


def _fix_broken_return_annotation(src: str) -> str:
    """LLM이 `->` 뒤에서 잘못 줄바꿈한 return annotation을 한 줄로 합침.

    예)  def f(x) ->\\n    None:   →   def f(x) -> None:
    """
    lines = src.splitlines(keepends=True)
    result: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.rstrip()
        # 줄 끝이 '->'로 끝나면 다음 줄과 합침
        if stripped.endswith("->") and i + 1 < len(lines):
            next_line = lines[i + 1].lstrip()
            result.append(stripped + " " + next_line)
            i += 2
        else:
            result.append(line)
            i += 1
    return "".join(result)


def _strip_speculative_none(file_path: Path, func_name: str) -> bool:
    """LLM이 근거 없이 붙인 | None을 파라미터에서 제거.

    파라미터에 default=None이 없고 함수 본문에 None-check(is None, is not None, if not x)도
    없으면 | None을 speculative로 간주하고 제거한다.
    변경 여부를 반환.
    """
    _EMPTY = cst.Module([])

    def _split_union(s: str) -> list[str]:
        parts, cur, depth = [], [], 0
        for ch in s:
            if ch in "([": depth += 1
            elif ch in ")]": depth -= 1
            if ch == "|" and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        return [p for p in parts if p]

    def _strip_none(type_str: str) -> str | None:
        parts = _split_union(type_str)
        non_none = [p for p in parts if p.strip().lower() not in ("none", "optional")]
        # Optional[X] 형태도 처리
        expanded: list[str] = []
        for p in non_none:
            if p.startswith("Optional[") and p.endswith("]"):
                expanded.append(p[9:-1])
            else:
                expanded.append(p)
        if len(expanded) == len(parts):
            return type_str  # None 없었음
        return " | ".join(expanded) if expanded else None

    def _collect_nullable_class_attrs(cls_name: str, mod: cst.Module) -> set[str]:
        """cls_name 클래스의 nullable (| None / Optional) 속성 이름 수집.

        dataclass 스타일 class-level AnnAssign과 __init__의 self.attr 모두 확인.
        """
        nullable: set[str] = set()

        class _ClassAttrScanner(cst.CSTVisitor):
            _in_target_cls = False
            _cls_depth = 0
            _in_init = False

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                if node.name.value == cls_name and not self._in_target_cls:
                    self._in_target_cls = True
                    self._cls_depth = 1
                    return True
                if self._in_target_cls:
                    self._cls_depth += 1
                return True

            def leave_ClassDef(self, node: cst.ClassDef) -> None:
                if self._in_target_cls:
                    self._cls_depth -= 1
                    if self._cls_depth == 0:
                        self._in_target_cls = False

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                if self._in_target_cls and self._cls_depth == 1:
                    self._in_init = (node.name.value == "__init__")
                return self._in_target_cls and self._cls_depth == 1

            def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
                self._in_init = False

            def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
                # class body의 직접 AnnAssign (dataclass 필드)
                if not (self._in_target_cls and self._cls_depth == 1 and not self._in_init):
                    return True
                if not isinstance(node.target, cst.Name):
                    return True
                ann = _EMPTY.code_for_node(node.annotation.annotation)
                if _strip_none(ann) != ann:
                    nullable.add(node.target.value)
                return True

            def visit_Assign(self, node: cst.Assign) -> bool:
                # __init__ 안 self.attr = ... 패턴 — annotation은 param에서 올 수 있으므로
                # 직접적인 None 기본값이 있는 경우만 (self.attr = None)
                if not (self._in_init and self._in_target_cls):
                    return True
                if len(node.targets) != 1:
                    return True
                t = node.targets[0].target
                if not (isinstance(t, cst.Attribute)
                        and isinstance(t.value, cst.Name)
                        and t.value.value == "self"):
                    return True
                if isinstance(node.value, cst.Name) and node.value.value == "None":
                    nullable.add(t.attr.value)
                return True

        mod.visit(_ClassAttrScanner())
        return nullable

    class _NoneEvidenceChecker(cst.CSTVisitor):
        """파라미터별 None 근거 수집."""
        def __init__(self, param_names: set[str]) -> None:
            self.evidenced: set[str] = set()
            self._names = param_names

        def visit_Param(self, node: cst.Param) -> bool:
            if (node.name.value in self._names
                    and isinstance(node.default, cst.Name)
                    and node.default.value == "None"):
                self.evidenced.add(node.name.value)
            return False

        def _check_name(self, expr: cst.BaseExpression) -> None:
            if isinstance(expr, cst.Name) and expr.value in self._names:
                self.evidenced.add(expr.value)

        def visit_Comparison(self, node: cst.Comparison) -> bool:
            for comp in node.comparisons:
                if isinstance(comp.comparator, cst.Name) and comp.comparator.value == "None":
                    self._check_name(node.left)
            return True

        def visit_UnaryOperation(self, node: cst.UnaryOperation) -> bool:
            if isinstance(node.operator, cst.Not):
                self._check_name(node.expression)
            return True

        def _check_bool_operands(self, expr: cst.BaseExpression) -> None:
            # if x and ..., if x or ..., if not x: 등에서 x 추출
            if isinstance(expr, cst.BooleanOperation):
                self._check_bool_operands(expr.left)
                self._check_bool_operands(expr.right)
            elif isinstance(expr, cst.UnaryOperation) and isinstance(expr.operator, cst.Not):
                self._check_name(expr.expression)
            else:
                self._check_name(expr)

        def visit_If(self, node: cst.If) -> bool:
            # `if x:` 또는 `if x and ...:` 패턴 — x가 None이면 falsy이므로 None 근거
            self._check_bool_operands(node.test)
            return True

        def visit_IfExp(self, node: cst.IfExp) -> bool:
            # `val if x else default` 삼항식 — x가 None이면 falsy이므로 None 근거
            self._check_bool_operands(node.test)
            return True

        def visit_Call(self, node: cst.Call) -> bool:
            # 파라미터가 다른 함수의 인자로 전달되면 callee가 None을 허용하는지
            # 알 수 없으므로 보수적으로 None 근거 있음으로 처리
            for arg in node.args:
                self._check_name(arg.value)
            return True

        def visit_Assign(self, node: cst.Assign) -> bool:
            # self.attr = param 패턴에서 attr이 nullable class attribute이면 근거
            if not _nullable_attrs:
                return True
            if len(node.targets) != 1:
                return True
            t = node.targets[0].target
            if (isinstance(t, cst.Attribute)
                    and isinstance(t.value, cst.Name)
                    and t.value.value == "self"
                    and t.attr.value in _nullable_attrs):
                self._check_name(node.value)
            return True

    # func_name: "ClassName.method" 또는 "func_name" 형태 파싱
    _fn_parts = func_name.rsplit(".", 1)
    _target_cls: str | None = _fn_parts[0].split(".")[-1] if len(_fn_parts) == 2 else None
    _target_fn: str = _fn_parts[-1]

    class _NoneStripper(cst.CSTTransformer):
        def __init__(self, strip_params: set[str]) -> None:
            self._strip = strip_params
            self._in_target = False
            self._class_stack: list[str] = []

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            self._class_stack.append(node.name.value)
            return True

        def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
            if self._class_stack:
                self._class_stack.pop()
            return updated

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            if node.name.value == _target_fn:
                cur_cls = self._class_stack[-1] if self._class_stack else None
                self._in_target = (_target_cls is None or cur_cls == _target_cls)
            else:
                self._in_target = False
            return True

        def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
            self._in_target = False
            return updated

        def leave_Param(self, _, updated: cst.Param) -> cst.Param:
            if not self._in_target or updated.annotation is None:
                return updated
            if updated.name.value not in self._strip:
                return updated
            annot_str = _EMPTY.code_for_node(updated.annotation.annotation)
            new_str = _strip_none(annot_str)
            if new_str is None or new_str == annot_str:
                return updated
            try:
                return updated.with_changes(
                    annotation=cst.Annotation(annotation=cst.parse_expression(new_str))
                )
            except cst.ParserSyntaxError:
                return updated

    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
    except Exception:
        return False

    # 대상 함수가 class method이면 nullable attrs 수집
    _nullable_attrs: set[str] = (
        _collect_nullable_class_attrs(_target_cls, module) if _target_cls else set()
    )

    # 대상 함수의 파라미터 중 | None이 붙은 것 찾기
    class _ParamCollector(cst.CSTVisitor):
        def __init__(self) -> None:
            self.none_params: set[str] = set()
            self.all_params: set[str] = set()
            self._found = False
            self._class_stack: list[str] = []

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            self._class_stack.append(node.name.value)
            return True

        def leave_ClassDef(self, node: cst.ClassDef) -> None:
            if self._class_stack:
                self._class_stack.pop()

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            if node.name.value == _target_fn and not self._found:
                cur_cls = self._class_stack[-1] if self._class_stack else None
                if _target_cls is None or cur_cls == _target_cls:
                    self._found = True
                    for p in (*node.params.params, *node.params.kwonly_params):
                        if p.name.value in ("self", "cls"):
                            continue
                        self.all_params.add(p.name.value)
                        if p.annotation is not None:
                            annot_str = _EMPTY.code_for_node(p.annotation.annotation)
                            stripped = _strip_none(annot_str)
                            if stripped != annot_str:
                                self.none_params.add(p.name.value)
            return not self._found

    # dunder method는 Python 데이터 모델이 시그니처를 정의하므로 skip
    # func_name이 "Pty.__exit__" 같은 qualified name일 수 있으므로 마지막 부분만 확인
    _bare_name = func_name.split(".")[-1]
    if _bare_name.startswith("__") and _bare_name.endswith("__"):
        return False

    collector = _ParamCollector()
    module.visit(collector)
    if not collector.none_params:
        return False

    # None 근거 확인
    # assert_ 함수: 의미론상 None 입력은 caller 책임 — default=None인 경우만 유지.
    # 일반 함수: 기존 evidence 기반 판단.
    if _bare_name.startswith("assert_"):
        class _DefaultNoneCollector(cst.CSTVisitor):
            def __init__(self) -> None:
                self.defaults: set[str] = set()
                self._found = False
                self._class_stack: list[str] = []
            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                self._class_stack.append(node.name.value)
                return True
            def leave_ClassDef(self, node: cst.ClassDef) -> None:
                if self._class_stack: self._class_stack.pop()
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                if node.name.value == _target_fn and not self._found:
                    cur_cls = self._class_stack[-1] if self._class_stack else None
                    if _target_cls is None or cur_cls == _target_cls:
                        self._found = True
                        for p in (*node.params.params, *node.params.kwonly_params):
                            if isinstance(p.default, cst.Name) and p.default.value == "None":
                                self.defaults.add(p.name.value)
                return not self._found
        dn = _DefaultNoneCollector()
        module.visit(dn)
        strip_params = collector.none_params - dn.defaults
    else:
        checker = _NoneEvidenceChecker(collector.none_params)
        module.visit(checker)
        strip_params = collector.none_params - checker.evidenced
    if not strip_params:
        return False

    try:
        new_src = module.visit(_NoneStripper(strip_params)).code
        if new_src == src:
            return False
        file_path.write_text(new_src, encoding="utf-8")
        print(f"    [none-strip] removed speculative | None from: {strip_params}")
        return True
    except Exception:
        return False


def _ensure_none_for_none_defaults(file_path: Path, func_name: str) -> bool:
    """default=None 파라미터인데 annotation에 None이 없으면 | None을 추가.

    LLM이 None을 빠뜨린 경우를 보정. 변경 여부를 반환.
    """
    _EMPTY = cst.Module([])

    _fn_parts = func_name.rsplit(".", 1)
    _target_cls: str | None = _fn_parts[0].split(".")[-1] if len(_fn_parts) == 2 else None
    _target_fn: str = _fn_parts[-1]

    def _has_none(type_str: str) -> bool:
        parts, cur, depth = [], [], 0
        for ch in type_str:
            if ch in "([": depth += 1
            elif ch in ")]": depth -= 1
            if ch == "|" and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        return any(p.strip().lower() == "none" for p in parts)

    class _NoneAdder(cst.CSTTransformer):
        def __init__(self) -> None:
            self._in_target = False
            self._class_stack: list[str] = []
            self.changed = False

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            self._class_stack.append(node.name.value)
            return True

        def leave_ClassDef(self, _, updated: cst.ClassDef) -> cst.ClassDef:
            if self._class_stack:
                self._class_stack.pop()
            return updated

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            if node.name.value == _target_fn:
                cur_cls = self._class_stack[-1] if self._class_stack else None
                self._in_target = (_target_cls is None or cur_cls == _target_cls)
            else:
                self._in_target = False
            return True

        def leave_FunctionDef(self, _, updated: cst.FunctionDef) -> cst.FunctionDef:
            self._in_target = False
            return updated

        def leave_Param(self, _, updated: cst.Param) -> cst.Param:
            if not self._in_target:
                return updated
            if updated.annotation is None:
                return updated
            # default가 None인지 확인
            if not (isinstance(updated.default, cst.Name) and updated.default.value == "None"):
                return updated
            annot_str = _EMPTY.code_for_node(updated.annotation.annotation)
            if _has_none(annot_str):
                return updated
            new_str = annot_str + " | None"
            try:
                new_param = updated.with_changes(
                    annotation=cst.Annotation(annotation=cst.parse_expression(new_str))
                )
                self.changed = True
                return new_param
            except cst.ParserSyntaxError:
                return updated

    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        adder = _NoneAdder()
        new_module = module.visit(adder)
        if not adder.changed:
            return False
        new_src = new_module.code
        if new_src == src:
            return False
        file_path.write_text(new_src, encoding="utf-8")
        print(f"    [none-add] added | None to default=None params in: {func_name}")
        return True
    except Exception:
        return False


def _is_func_fully_annotated_in_file(file_path: Path, func_name: str) -> bool:
    """파일을 직접 읽어 특정 함수가 fully annotated인지 확인 (parse_project 없이).

    func_name: "ClassName.method" 또는 "func_name" 형태.
    "ClassName.method" 형태이면 해당 클래스의 메서드만 확인한다.
    같은 이름의 메서드가 여러 클래스에 있을 때 잘못된 클래스의 sig를 쓰는 버그 방지.
    """
    parts = func_name.rsplit(".", 1)
    target_class: str | None = parts[0].split(".")[-1] if len(parts) == 2 else None
    target_func: str = parts[-1]

    class _FuncFinder(cst.CSTVisitor):
        def __init__(self) -> None:
            self.sig: FunctionSignature | None = None
            self._class_stack: list[str] = []

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            self._class_stack.append(node.name.value)
            return True

        def leave_ClassDef(self, node: cst.ClassDef) -> None:
            if self._class_stack:
                self._class_stack.pop()

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            if node.name.value == target_func:
                in_class = bool(self._class_stack)
                cur_class = self._class_stack[-1] if self._class_stack else None
                # target_class 없으면 모듈 레벨 함수만 (같은 이름의 클래스 메서드 오매칭 방지)
                # 예) func_name="open" → Progress.open을 module-level open으로 잘못 판단하는 버그
                if target_class is None:
                    if cur_class is None:
                        self.sig = FunctionSignature.from_function(node, in_class)
                elif cur_class == target_class:
                    self.sig = FunctionSignature.from_function(node, in_class)
            return True

    try:
        src = file_path.read_text(encoding="utf-8")
        module = cst.parse_module(src)
        finder = _FuncFinder()
        module.visit(finder)
        if finder.sig is None:
            return False
        sig = finder.sig
        return sig.n_annots() > 0 and sig.n_annotated() == sig.n_annots()
    except Exception:
        return False


def _apply_annotations_from_temp(
    temp_file: Path,
    orig_file: Path,
    func_name: str,
) -> bool:
    """aider가 annotate한 temp 파일의 annotation을 CST로 추출해 orig_file에 적용.

    SEARCH/REPLACE 텍스트 파싱 대신 annotated temp 파일을 직접 읽어 type 정보만
    전달하므로 LLM 출력의 line wrap 등 포맷 문제에 영향받지 않는다.
    """
    try:
        temp_src = temp_file.read_text(encoding="utf-8")
        orig_src = orig_file.read_text(encoding="utf-8")
    except Exception:
        return False

    try:
        temp_module = cst.parse_module(temp_src)
    except cst.ParserSyntaxError:
        # LLM이 return type을 -> 뒤에서 잘못 줄바꿈한 경우 복구 후 재시도
        # 예: "def f(x) ->\n    None:" → "def f(x) -> None:"
        fixed = _fix_broken_return_annotation(temp_src)
        if fixed == temp_src:
            return False
        try:
            temp_module = cst.parse_module(fixed)
            temp_src = fixed
        except cst.ParserSyntaxError:
            return False

    extractor = _AnnotationExtractor(func_name)
    temp_module.visit(extractor)

    if not extractor.params and extractor.returns is None:
        return False

    try:
        new_src = orig_src
        if extractor.params:
            module = cst.parse_module(new_src)
            annotator = _ParamAnnotator(
                func_name, extractor.params,
                allow_overwrite=set(extractor.params.keys()),
            )
            new_src = module.visit(annotator).code

        if extractor.returns is not None:
            module = cst.parse_module(new_src)
            ret_annotator = _ReturnAnnotatorOverwrite(func_name, extractor.returns)
            result = module.visit(ret_annotator)
            if ret_annotator.written:
                new_src = result.code
    except Exception as e:
        print(f"    [transfer] CST apply error: {e}")
        return False

    new_src = _transfer_new_imports(temp_src, new_src)

    if new_src == orig_src:
        return False

    try:
        _ast_mod.parse(new_src)
    except SyntaxError as e:
        print(f"    [warn] annotation transfer result invalid Python ({e}) — skipping")
        return False

    orig_file.write_text(new_src, encoding="utf-8")
    return True


def _aider_subprocess_env() -> dict[str, str]:
    return build_llm_subprocess_env(
        os.environ,
        api_base=API_BASE,
        api_key=API_KEY,
        target_env_var=API_KEY_TARGET_ENV,
    )


def run_aider(
    proj_root: Path,
    rel_file: str,
    func_name: str,
    static_hints: str,
    model: str = AIDER_MODEL,
    model_metadata_file: str | None = None,
    model_settings_file: str | None = None,
    reasoning_effort: str | None = None,
    thinking_tokens: int | None = None,
    check_model_accepts_settings: bool = True,
    log_file=None,
    timeout: int = 300,
    edit_format: str = "type-annotation",
    context_mode: str = "full",
    filtered_content: str | None = None,
    prompt_template: str | None = None,
    map_tokens: int = 16384,
    aider_verbose: bool = False,
    prompt_prefix: str | None = None,
    repo_map_mode: str = "type",
    aider_source_root: Path | None = None,
) -> AiderResult:
    """aider를 실행해 특정 함수에 타입을 추가. AiderResult 반환."""
    import os

    if repo_map_mode not in {"type", "default"}:
        raise ValueError(f"Unknown repo map mode: {repo_map_mode}")
    # Use one launcher for both map modes when an ablation pins its Aider source.
    # Switching edit_format would also change the annotation system prompt.
    if aider_source_root is not None or repo_map_mode == "default":
        aider_cmd = [sys.executable, str(Path(__file__).parent / "experiments" / "ablations" / "aider_entrypoint.py")]
    else:
        aider_cmd = ["aider"]

    def _request_env() -> dict[str, str]:
        env = _aider_subprocess_env()
        env["SALT_REPO_MAP_MODE"] = repo_map_mode
        if aider_source_root is not None:
            env["SALT_AIDER_SOURCE"] = str(aider_source_root.resolve())
        return env

    timings: dict[str, float] = {}
    setup_t0 = time.perf_counter()
    template = prompt_template or AIDER_PROMPT_TEMPLATE
    prompt = template.format(
        func_name=func_name,
        static_hints=static_hints,
    )
    if prompt_prefix:
        prompt = prompt_prefix.rstrip() + "\n\n" + prompt

    def _result(
        success: bool,
        sent: int = 0,
        received: int = 0,
        reasoning: int = 0,
        cached: int = 0,
    ) -> AiderResult:
        return AiderResult(
            success=success,
            tokens_sent=sent,
            tokens_received=received,
            tokens_reasoning=reasoning,
            timings=dict(timings),
            tokens_cached=cached,
        )

    def _append_aider_model_options(cmd: list[str]) -> None:
        if model_metadata_file:
            meta_path = Path(model_metadata_file)
            if not meta_path.is_absolute():
                meta_path = proj_root / model_metadata_file
            if meta_path.exists():
                cmd += ["--model-metadata-file", str(meta_path)]
        if model_settings_file:
            settings_path = Path(model_settings_file)
            if not settings_path.is_absolute():
                settings_path = proj_root / model_settings_file
            if settings_path.exists():
                cmd += ["--model-settings-file", str(settings_path)]
        if reasoning_effort:
            cmd += ["--reasoning-effort", reasoning_effort]
        if thinking_tokens is not None:
            cmd += ["--thinking-tokens", str(thinking_tokens)]
        if not check_model_accepts_settings:
            cmd += ["--no-check-model-accepts-settings"]
        if aider_verbose:
            cmd += ["--verbose"]

    if context_mode == "filtered" and filtered_content is not None:
        # --- Filtered context mode ---
        hash_suffix = hashlib.md5(rel_file.encode()).hexdigest()[:8]
        temp_name = f"._aider_ctx_{hash_suffix}.py"
        temp_file = proj_root / temp_name
        orig_file = proj_root / rel_file
        aiderignore_path = proj_root / ".aiderignore"
        aiderignore_backup = aiderignore_path.read_text(encoding="utf-8") if aiderignore_path.exists() else None

        try:
            temp_file.write_text(filtered_content, encoding="utf-8")
            # 원본 파일을 .aiderignore에 임시 추가 — repo map에서 제외해
            # LLM이 실제 파일 경로를 보고 SEARCH/REPLACE 대상을 혼동하는 것 방지
            with aiderignore_path.open("a", encoding="utf-8") as _f:
                _f.write(f"\n{rel_file}\n")
            if log_file:
                log_file.write(
                    f"\n{'='*60}\n[PROMPT] {func_name}  (context=filtered)\n{'='*60}\n"
                    f"{prompt}\n"
                    f"\n--- filtered context ({rel_file}) ---\n{filtered_content}\n{'='*60}\n\n"
                )
                log_file.flush()

            cmd = aider_cmd + [
                "--model", model,
                "--no-attribute-author",
                "--no-auto-commit",
                "--no-gitignore",
                "--no-stream",
                "--no-show-model-warnings",
                "--chat-language", "English",
                "--no-auto-lint",  # temp 파일은 불완전한 컨텍스트라 false positive 방지
                "--max-chat-history-tokens", "10000",
                "--map-tokens", str(map_tokens),
                "--edit-format", edit_format,
                "--message", prompt,
                temp_name,
                "--yes",
            ]
            _append_aider_model_options(cmd)

            full_env = _request_env()
            timings["setup"] = timings.get("setup", 0.0) + (time.perf_counter() - setup_t0)

            try:
                subprocess_t0 = time.perf_counter()
                result = subprocess.run(
                    cmd,
                    cwd=proj_root,
                    text=True,
                    timeout=timeout,
                    env=full_env,
                    capture_output=True,
                )
                timings["subprocess"] = timings.get("subprocess", 0.0) + (time.perf_counter() - subprocess_t0)
                output = result.stdout + result.stderr
                parse_tokens_t0 = time.perf_counter()
                sent, received, reasoning, cached = _parse_aider_tokens(output)
                timings["parse_tokens"] = timings.get("parse_tokens", 0.0) + (time.perf_counter() - parse_tokens_t0)
                if log_file:
                    log_file.write(output)
                    log_file.flush()
                transfer_t0 = time.perf_counter()
                transferred = _apply_annotations_from_temp(temp_file, orig_file, func_name)
                if not transferred:
                    recovered = _apply_search_replace(output, temp_file)
                    if recovered:
                        print("    [transfer] recovered temp edit from aider SEARCH/REPLACE output")
                        transferred = _apply_annotations_from_temp(temp_file, orig_file, func_name)
                if transferred:
                    _strip_speculative_none(orig_file, func_name)
                    _ensure_none_for_none_defaults(orig_file, func_name)
                timings["transfer"] = timings.get("transfer", 0.0) + (time.perf_counter() - transfer_t0)
                print(f"    [transfer] {'✓ applied' if transferred else '✗ nothing changed'} → {rel_file}::{func_name}")
                if result.returncode != 0 and not transferred:
                    print(f"    [aider] failed: {func_name}")
                    return _result(False, sent, received, reasoning, cached)
                return _result(transferred, sent, received, reasoning, cached)
            except subprocess.TimeoutExpired:
                timings["subprocess"] = timings.get("subprocess", 0.0) + (time.perf_counter() - subprocess_t0)
                print(f"    [aider] timeout: {func_name}")
                return _result(False)
        finally:
            try:
                temp_file.unlink(missing_ok=True)
            except Exception:
                pass
            try:
                if aiderignore_backup is not None:
                    aiderignore_path.write_text(aiderignore_backup, encoding="utf-8")
                else:
                    aiderignore_path.unlink(missing_ok=True)
            except Exception:
                pass
    else:
        # --- Full context mode (default / baseline1) ---
        isolated_edits = aider_source_root is not None or repo_map_mode == "default"
        original_file = proj_root / rel_file
        source_before = (
            {path: path.read_bytes() for path in _iter_project_py_files(proj_root)}
            if isolated_edits else {}
        )
        if isolated_edits:
            source_before.setdefault(original_file, original_file.read_bytes())

        def _restore_full_sources() -> None:
            for path, content in source_before.items():
                if not path.exists() or path.read_bytes() != content:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
            for path in list(_iter_project_py_files(proj_root)):
                if path not in source_before:
                    path.unlink()

        def _transfer_full_target() -> bool:
            try:
                generated = original_file.read_bytes()
                with tempfile.TemporaryDirectory(prefix="salt-target-edit-") as temporary:
                    edited = Path(temporary) / "target.py"
                    edited.write_bytes(generated)
                    _restore_full_sources()
                    transferred = _apply_annotations_from_temp(edited, original_file, func_name)
                    if transferred:
                        _strip_speculative_none(original_file, func_name)
                        _ensure_none_for_none_defaults(original_file, func_name)
                    return transferred
            except Exception:
                _restore_full_sources()
                raise

        cmd = aider_cmd + [
            "--model", model,
            "--no-attribute-author",
            "--no-auto-commit",
            "--no-gitignore",
            "--no-stream",
            "--no-show-model-warnings",
            "--chat-language", "English",
            "--max-chat-history-tokens", "10000",
            "--map-tokens", str(map_tokens),
            "--edit-format", edit_format,
            "--message", prompt,
            rel_file,
            "--yes",
        ]
        if isolated_edits:
            # Match filtered mode's validation/edit policy; only context changes.
            cmd.append("--no-auto-lint")
        _append_aider_model_options(cmd)

        full_env = _request_env()

        if log_file:
            log_file.write(
                f"\n{'='*60}\n[PROMPT] {func_name}  (context=full, file={rel_file})\n{'='*60}\n"
                f"{prompt}\n{'='*60}\n\n"
            )
            log_file.flush()

        timings["setup"] = timings.get("setup", 0.0) + (time.perf_counter() - setup_t0)
        try:
            subprocess_t0 = time.perf_counter()
            result = subprocess.run(
                cmd,
                cwd=proj_root,
                text=True,
                timeout=timeout,
                env=full_env,
                capture_output=True,
            )
            timings["subprocess"] = timings.get("subprocess", 0.0) + (time.perf_counter() - subprocess_t0)
            output = result.stdout + result.stderr
            parse_tokens_t0 = time.perf_counter()
            sent, received, reasoning, cached = _parse_aider_tokens(output)
            timings["parse_tokens"] = timings.get("parse_tokens", 0.0) + (time.perf_counter() - parse_tokens_t0)
            if log_file:
                log_file.write(output)
                log_file.flush()
            if result.returncode != 0:
                if isolated_edits:
                    _restore_full_sources()
                print(f"    [aider] failed: {func_name}")
                return _result(False, sent, received, reasoning, cached)
            if isolated_edits:
                return _result(_transfer_full_target(), sent, received, reasoning, cached)
            return _result(True, sent, received, reasoning, cached)
        except subprocess.TimeoutExpired:
            if isolated_edits:
                _restore_full_sources()
            timings["subprocess"] = timings.get("subprocess", 0.0) + (time.perf_counter() - subprocess_t0)
            print(f"    [aider] timeout: {func_name}")
            return _result(False)


# ---------------------------------------------------------------------------
# bad-argument-type helpers
# ---------------------------------------------------------------------------


def _find_proj_path_by_str(proj: "PythonProject", callee_str: str) -> "ProjectPath | None":
    """Resolve a pyrefly callee string (e.g. 'mod.Class.method') → ProjectPath."""
    for func in proj.all_funcs():
        full = f"{func.path.module}.{func.path.path}"
        if full == callee_str:
            return func.path
        # pyrefly may omit module prefix for short names
        if callee_str.endswith(f".{func.path.path}") or func.path.path == callee_str:
            return func.path
    return None


def _find_enclosing_func_source(file_path: Path, line: int) -> str:
    """Return the source of the function that contains the given line.

    Falls back to a ±5-line snippet around the callsite if no function is found.
    """
    try:
        src = file_path.read_text(encoding="utf-8")
        tree = _ast_mod.parse(src)
    except Exception:
        return ""
    src_lines = src.splitlines()
    best: "_ast_mod.FunctionDef | _ast_mod.AsyncFunctionDef | None" = None
    best_size = float("inf")
    for node in _ast_mod.walk(tree):
        if not isinstance(node, (_ast_mod.FunctionDef, _ast_mod.AsyncFunctionDef)):
            continue
        start, end = node.lineno, node.end_lineno or node.lineno
        if start <= line <= end and (end - start) < best_size:
            best_size = end - start
            best = node
    if best is not None:
        return "\n".join(src_lines[best.lineno - 1 : best.end_lineno])
    # fallback: snippet
    lo = max(0, line - 5)
    hi = min(len(src_lines), line + 4)
    return "\n".join(src_lines[lo:hi])


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


class TypeInferenceRunner:
    def __init__(
        self,
        proj_root: Path,
        use_backward_inference: bool = True,
        use_pyrefly: bool = True,
        model: str = AIDER_MODEL,
        model_metadata_file: str | None = str(Path.home() / "model_metadata.json"),
        model_settings_file: str | None = None,
        reasoning_effort: str | None = None,
        thinking_tokens: int | None = None,
        check_model_accepts_settings: bool = True,
        aider_map_tokens: int = 16384,
        log_dir: Path | None = None,
        dry_run: bool = False,
        backward_workers: int = 1,
        llm_top_k: int | None = None,
        baseline_path: Path | None = None,
        verbose: bool = False,
        use_llm_hints: bool = True,
        static_only: bool = False,
        skip_backward_params: bool = False,
        static_only_pyrefly: bool = False,
        pyrefly_params_llm: bool = False,
        callee_first_llm: bool = False,
        pure_callee_first_llm: bool = False,
        impact_tie_callee_first: bool = False,
        edit_format: str = "type-annotation",
        use_return_inference: bool = True,
        context_mode: str = "full",
        use_type_check_fix: bool = False,
        llm_typecheck_revert: bool = True,
        direct_llm: bool = False,
        direct_temperature: float | None = 0.0,
        aider_prompt_prefix: str | None = None,
        target_rel_files: set[str] | None = None,
        use_static_filling: bool = True,
        use_context_compression: bool = True,
        use_feedback_propagation: bool = True,
        aider_source_root: Path | None = None,
    ) -> None:
        self.proj_root = proj_root.resolve()
        self.use_backward_inference = use_backward_inference
        self.use_pyrefly = use_pyrefly
        self.model = model
        self.model_metadata_file = model_metadata_file
        self.model_settings_file = model_settings_file
        self.reasoning_effort = reasoning_effort
        self.thinking_tokens = thinking_tokens
        self.check_model_accepts_settings = check_model_accepts_settings
        self.aider_map_tokens = aider_map_tokens
        self.aider_prompt_prefix = aider_prompt_prefix
        self.target_rel_files = {str(Path(p).as_posix()) for p in target_rel_files} if target_rel_files else None
        self.dry_run = dry_run
        self.baseline_path = baseline_path
        self.verbose = verbose
        self.use_llm_hints = use_llm_hints
        self.static_only_pyrefly = static_only_pyrefly
        self.pyrefly_params_llm = pyrefly_params_llm
        self.callee_first_llm = callee_first_llm
        self.pure_callee_first_llm = pure_callee_first_llm
        self.impact_tie_callee_first = impact_tie_callee_first
        self.raw_pyrefly_static = static_only_pyrefly or pyrefly_params_llm
        if static_only_pyrefly:
            static_only = True
            use_pyrefly = True
            use_backward_inference = False
            use_return_inference = False
        if pyrefly_params_llm:
            use_pyrefly = True
            use_backward_inference = False
            use_return_inference = False
        self.static_only = static_only
        self.skip_backward_params = skip_backward_params
        self.use_pyrefly = use_pyrefly
        self.use_backward_inference = use_backward_inference
        self.use_return_inference = use_return_inference
        self.edit_format = edit_format
        self.use_static_filling = use_static_filling
        self.use_context_compression = use_context_compression
        self.use_feedback_propagation = use_feedback_propagation
        self.context_mode = context_mode if use_context_compression else "full"
        self.repo_map_mode = "type" if use_context_compression else "default"
        self.aider_source_root = aider_source_root
        if direct_llm and (not use_context_compression or not use_feedback_propagation):
            raise ValueError("Context/feedback ablations require the Aider backend")
        if use_type_check_fix and (not use_static_filling or not use_feedback_propagation):
            raise ValueError("Post-convergence type-check fixing is outside these ablations")
        self.use_type_check_fix = use_type_check_fix
        self.llm_typecheck_revert = llm_typecheck_revert
        self.direct_llm = direct_llm
        self.direct_temperature = direct_temperature
        self._llm_top_k_override = llm_top_k  # None = auto (5% of total funcs)

        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_name = "direct_llm.log" if direct_llm else "aider.log"
            self.log_file = open(log_dir / log_name, "w", encoding="utf-8")
        else:
            self.log_file = None

        self.backward_workers = backward_workers
        self.llm_top_k: int = 1  # run()에서 프로젝트 파싱 후 확정
        self._llm_no_progress: set[ProjectPath] = set()
        self._llm_sweep_no_progress: int = 0   # 연속으로 전체 sweep해도 진전 없는 횟수
        self._llm_call_counts: dict[ProjectPath, int] = {}  # 함수별 LLM 호출 횟수
        self._llm_exhausted: set[ProjectPath] = set()       # 3회 이상 호출 → 영구 skip
        self._llm_ever_tried: set[ProjectPath] = set()      # 한 번이라도 LLM 호출된 함수
        self._backward_blacklist: set[ProjectPath] = set()  # revert 후 재시도 금지 (legacy whole-function)
        self._backward_param_blacklist: dict[ProjectPath, set[str]] = {}  # static revert 후 param별 재시도 금지
        # LLM이 type-check error를 만들면 즉시 revert하고 현재 sweep에서는 보류.
        # 모든 후보를 한 번 돈 뒤 한꺼번에 풀어 재시도한다.
        self._llm_deferred_blacklist: set[ProjectPath] = set()
        self._llm_typecheck_reverted: set[ProjectPath] = set()
        self._llm_typecheck_feedback: dict[ProjectPath, str] = {}
        self._llm_annotated: set[ProjectPath] = set()      # LLM이 처리한 함수 — backward 제외
        self._permanent_call_default_skip: dict[Path, set[tuple[str, str]]] = {}  # LLM/backward가 쓴 call-default annotation 영구 보호
        # str(ProjectPath) → (file_path, func_name, ret_type): 전체 실행에 걸쳐 유지, pyrefly 후 복원용
        self._subclass_return_written: dict[str, tuple[Path, str, str]] = {}
        self._parent_widen_written: dict[str, tuple[Path, str, str]] = {}
        self._heuristic_return_written: dict[str, tuple[Path, str, str]] = {}
        self._backward_written: dict[Path, dict[str, set[str]]] = {}  # backward가 쓴 (file → func → params) — static만 덮어쓸 때 사용
        # isolated stub lock: LLM이 annotate한 stub의 annotation을 pyrefly 후 복원
        self._isolated_stub_lock: dict[tuple[Path, str], dict] = {}  # (file.resolve(), func_name) → {"params", "return"}
        self._isolated_stub_locked: set[ProjectPath] = set()  # lock 완료된 ProjectPath
        # incremental static propagation 상태
        self._first_static_done: bool = False   # 첫 번째 전체 스캔 완료 여부
        self._next_static_dirty: set[ProjectPath] = set()  # 다음 static run의 focus 기반 dirty set
        # project parse / UsageAnalysis 캐시 (매 라운드 전체 재빌드 방지)
        self._cached_proj: PythonProject | None = None
        self._cached_ua: UsageAnalysis | None = None
        self._cached_backward_engine = None
        self._annotated_sigs_cache: dict[str, tuple[int, dict[ProjectPath, FunctionSignature]]] = {}
        self._pyrefly_pre_snapshot_cache: dict[Path, tuple[int, set[tuple[str, str]], set[tuple[str, str]], set[str]]] = {}
        self._stub_strip_only_cache: dict[tuple[int, ...], dict[Path, set[tuple[str, str]]]] = {}
        self._last_backward_hints: dict[ProjectPath, list[BackwardInferenceResult]] = {}
        self._file_mtimes: dict[Path, float] = {}  # abs_path → last seen mtime
        self._file_hashes: dict[Path, int] = {}    # abs_path → hash(content); pyrefly가 mtime만 바꾸고 내용은 안 바꾸는 경우 reparse 방지
        self._total_sent = 0
        self._total_received = 0
        self._total_reasoning = 0
        self._total_cached = 0
        self._total_llm_calls = 0
        self._llm_attempts: list[dict] = []
        self._default_wrapper_postprocess_module = None
        self._ablation = None
        if not use_static_filling or not use_feedback_propagation:
            from ablation_support import AblationSupport
            self._ablation = AblationSupport(self, log_dir)

    def close(self) -> None:
        if self.log_file is not None and not self.log_file.closed:
            self.log_file.close()
        if self._ablation is not None:
            self._ablation.close()

    def _llm_validation_errors(self, file_path: Path, func_name: str):
        if self._ablation is not None and self._ablation.frozen_root is not None:
            return self._ablation.validation_errors(file_path, func_name)
        return run_pyrefly_check_new_errors(self.proj_root, self.baseline_path)

    def _query_aider(self, *args, **kwargs) -> AiderResult:
        frozen = self._ablation is not None and self._ablation.frozen_root is not None
        if frozen:
            self._ablation.frozen_queries += 1
        try:
            result = run_aider(*args, repo_map_mode=self.repo_map_mode,
                               aider_source_root=self.aider_source_root, **kwargs)
            if frozen and result.success:
                result.success = self._ablation.finish_query(args[1], args[2])
            self._llm_attempts.append({
                "function": args[2], "file": args[1], "success": result.success,
                "tokens_sent": result.tokens_sent, "tokens_received": result.tokens_received,
                "usage_recorded": bool(result.tokens_sent or result.tokens_received),
                "repo_map": self.repo_map_mode, "frozen_context": frozen,
            })
            return result
        finally:
            if frozen:
                self._ablation.restore_context()

    def _postprocess_llm_file(self, file_path: Path, func_name: str, score: FunctionScore) -> None:
        if _narrow_fstring_str_pathlike_annotations_in_file(file_path, func_name):
            print("    [postprocess] narrowed f-string str|bytes|PathLike param annotation")
        promoted = promote_literal_default_str_aliases_in_file(file_path, func_name)
        if promoted:
            print("    [postprocess] promoted literal default str params: "
                  + ", ".join(f"{param}:{alias}" for param, alias in sorted(promoted.items())))
        if self.use_static_filling:
            written = apply_override_assert_parent_hints_to_file(file_path, func_name, score.backward_hints)
            if written:
                print("    [postprocess] applied override parent param hints: " + ", ".join(sorted(written)))
        if self._collapse_user_alias_return_annotation(file_path, func_name, score.path):
            print("    [postprocess] collapsed structural return annotation to user alias")
        changes = self._apply_default_wrapper_postprocess_to_file(file_path)
        if changes:
            print(f"    [postprocess] normalized Default wrapper annotations: {changes}")
        changes = self._apply_name_based_none_postprocess_to_file(file_path)
        if changes:
            print(f"    [postprocess] stripped weak Optional from name-based params: {changes}")

    def _snap_file_call_defaults(self, file_path: Path) -> set[tuple[str, str]]:
        try:
            module = cst.parse_module(file_path.read_text(encoding="utf-8"))
            collector = _CallDefaultCollector()
            module.visit(collector)
            return collector.found
        except Exception:
            return set()

    def _invalidate_backward_hint_cache(
        self,
        paths: set[ProjectPath],
        pipeline: TypeInferencePipeline | None = None,
    ) -> None:
        """Drop cached LLM-selection hints invalidated by changed annotations."""
        if not self.use_feedback_propagation and self._first_static_done:
            return
        if not paths or not self._last_backward_hints:
            return
        invalid = set(paths)
        if pipeline is not None:
            invalid.update(pipeline.get_call_neighbors(paths))
        elif self._cached_ua is not None:
            for path in paths:
                for usage in self._cached_ua.used2user.get(path, []):
                    if usage.is_certain:
                        invalid.add(usage.user)
                for usage in self._cached_ua.user2used.get(path, []):
                    if usage.is_certain:
                        invalid.add(usage.used)
        for path in invalid:
            self._last_backward_hints.pop(path, None)

    def _collapse_user_alias_return_annotation(
        self,
        file_path: Path,
        func_name: str,
        proj_path: ProjectPath,
    ) -> bool:
        ann = _read_function_annotations(file_path, func_name)
        if not ann or not ann.get("return"):
            return False
        current_return = ann["return"]

        proj = self._get_updated_proj()
        if self._cached_ua is None:
            self._cached_ua = UsageAnalysis(proj, add_override_usages=True)
        annotated_sigs = self._read_annotated_sigs_cached(proj)
        engine = BackwardInferenceEngine(self._cached_ua, annotated_sigs)
        collapsed = engine._collapse_type_to_user_alias(current_return, proj_path.module)
        if collapsed is None or collapsed == current_return:
            return False
        return apply_subclass_return_to_file(file_path, func_name, collapsed)

    def _ensure_git_index(self) -> None:
        """git ls-files가 빈 결과를 반환하면 git init + git add -A로 index를 채운다.

        typybenchdata의 stripped 레포는 .git 디렉터리 자체가 없거나, git init만
        돼 있고 커밋이 없는 상태다. git ls-files가 아무것도 반환하지 않으면
        TypeRepoMap의 other_files가 비어 repo map을 통째로 건너뛴다.
        """
        try:
            git_dir = self.proj_root / ".git"
            if not git_dir.exists():
                subprocess.run(["git", "init"], cwd=self.proj_root, capture_output=True)
                subprocess.run(["git", "add", "-A"], cwd=self.proj_root, capture_output=True)
                print(f"    [git] initialized repo + staged all files for TypeRepoMap")
                return

            tracked = subprocess.run(
                ["git", "ls-files"],
                cwd=self.proj_root,
                capture_output=True,
                text=True,
            )
            if not tracked.stdout.strip():
                subprocess.run(["git", "add", "-A"], cwd=self.proj_root, capture_output=True)
                print(f"    [git] staged all files for TypeRepoMap (index was empty)")
        except Exception:
            pass

    def run(self) -> None:
        print(f"\n[*] Project: {self.proj_root}")
        print(
            f"    backward_inference={self.use_backward_inference}, "
            f"backward_parameter_evidence={not self.skip_backward_params}, "
            f"pyrefly={self.use_pyrefly}, llm_top_k={self.llm_top_k}"
        )
        print(f"    static_filling={self.use_static_filling}, "
              f"context_compression={self.use_context_compression}, "
              f"feedback_propagation={self.use_feedback_propagation}, "
              f"context={self.context_mode}, repo_map={self.repo_map_mode}")

        if not self.static_only_pyrefly:
            self._ensure_git_index()

        if (
            self.baseline_path
            and not self.dry_run
            and not self.static_only_pyrefly
            and not self.pyrefly_params_llm
        ):
            run_pyrefly_update_baseline(self.proj_root, self.baseline_path)

        if not self.static_only:
            import math
            _init_proj = parse_project(self.proj_root)
            n_total_funcs = sum(
                1 for e in _init_proj.all_elems() if isinstance(e, PythonFunction)
            )
            if self._llm_top_k_override is not None:
                self.llm_top_k = max(1, self._llm_top_k_override)
            else:
                self.llm_top_k = max(1, math.ceil(n_total_funcs * 0.05))
            print(f"    llm_top_k={self.llm_top_k} (total_funcs={n_total_funcs})")

        round_i = 0
        while True:
            round_i += 1
            print(f"\n{'='*50}")
            print(f"  Round {round_i}")
            print(f"{'='*50}")

            changed = self._run_round(round_i)
            if self.static_only:
                print("\n[*] Static-only propagation complete.")
                break
            if not changed:
                print("\n[*] No progress — converged.")
                break

        # Post-convergence: fix bad-argument-type errors
        if not self.static_only and self.use_type_check_fix:
            self._fix_bad_argument_types()

        if self.log_file:
            self.log_file.close()
        if self._total_sent or self._total_received or self._total_llm_calls:
            reasoning_part = f"  reasoning={self._total_reasoning:,}" if self._total_reasoning else ""
            cached_part = f"  cached={self._total_cached:,}" if self._total_cached else ""
            print(
                f"\n[tokens] total sent={self._total_sent:,}"
                f"  received={self._total_received:,}"
                f"{reasoning_part}"
                f"{cached_part}"
                f"  llm_calls={self._total_llm_calls}"
            )
        print("\n[V] Done.")

    def _llm_protected_func_keys(self) -> dict[Path, set[tuple[str, str]]]:
        protected: dict[Path, set[tuple[str, str]]] = {}
        for pp in self._llm_annotated:
            fp = path_to_file(self.proj_root, pp)
            if fp is None:
                continue
            parts = pp.path.rsplit(".", 1)
            cls = parts[0].split(".")[-1] if len(parts) == 2 else ""
            method = parts[-1]
            protected.setdefault(fp.resolve(), set()).add((cls, method))
        return protected


    def _read_annotated_sigs_cached(
        self, proj: PythonProject,
    ) -> dict[ProjectPath, FunctionSignature]:
        result: dict[ProjectPath, FunctionSignature] = {}
        for mod_name, module in proj.modules.items():
            rel_path = proj.module2src_file.get(mod_name)
            abs_path = (proj.root_dir / rel_path).resolve() if rel_path is not None else None
            try:
                file_hash = self._file_hashes.get(abs_path) if abs_path is not None else None
                if file_hash is None and abs_path is not None:
                    file_hash = hash(abs_path.read_bytes())
            except Exception:
                file_hash = None
            cache_key = str(mod_name)
            cached = self._annotated_sigs_cache.get(cache_key)
            if cached is not None and file_hash is not None and cached[0] == file_hash:
                result.update(cached[1])
                continue
            module_result: dict[ProjectPath, FunctionSignature] = {}
            for elem in module.all_elements():
                if not isinstance(elem, PythonFunction):
                    continue
                sig = elem.get_signature()
                if sig.returns is not None:
                    module_result[elem.path] = sig
            if file_hash is not None:
                self._annotated_sigs_cache[cache_key] = (file_hash, module_result)
            result.update(module_result)
        if self._ablation is not None:
            return self._ablation.signatures(result)
        return result

    def _snapshot_pyrefly_pre_annotations_cached(
        self,
        file_hashes: dict[Path, int],
    ) -> tuple[
        dict[Path, set[tuple[str, str]]],
        dict[Path, set[tuple[str, str]]],
        dict[Path, set[str]],
    ]:
        call_defaults: dict[Path, set[tuple[str, str]]] = {}
        stub_returns: dict[Path, set[tuple[str, str]]] = {}
        return_funcs: dict[Path, set[str]] = {}
        seen: set[Path] = set()
        for py_file in _iter_project_py_files(self.proj_root):
            try:
                rpath = py_file.resolve()
            except Exception:
                rpath = py_file
            seen.add(rpath)
            file_hash = file_hashes.get(rpath)
            cached = self._pyrefly_pre_snapshot_cache.get(rpath)
            if cached is not None and file_hash is not None and cached[0] == file_hash:
                _, calls, stubs, returns = cached
            else:
                calls = set()
                stubs = set()
                returns = set()
                try:
                    module = cst.parse_module(py_file.read_text(encoding="utf-8"))
                    collector = _PyreflyPreSnapshotCollector()
                    module.visit(collector)
                    calls = collector.call_defaults
                    stubs = collector.stub_returns
                    returns = collector.return_funcs
                    if file_hash is not None:
                        self._pyrefly_pre_snapshot_cache[rpath] = (
                            file_hash, calls, stubs, returns,
                        )
                except Exception:
                    if file_hash is not None:
                        self._pyrefly_pre_snapshot_cache[rpath] = (
                            file_hash, set(), set(), set(),
                        )
            if calls:
                call_defaults[rpath] = calls
            if stubs:
                stub_returns[rpath] = stubs
            if returns:
                return_funcs[rpath] = returns
        for rpath in list(self._pyrefly_pre_snapshot_cache):
            if rpath not in seen:
                self._pyrefly_pre_snapshot_cache.pop(rpath, None)
        return call_defaults, stub_returns, return_funcs

    def _get_stub_strip_only(
        self,
        proj: PythonProject,
        annotated_sigs: dict[ProjectPath, FunctionSignature],
    ) -> dict[Path, set[tuple[str, str]]]:
        # Stub body / override relationships are structural; annotation-only
        # writes do not change them.  The pipeline only edits signatures, so one
        # runner-level cache is enough and survives annotation hash changes.
        hash_key = (0,)
        cached = self._stub_strip_only_cache.get(hash_key)
        if cached is not None:
            return cached

        pipeline = TypeInferencePipeline(
            proj, annotated_sigs, use_backward_inference=False,
            ua=self._cached_ua,
        )
        stubs_with_overrides = pipeline.get_stubs_with_overrides()
        isolated_stubs = pipeline.get_isolated_stubs(stubs_with_overrides)
        strip_only: dict[Path, set[tuple[str, str]]] = {}
        for pp in stubs_with_overrides | isolated_stubs:
            fp = path_to_file(self.proj_root, pp)
            if fp is None:
                continue
            cls = pp.path.split(".")[-2] if "." in pp.path else ""
            fn = pp.path.split(".")[-1]
            strip_only.setdefault(fp.resolve(), set()).add((cls, fn))
        self._stub_strip_only_cache[hash_key] = strip_only
        return strip_only


    def _run_static_until_convergence(
        self,
        focus: set["ProjectPath"] | None = None,
    ) -> tuple[int, set["ProjectPath"]]:
        """pyrefly + backward inference를 전파가 멈출 때까지 반복.

        Args:
            focus: None이면 전체 프로젝트 대상. 주어지면 해당 함수 집합과
                   그 1-hop 이웃만 backward inference 대상으로 삼는다.
                   내부 수렴 루프에서 새로 annotated된 함수의 이웃을 자동
                   확장해 transitive propagation을 보장한다.

        Returns:
            (새로 annotation된 함수 수, 새로 annotation된 ProjectPath 집합)
        """
        if not self.use_static_filling:
            return self._ablation.analyze_without_filling(focus=focus)
        total_applied = 0
        newly_annotated_all: set[ProjectPath] = set()
        static_round = 0
        convergence_skip: dict[Path, set[tuple[str, str]]] = {}
        current_focus: set[ProjectPath] | None = set(focus) if focus is not None else None
        if current_focus is not None:
            self._invalidate_backward_hint_cache(current_focus)
        dirty_for_backward: set[ProjectPath] | None = None
        # 정적 분석 전체에서 실제로 쓰여진 annotation 누적 (summary용)
        # key: str(ProjectPath), value: {"params": [(name, type)], "return": str | None}
        _all_static: dict[str, dict] = {}
        # pyrefly가 subclass-return으로 쓴 -> None을 다시 지울 수 있어 무한루프 유발.
        # 한 번 성공적으로 쓴 path는 pyrefly 후 자동 복원됨 (self._subclass_return_written 사용).
        # use_return_inference=False일 때: 이전 실행에서 남은 stub -> None 제거
        # (pyrefly 유무와 무관하게, 루프 진입 전 한 번 실행)
        if not self.use_return_inference and not self.dry_run:
            strip_stub_none_returns(self.proj_root, before={})

        max_static_rounds = 25
        while True:
            static_round += 1
            if static_round > max_static_rounds:
                print(f"    [warn] static convergence stopped after {max_static_rounds} passes")
                break
            step_applied = 0
            t_pass = time.time()
            static_pass_perf_t0 = time.perf_counter()
            pyrefly_elapsed = 0.0
            pyrefly_snapshot_elapsed = 0.0
            pyrefly_infer_elapsed = 0.0
            pyrefly_postprocess_elapsed = 0.0
            pyrefly_postprocess_parts: dict[str, float] = {}
            pyrefly_restore_elapsed = 0.0
            pyrefly_post_snapshot_elapsed = 0.0
            pyrefly_changed_file_count = 0
            parse_sigs_elapsed = 0.0
            stub_strip_elapsed = 0.0
            backward_elapsed = 0.0
            backward_apply_elapsed = 0.0
            subclass_elapsed = 0.0
            return_elapsed = 0.0
            debug_count_elapsed = 0.0
            changed_this_pass: set[ProjectPath] = set()
            # debug: track fully-annotated before/after static pass using the
            # incremental project cache instead of reparsing the whole tree.
            _debug_full_before = get_fully_annotated_set(self._get_updated_proj())

            if self.use_pyrefly and not self.dry_run:
                if self.verbose:
                    print(f"    [v] pass {static_round}: running pyrefly infer...", flush=True)
                pyrefly_t0 = time.perf_counter()
                pyrefly_snapshot_t0 = time.perf_counter()
                pyrefly_hashes_before = _snapshot_project_file_hashes(self.proj_root)
                _before_call_defaults, _before_stub_returns, before_all_returns = (
                    self._snapshot_pyrefly_pre_annotations_cached(pyrefly_hashes_before)
                )
                before_snap = {p.resolve(): v for p, v in _before_call_defaults.items()}
                for path, pairs in self._permanent_call_default_skip.items():
                    before_snap[path.resolve()] = before_snap.get(path.resolve(), set()) | pairs
                for path, pairs in convergence_skip.items():
                    before_snap[path.resolve()] = before_snap.get(path.resolve(), set()) | pairs
                # pyrefly 실행 전 snapshot: LLM 또는 subclass-return-inference가 합법적으로
                # 쓴 -> None은 보호해야 하므로 use_return_inference 여부와 무관하게 항상 찍음.
                before_stub = {p.resolve(): v for p, v in _before_stub_returns.items()}
                # LLM이 이미 annotate한 모든 함수 보호: 복잡한 tuple return도 LLM이 쓴 건 strip 금지
                pyrefly_snapshot_elapsed = time.perf_counter() - pyrefly_snapshot_t0

                pyrefly_infer_t0 = time.perf_counter()
                run_pyrefly(self.proj_root, parameter_types=self.raw_pyrefly_static)
                pyrefly_infer_elapsed = time.perf_counter() - pyrefly_infer_t0
                pyrefly_changed_files = _changed_files_from_hashes(self.proj_root, pyrefly_hashes_before)
                pyrefly_changed_file_count = len(pyrefly_changed_files)

                pyrefly_postprocess_t0 = time.perf_counter()

                if self.raw_pyrefly_static:
                    pyrefly_postprocess_elapsed = 0.0
                    n_stripped = 0
                    pyrefly_restore_elapsed = 0.0
                    pyrefly_post_snapshot_elapsed = 0.0
                else:

                    def _time_pyrefly_postprocess_part(name, fn):
                        _part_t0 = time.perf_counter()
                        _result = fn()
                        pyrefly_postprocess_parts[name] = time.perf_counter() - _part_t0
                        return _result

                    _time_pyrefly_postprocess_part(
                        "repair_callable",
                        lambda: repair_invalid_callable_annotations(self.proj_root, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "strip_bad_import",
                        lambda: strip_invalid_processed_root_imports(self.proj_root, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "strip_invalid",
                        lambda: strip_invalid_runtime_annotation_types(self.proj_root, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "strip_static_excluded",
                        lambda: strip_static_excluded_param_annotations(
                            self.proj_root,
                            files=pyrefly_changed_files,
                            protected_funcs=self._llm_protected_func_keys(),
                        ),
                    )
                    # pyrefly가 LLM이 쓴 stub -> None을 제거했으면 복원
                    _time_pyrefly_postprocess_part(
                        "restore_stub_none",
                        lambda: restore_stub_none_returns(self.proj_root, before=before_stub, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "strip_notimplemented",
                        lambda: strip_not_implemented_type_annotations(self.proj_root),
                    )
                    _time_pyrefly_postprocess_part(
                        "simplify_union",
                        lambda: simplify_redundant_union_annotations(
                            self.proj_root,
                            proj_for_subtypes=(self._cached_ua.project if self._cached_ua is not None else None),
                            alias_engine=self._cached_backward_engine,
                            files=pyrefly_changed_files,
                        ),
                    )
                    _time_pyrefly_postprocess_part(
                        "collapse_io",
                        lambda: collapse_io_anystr_unions(self.proj_root),
                    )
                    _time_pyrefly_postprocess_part(
                        "strip_overload",
                        lambda: strip_overload_none_pollution(
                            self.proj_root,
                            protected_funcs=self._llm_protected_func_keys(),
                            files=pyrefly_changed_files,
                        ),
                    )
                    _time_pyrefly_postprocess_part(
                        "replace_private",
                        lambda: replace_private_return_types(self.proj_root, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "restore_max_dict",
                        lambda: restore_max_dict_value_alias_returns(self.proj_root, files=pyrefly_changed_files),
                    )
                    if STRIP_BAD_SUM_RETURNS:
                        _time_pyrefly_postprocess_part(
                            "strip_bad_sum",
                            lambda: strip_bad_sum_returns(self.proj_root, files=pyrefly_changed_files),
                        )
                    _time_pyrefly_postprocess_part(
                        "strip_complex_return",
                        lambda: strip_complex_return_types(
                            self.proj_root, before=before_stub,
                            protected_funcs=before_all_returns,
                            files=pyrefly_changed_files,
                        ),
                    )
                    _time_pyrefly_postprocess_part(
                        "simplify_self_union",
                        lambda: simplify_self_union_return_types(self.proj_root, files=pyrefly_changed_files),
                    )
                    _time_pyrefly_postprocess_part(
                        "talib_return",
                        lambda: repair_talib_wrapper_return_types(self.proj_root, files=pyrefly_changed_files),
                    )
                    n_stripped = _time_pyrefly_postprocess_part(
                        "strip_call_default",
                        lambda: strip_call_default_annotations(
                            self.proj_root, before=before_snap,
                            never_strip=self._permanent_call_default_skip,
                            files=pyrefly_changed_files,
                        ),
                    )
                    pyrefly_postprocess_elapsed = time.perf_counter() - pyrefly_postprocess_t0

                    pyrefly_restore_t0 = time.perf_counter()
                    # strip_stub_none_returns는 parse_project 이후 _strip_only 계산 뒤에 호출됨
                    # pyrefly 또는 strip_stub_none_returns가 제거한 subclass-return annotation 복원
                    for _key, (_fp, _fn, _rt) in self._subclass_return_written.items():
                        apply_subclass_return_to_file(_fp, _fn, _rt)
                    # pyrefly가 제거한 parent-widen annotation 복원
                    for _key, (_fp, _fn, _rt) in self._parent_widen_written.items():
                        apply_subclass_return_to_file(_fp, _fn, _rt)
                    # pyrefly가 제거한 heuristic return annotation 복원
                    for _key, (_fp, _fn, _rt) in self._heuristic_return_written.items():
                        apply_subclass_return_to_file(_fp, _fn, _rt)
                    pyrefly_restore_elapsed = time.perf_counter() - pyrefly_restore_t0

                    pyrefly_post_snapshot_t0 = time.perf_counter()
                    # snapshot AFTER strip so only annotations that survived stripping
                    # enter convergence_skip (prevents stripped default-only annotations
                    # like _ARG from being re-protected in later rounds)
                    snap_post_strip = snapshot_call_default_annotations(self.proj_root, files=pyrefly_changed_files)
                    for path, pairs in snap_post_strip.items():
                        rpath = path.resolve()
                        new_surviving = pairs - before_snap.get(rpath, set())
                        if new_surviving:
                            convergence_skip.setdefault(rpath, set()).update(new_surviving)
                    pyrefly_post_snapshot_elapsed = time.perf_counter() - pyrefly_post_snapshot_t0
                pyrefly_elapsed = time.perf_counter() - pyrefly_t0
                if self.verbose:
                    print(f"    [v] pyrefly done ({time.time()-t_pass:.1f}s)"
                          + (f", stripped {n_stripped} call-default annotations" if n_stripped else ""),
                          flush=True)

            if self.raw_pyrefly_static:
                proj = self._get_updated_proj()
                n_full = count_fully_annotated(proj)
                static_pass_elapsed = time.perf_counter() - static_pass_perf_t0
                mode_name = "pyrefly-only" if self.static_only_pyrefly else "pyrefly-params+llm"
                print(f"    static pass {static_round}: {mode_name} ({n_full} fully annotated)")
                print(
                    f"    [time] static pass {static_round} detail: total={static_pass_elapsed:.2f}s "
                    f"pyrefly={pyrefly_elapsed:.2f}s "
                    f"pyrefly_detail=(snapshot={pyrefly_snapshot_elapsed:.2f}s, "
                    f"infer={pyrefly_infer_elapsed:.2f}s, "
                    f"postprocess={pyrefly_postprocess_elapsed:.2f}s, "
                    f"postprocess_files={pyrefly_changed_file_count}, "
                    f"postprocess_parts=, "
                    f"restore={pyrefly_restore_elapsed:.2f}s, "
                    f"post_snapshot={pyrefly_post_snapshot_elapsed:.2f}s) "
                    f"parse_sigs=0.00s stub_strip=0.00s backward=0.00s "
                    f"apply_validate_subclass=0.00s subclass=0.00s return=0.00s "
                    f"debug_count=0.00s",
                    flush=True,
                )
                break

            parse_sigs_t0 = time.perf_counter()
            if self.verbose:
                print(f"    [v] pass {static_round}: parsing project...", flush=True)
            proj = self._get_updated_proj()   # pyrefly/backward가 수정한 파일만 재파싱
            if self._cached_ua is None:
                self._cached_ua = UsageAnalysis(proj, add_override_usages=True)
            annotated_sigs = self._read_annotated_sigs_cached(proj)
            if current_focus is not None:
                focus_extra = _module_dict_dispatch_focus_extra(
                    current_focus, self._cached_ua, annotated_sigs,
                )
                if focus_extra:
                    current_focus.update(focus_extra)
                    print(f"    [focus] +{len(focus_extra)} module-dict dispatch target(s)")
            parse_sigs_elapsed = time.perf_counter() - parse_sigs_t0
            if self.verbose:
                print(f"    [v] parse+sigs done ({time.time()-t_pass:.1f}s)", flush=True)

            stub_strip_t0 = time.perf_counter()
            # strip_stub_none_returns에 쓸 strip_only 계산 (pyrefly 이후 proj 재사용)
            if self.use_pyrefly and not self.dry_run:
                _strip_only = self._get_stub_strip_only(proj, annotated_sigs)
                # apply_subclass_return_to_file이 before_stub 이후에 -> None을 쓰므로
                # strip_stub_none_returns가 그것을 지우지 않도록 before_stub에 추가 보호
                for _key, (_sr_fp, _sr_fn, _sr_rt) in self._subclass_return_written.items():
                    if _sr_rt == "None":
                        _sr_parts = _sr_fn.rsplit(".", 1)
                        _sr_cls = _sr_parts[0].split(".")[-1] if len(_sr_parts) == 2 else ""
                        _sr_method = _sr_parts[-1]
                        before_stub.setdefault(Path(_sr_fp).resolve(), set()).add((_sr_cls, _sr_method))
                for _key, (_pw_fp, _pw_fn, _pw_rt) in self._parent_widen_written.items():
                    if _pw_rt == "None":
                        _pw_parts = _pw_fn.rsplit(".", 1)
                        _pw_cls = _pw_parts[0].split(".")[-1] if len(_pw_parts) == 2 else ""
                        _pw_method = _pw_parts[-1]
                        before_stub.setdefault(Path(_pw_fp).resolve(), set()).add((_pw_cls, _pw_method))
                for _key, (_hr_fp, _hr_fn, _hr_rt) in self._heuristic_return_written.items():
                    if _hr_rt == "None":
                        _hr_parts = _hr_fn.rsplit(".", 1)
                        _hr_cls = _hr_parts[0].split(".")[-1] if len(_hr_parts) == 2 else ""
                        _hr_method = _hr_parts[-1]
                        before_stub.setdefault(Path(_hr_fp).resolve(), set()).add((_hr_cls, _hr_method))
                # LLM이 쓴 stub -> None도 보호: LLM이 명시적으로 선택한 타입이므로
                # strip_stub_none_returns가 지우면 안 됨
                for _llm_pp in self._llm_annotated:
                    _llm_fp = path_to_file(self.proj_root, _llm_pp)
                    if _llm_fp is None:
                        continue
                    _llm_parts = _llm_pp.path.rsplit(".", 1)
                    _llm_cls = _llm_parts[0].split(".")[-1] if len(_llm_parts) == 2 else ""
                    _llm_method = _llm_parts[-1]
                    before_stub.setdefault(_llm_fp.resolve(), set()).add((_llm_cls, _llm_method))
                n_stub_stripped = strip_stub_none_returns(self.proj_root, before=before_stub, strip_only=_strip_only)
            else:
                n_stub_stripped = 0

            # Isolated stub lock 복원: pyrefly/stripping이 LLM annotation을 지웠으면 되살림
            n_locked_restored = 0
            if self._isolated_stub_lock and not self.dry_run:
                for (_lock_fp, _lock_fn), _locked in self._isolated_stub_lock.items():
                    if _apply_locked_annotation(_lock_fp, _lock_fn, _locked):
                        n_locked_restored += 1

            # pyrefly가 overload stub에 붙인 -> None을 strip_stub_none_returns가
            # 지운 뒤에야 wrapper pollution을 정확히 판단할 수 있다.
            # 예: SSLTransport._ssl_io_loop overload -> _wrap_ssl_read return 오염.
            n_overload_pollution_stripped = (
                strip_overload_none_pollution(
                    self.proj_root,
                    protected_funcs=self._llm_protected_func_keys(),
                    files=_strip_only.keys() if '_strip_only' in locals() else None,
                ) if (self.use_pyrefly and not self.dry_run) else 0
            )

            # strip_stub_none_returns, overload pollution strip, and lock restoration
            # write files after the project cache was parsed above. Refresh immediately
            # so this same backward pass does not see stale annotations.
            if n_stub_stripped or n_locked_restored or n_overload_pollution_stripped:
                proj = self._get_updated_proj()
                annotated_sigs = self._read_annotated_sigs_cached(proj)
                if self.verbose:
                    print(
                        f"    [v] refreshed project after post-pyrefly writes "
                        f"(stub_stripped={n_stub_stripped}, "
                        f"overload_pollution={n_overload_pollution_stripped}, "
                        f"locks={n_locked_restored})",
                        flush=True,
                    )

            stub_strip_elapsed = time.perf_counter() - stub_strip_t0

            if self.use_backward_inference:
                backward_t0 = time.perf_counter()
                pipeline = TypeInferencePipeline(
                    proj, annotated_sigs, use_backward_inference=True,
                    backward_engine=self._cached_backward_engine,
                    ua=self._cached_ua,
                )
                self._cached_backward_engine = pipeline._backward
                if current_focus is not None:
                    init_focus_extra = pipeline.get_subclass_init_neighbors(current_focus)
                    if init_focus_extra:
                        current_focus.update(init_focus_extra)
                        print(f"    [focus] +{len(init_focus_extra)} subclass __init__ target(s)")
                if self.verbose:
                    focus_msg = f", focus={len(current_focus)}" if current_focus is not None else ""
                    print(f"    [v] apply_backward_inference (workers={self.backward_workers}{focus_msg})...", flush=True)
                hints_map = (
                    {}
                    if self.skip_backward_params
                    else pipeline.apply_backward_inference(
                        workers=self.backward_workers, verbose=self.verbose,
                        focus=current_focus,
                        dirty=dirty_for_backward,
                    )
                )
                # Reuse current-convergence hints during LLM candidate selection.
                # Accumulate across static passes, but first drop hints for paths
                # recomputed in this pass so stale results do not survive when a
                # later pass learns that a target no longer has usable hints.
                for _hint_path in getattr(pipeline, "_last_backward_targets", set()):
                    self._last_backward_hints.pop(_hint_path, None)
                if self.target_rel_files is not None:
                    hints_map = {p: h for p, h in hints_map.items() if self._is_target_project_path(p)}
                self._last_backward_hints.update(hints_map)
                backward_elapsed = time.perf_counter() - backward_t0
                backward_apply_t0 = time.perf_counter()
                backward_write_elapsed = 0.0
                backward_validate_elapsed = 0.0
                if self.verbose:
                    print(f"    [v] backward done ({time.time()-t_pass:.1f}s), hints={len(hints_map)}", flush=True)

                # blacklist / LLM 처리 함수 제외 후 적용, 실제로 쓴 것 추적
                annotated_in_pass: dict[Path, dict[str, set[str]]] = {}
                # (file_path, func_name) → 실제로 annotation을 쓴 ProjectPath
                src_proj_path: dict[tuple[Path, str], ProjectPath] = {}
                backward_write_t0 = time.perf_counter()
                batch_by_file: dict[Path, list[tuple[ProjectPath, str, list[BackwardInferenceResult], set[str] | None]]] = {}
                for path, hints in hints_map.items():
                    if path in self._backward_blacklist:
                        continue
                    param_blacklist = self._backward_param_blacklist.get(path, set())
                    if param_blacklist:
                        hints = [h for h in hints if h.param_name not in param_blacklist]
                        if not hints:
                            continue
                    if path in self._llm_annotated:
                        continue
                    file_path = path_to_file(self.proj_root, path)
                    if file_path is None:
                        continue
                    func_name = path.path  # 전체 경로 (예: "ClassName.method") — 동명 메서드 구분용
                    if self.dry_run:
                        print(f"    [dry:static] {path}: "
                              + ", ".join(f"{h.param_name}:{_normalize_type_for_file(h.inferred_type, file_path)}" for h in hints))
                        step_applied += 1
                        continue
                    prev_backward = self._backward_written.get(file_path.resolve(), {}).get(func_name, set())
                    batch_by_file.setdefault(file_path, []).append((
                        path, func_name, hints, prev_backward,
                    ))

                for file_path, items in batch_by_file.items():
                    written_by_func = apply_backward_inference_batch_to_file(
                        file_path,
                        [(func_name, hints, allow_overwrite)
                         for _path, func_name, hints, allow_overwrite in items],
                    )
                    if not written_by_func:
                        continue
                    for path, func_name, hints, _allow_overwrite in items:
                        written = written_by_func.get(func_name, set())
                        if not written:
                            continue
                        # _ensure_none_for_none_defaults는 여기서 호출하지 않는다.
                        # _none_default_params가 이미-annotation된 파라미터도 포함하므로
                        # backward inference 자체가 str → str | None으로 widening한다.
                        # 이 함수를 여기서 호출하면 backward와 무한루프가 발생한다.
                        annotated_in_pass.setdefault(file_path, {})[func_name] = written
                        src_proj_path[(file_path, func_name)] = path
                        newly_annotated_all.add(path)
                        changed_this_pass.add(path)
                        for param in written:
                            self._permanent_call_default_skip.setdefault(file_path.resolve(), set()).add((func_name, param))
                        self._backward_written.setdefault(file_path.resolve(), {}).setdefault(func_name, set()).update(written)
                        direct_parts = [f"{h.param_name}:{_normalize_type_for_file(h.inferred_type, file_path)}"
                                        for h in hints if not h.hint_only and h.param_name in written]
                        hint_parts   = [f"{h.param_name}:{_normalize_type_for_file(h.inferred_type, file_path)}"
                                        for h in hints if h.hint_only]
                        msg = f"    [backward] {path}: " + ", ".join(direct_parts)
                        if hint_parts:
                            msg += "  (hints: " + ", ".join(hint_parts) + ")"
                        print(msg)
                        debug_parts = [
                            _format_static_apply_debug(h)
                            for h in hints
                            if not h.hint_only and h.param_name in written
                            and ("+" in h.source or _static_hint_has_unknown(h))
                        ]
                        if debug_parts:
                            print("      [backward-debug] " + "; ".join(debug_parts))
                        step_applied += 1
                        key = str(path)
                        entry = _all_static.setdefault(key, {"params": [], "return": None})
                        for h in hints:
                            if not h.hint_only and h.param_name in written:
                                entry["params"] = [
                                    (name, typ) for name, typ in entry["params"]
                                    if name != h.param_name
                                ]
                                entry["params"].append((h.param_name, _normalize_type_for_file(h.inferred_type, file_path)))

                backward_write_elapsed = time.perf_counter() - backward_write_t0

                # pyrefly로 검증 — 새 에러 유발한 annotation 즉시 revert
                if self.baseline_path and annotated_in_pass and not self.dry_run:
                    backward_validate_t0 = time.perf_counter()
                    reverted = self._validate_and_revert(annotated_in_pass, proj)
                    backward_validate_elapsed = time.perf_counter() - backward_validate_t0
                    # revert된 에러 위치 뿐 아니라, 실제로 annotation을 쓴 원본 path도 blacklist
                    extra_blacklist: set[ProjectPath] = set()
                    for pp in reverted:
                        fp = path_to_file(self.proj_root, pp)
                        fn = pp.path.split(".")[-1]
                        src = src_proj_path.get((fp, fn))
                        if src and src != pp:
                            extra_blacklist.add(src)
                    for pp in reverted | extra_blacklist:
                        fp = path_to_file(self.proj_root, pp)
                        if fp is None:
                            continue
                        file_ann = annotated_in_pass.get(fp, {})
                        params = file_ann.get(pp.path) or file_ann.get(pp.path.split(".")[-1], set())
                        if params:
                            self._backward_param_blacklist.setdefault(pp, set()).update(params)
                        else:
                            self._backward_blacklist.add(pp)
                    step_applied -= len(reverted)

                subclass_t0 = time.perf_counter()
                # subclass return type inference: stub/abstract base method에 override 구현체의 return type 전파
                if not self.dry_run:
                    subclass_returns = pipeline.apply_subclass_return_inference()
                    for sub_path, ret_type in subclass_returns.items():
                        if sub_path in self._llm_annotated:
                            continue
                        if _too_many_class_types(ret_type):
                            continue
                        file_path = path_to_file(self.proj_root, sub_path)
                        if file_path is None:
                            continue
                        func_name = sub_path.path
                        key = str(sub_path)
                        if apply_subclass_return_to_file(file_path, func_name, ret_type):
                            print(f"    [subclass-return] {sub_path}: -> {ret_type}")
                            step_applied += 1
                            changed_this_pass.add(sub_path)
                            self._subclass_return_written[key] = (file_path, func_name, ret_type)

                # parent return widening: 자식 override 타입이 부모를 확장하면 부모 타입 업데이트
                if not self.dry_run:
                    parent_widenings = pipeline.apply_parent_return_widening()
                    for pw_path, pw_type in parent_widenings.items():
                        if pw_path in self._llm_annotated:
                            continue
                        if _too_many_class_types(pw_type):
                            continue
                        file_path = path_to_file(self.proj_root, pw_path)
                        if file_path is None:
                            continue
                        func_name = pw_path.path
                        if apply_subclass_return_to_file(file_path, func_name, pw_type):
                            print(f"    [parent-widen] {pw_path}: -> {pw_type}")
                            step_applied += 1
                            changed_this_pass.add(pw_path)
                            self._parent_widen_written[str(pw_path)] = (file_path, func_name, pw_type)

                # subclass param type inference: stub/abstract base method의 파라미터 타입을 override에서 전파
                if not self.dry_run:
                    subclass_params = pipeline.apply_subclass_param_inference()
                    for sub_path, param_types in subclass_params.items():
                        if sub_path in self._llm_annotated:
                            continue
                        file_path = path_to_file(self.proj_root, sub_path)
                        if file_path is None:
                            continue
                        func_name = sub_path.path
                        # class type 3개 이상인 param 타입은 제외
                        filtered_params = {
                            p: t for p, t in param_types.items()
                            if not _is_static_excluded_param_name(p)
                            and not _too_many_class_types(t)
                        }
                        if not filtered_params:
                            continue
                        if apply_subclass_param_to_file(file_path, func_name, filtered_params):
                            print(f"    [subclass-param] {sub_path}: {filtered_params}")
                            # Protect subclass-propagated default-param annotations
                            # from strip_call_default_annotations in later static
                            # convergence passes. Otherwise the same annotation is
                            # stripped and re-added forever.
                            convergence_skip.setdefault(file_path.resolve(), set()).update(
                                (func_name, param_name) for param_name in filtered_params
                            )
                            step_applied += 1
                            changed_this_pass.add(sub_path)
                subclass_elapsed = time.perf_counter() - subclass_t0
                backward_apply_elapsed = time.perf_counter() - backward_apply_t0
                if backward_apply_elapsed >= 5.0:
                    print(
                        f"    [time] apply/validate detail: total={backward_apply_elapsed:.2f}s "
                        f"write={backward_write_elapsed:.2f}s "
                        f"validate={backward_validate_elapsed:.2f}s "
                        f"subclass={subclass_elapsed:.2f}s",
                        flush=True,
                    )

            return_t0 = time.perf_counter()
            # static return type inference: use_backward_inference와 무관하게 항상 실행
            if not self.dry_run and self.use_return_inference:
                _ret_pipeline = (
                    pipeline if self.use_backward_inference
                    else TypeInferencePipeline(proj, annotated_sigs, use_backward_inference=True)
                )
                return_types = _ret_pipeline.apply_return_type_inference()
                for ret_path, ret_type in return_types.items():
                    if ret_path in self._llm_annotated:
                        continue
                    if _too_many_class_types(ret_type):
                        continue
                    if _is_complex_pyrefly_return(ret_type):
                        continue
                    file_path = path_to_file(self.proj_root, ret_path)
                    if file_path is None:
                        continue
                    func_name = ret_path.path
                    if apply_subclass_return_to_file(file_path, func_name, ret_type):
                        print(f"    [return-infer] {ret_path}: -> {ret_type}")
                        step_applied += 1
                        changed_this_pass.add(ret_path)
                        _all_static.setdefault(str(ret_path), {"params": [], "return": None})["return"] = ret_type
                        self._heuristic_return_written[str(ret_path)] = (file_path, func_name, ret_type)
            return_elapsed = time.perf_counter() - return_t0

            debug_count_t0 = time.perf_counter()
            _debug_proj_after = self._get_updated_proj()
            n_full = count_fully_annotated(_debug_proj_after)
            focus_msg = f", focus={len(current_focus)}" if current_focus is not None else ""
            debug_count_elapsed = time.perf_counter() - debug_count_t0
            static_pass_elapsed = time.perf_counter() - static_pass_perf_t0
            print(f"    static pass {static_round}: +{step_applied} backward  "
                  f"({n_full} fully annotated{focus_msg})")
            print(
                f"    [time] static pass {static_round} detail: total={static_pass_elapsed:.2f}s "
                f"pyrefly={pyrefly_elapsed:.2f}s "
                f"pyrefly_detail=(snapshot={pyrefly_snapshot_elapsed:.2f}s, "
                f"infer={pyrefly_infer_elapsed:.2f}s, "
                f"postprocess={pyrefly_postprocess_elapsed:.2f}s, "
                f"postprocess_files={pyrefly_changed_file_count}, "
                f"postprocess_parts="
                f"{','.join(f'{k}:{v:.2f}s' for k, v in sorted(pyrefly_postprocess_parts.items(), key=lambda kv: kv[1], reverse=True))}, "
                f"restore={pyrefly_restore_elapsed:.2f}s, "
                f"post_snapshot={pyrefly_post_snapshot_elapsed:.2f}s) "
                f"parse_sigs={parse_sigs_elapsed:.2f}s "
                f"stub_strip={stub_strip_elapsed:.2f}s backward={backward_elapsed:.2f}s "
                f"apply_validate_subclass={backward_apply_elapsed:.2f}s "
                f"subclass={subclass_elapsed:.2f}s return={return_elapsed:.2f}s "
                f"debug_count={debug_count_elapsed:.2f}s",
                flush=True,
            )
            # debug: print functions that lost fully-annotated status
            _debug_full_after = get_fully_annotated_set(_debug_proj_after)
            _debug_lost = _debug_full_before - _debug_full_after
            _debug_gained = _debug_full_after - _debug_full_before
            if _debug_lost:
                print(f"    [debug] lost fully-annotated ({len(_debug_lost)}): {sorted(str(p) for p in _debug_lost)}")
            if _debug_gained:
                print(f"    [debug] gained fully-annotated ({len(_debug_gained)}): {sorted(str(p) for p in _debug_gained)}")

            total_applied += step_applied
            if step_applied == 0 or self.dry_run:
                break  # 더 이상 전파 없음 (dry-run은 파일을 수정하지 않으므로 1회만 수행)

            # After the first full-project scan, later convergence passes only
            # need to revisit functions affected by newly written annotations.
            # Keeping the scan full makes late passes reprocess hundreds of
            # unchanged targets for tiny gains (for example rich pass 3).
            if self.use_backward_inference:
                focus_seed = set(changed_this_pass)
                if focus_seed:
                    neighbors = pipeline.get_call_neighbors(focus_seed)
                    next_focus = focus_seed | neighbors
                    self._invalidate_backward_hint_cache(next_focus)
                    current_focus = next_focus
                    dirty_for_backward = focus_seed
                else:
                    current_focus = set()
                    dirty_for_backward = set()

        # 이번 수렴 실행에서 발견한 pyrefly call-default annotation을 다음 라운드를 위해 영구 보호
        for path, pairs in convergence_skip.items():
            self._permanent_call_default_skip.setdefault(path.resolve(), set()).update(pairs)

        if _all_static:
            print(f"  [static summary] {len(_all_static)} function(s) annotated:")
            for path_str, info in sorted(_all_static.items()):
                parts_str = ", ".join(f"{n}:{t}" for n, t in info["params"])
                ret_str = f" -> {info['return']}" if info["return"] else ""
                print(f"    {path_str}: {parts_str}{ret_str}")

        return total_applied, newly_annotated_all

    def _load_type_alias_postprocess_module(self):
        if self._default_wrapper_postprocess_module is None:
            import importlib.util

            script_path = Path(__file__).resolve().parent / "experiments" / "postprocess_type_aliases.py"
            spec = importlib.util.spec_from_file_location(
                "_statictyper_postprocess_type_aliases", script_path
            )
            if spec is None or spec.loader is None:
                return None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._default_wrapper_postprocess_module = module
        return self._default_wrapper_postprocess_module

    def _apply_default_wrapper_postprocess_to_file(self, file_path: Path) -> int:
        """Normalize Default/DefaultPlaceholder annotations after an LLM edit."""
        try:
            module = self._load_type_alias_postprocess_module()
            if module is None:
                return 0
            callable_signatures = module._build_callable_signature_map(self.proj_root)
            return module._apply_default_placeholder_strip(
                file_path,
                callable_signatures=callable_signatures,
                dry_run=False,
            )
        except Exception as exc:
            if self.verbose:
                print(
                    f"    [postprocess] Default wrapper cleanup failed: {exc}",
                    flush=True,
                )
            return 0

    def _apply_name_based_none_postprocess_to_file(self, file_path: Path) -> int:
        """Remove weak Optional from parse_* and simple decompress params after LLM edits."""
        try:
            module = self._load_type_alias_postprocess_module()
            if module is None:
                return 0
            return module._apply_name_based_spurious_none_strip(file_path, dry_run=False)
        except Exception as exc:
            if self.verbose:
                print(
                    f"    [postprocess] name-based None cleanup failed: {exc}",
                    flush=True,
                )
            return 0

    def _repair_callable_arrow_return_annotation(self, src: str) -> tuple[str, int]:
        """Repair LLM-written `(A) -> B` return annotations to Callable."""
        pattern = re.compile(
            r"(?m)^(?P<indent>\s*)def\s+(?P<name>[A-Za-z_]\w*)"
            r"(?P<params>\([^\n]*?\))\s*->\s*\((?P<args>[^\n()]*)\)"
            r"\s*->\s*(?P<ret>[^:\n]+):"
        )

        changed = 0

        def repl(match: re.Match) -> str:
            nonlocal changed
            args = match.group("args").strip()
            ret = match.group("ret").strip()
            if not args or not ret:
                return match.group(0)
            changed += 1
            return (
                f"{match.group('indent')}def {match.group('name')}"
                f"{match.group('params')} -> Callable[[{args}], {ret}]:"
            )

        fixed = pattern.sub(repl, src)
        if changed and "Callable" not in fixed:
            fixed = "from typing import Callable\n" + fixed
        return fixed, changed

    def _format_llm_syntax_feedback(
        self,
        file_path: Path,
        func_name: str,
        error: Exception,
    ) -> str:
        try:
            rel = file_path.relative_to(self.proj_root)
        except ValueError:
            rel = file_path
        return "\n".join([
            "Previous LLM attempt was reverted because it made the file syntactically invalid.",
            "Return annotations must be valid Python type expressions; for function types use Callable[[...], ...].",
            f"Syntax parser error in {rel} while editing {func_name}: {error}",
        ])

    def _validate_llm_syntax_or_revert(
        self,
        file_path: Path,
        func_name: str,
        proj_path: ProjectPath,
        before_src: str,
    ) -> bool:
        """Reject LLM edits that leave the file unparsable.

        Syntax errors must never be kept, even on a final retry, because they
        make later libcst/static passes fail for the whole file.
        """
        try:
            src = file_path.read_text(encoding="utf-8")
            cst.parse_module(src)
            _ast_mod.parse(src)
            return True
        except Exception as exc:
            src = file_path.read_text(encoding="utf-8")
            repaired, repair_count = self._repair_callable_arrow_return_annotation(src)
            if repair_count:
                try:
                    cst.parse_module(repaired)
                    _ast_mod.parse(repaired)
                    file_path.write_text(repaired, encoding="utf-8")
                    print(
                        "    [syntax-repair] converted `(A) -> B` return annotation "
                        f"to Callable in {file_path.name}: {repair_count}"
                    )
                    return True
                except Exception as repair_exc:
                    exc = repair_exc
            self._llm_typecheck_feedback[proj_path] = self._format_llm_syntax_feedback(
                file_path, func_name, exc
            )
            try:
                file_path.write_text(before_src, encoding="utf-8")
            except Exception as restore_exc:
                print(f"    [syntax-revert] failed to restore {file_path.name}: {restore_exc}")
                return False
            self._llm_deferred_blacklist.add(proj_path)
            self._llm_typecheck_reverted.add(proj_path)
            self._llm_annotated.discard(proj_path)
            self._next_static_dirty.discard(proj_path)
            self._isolated_stub_locked.discard(proj_path)
            self._isolated_stub_lock.pop((file_path.resolve(), func_name), None)
            print(
                f"    [syntax-revert] {proj_path}: LLM edit made {file_path.name} unparsable; "
                "deferred for next sweep"
            )
            print(f"      [syntax-error] {exc}")
            return False

    def _format_llm_typecheck_feedback(
        self,
        file_path: Path,
        func_name: str,
        errors: list[PyreflyError],
    ) -> str:
        lines = [
            "Previous LLM attempt was reverted because it introduced pyrefly errors.",
            "Avoid repeating the same annotations; prefer existing imports or fully qualified names.",
        ]
        annotations = _read_function_annotations(file_path, func_name)
        if annotations:
            params = annotations.get("params") or {}
            ret = annotations.get("return")
            if params or ret:
                lines.append("Types used in the failed attempt:")
                for name, typ in sorted(params.items()):
                    lines.append(f"  - {name}: {typ}")
                if ret:
                    lines.append(f"  - return: {ret}")
        lines.append("pyrefly errors from that attempt:")
        for error in errors[:5]:
            try:
                rel = error.file_path.relative_to(self.proj_root)
            except ValueError:
                rel = error.file_path
            msg = f" - {error.message}" if error.message else ""
            lines.append(f"  - {rel}:{error.line}{msg}")
        if len(errors) > 5:
            lines.append(f"  ... and {len(errors) - 5} more")
        return "\n".join(lines)


    def _validate_llm_edit_or_revert(
        self,
        file_path: Path,
        func_name: str,
        proj_path: ProjectPath,
        before_src: str,
        before_errors: list[PyreflyError] | None = None,
        keep_on_failure: bool = False,
    ) -> bool:
        """Validate one LLM edit with pyrefly; restore file on new errors.

        Returns True if the edit is kept, False if reverted/deferred.
        """
        if not self.dry_run and not self._validate_llm_syntax_or_revert(
            file_path, func_name, proj_path, before_src
        ):
            return False
        if not self.llm_typecheck_revert or self.baseline_path is None or self.dry_run:
            return True
        after_errors = self._llm_validation_errors(file_path, func_name)
        if before_errors is not None:
            before_keys = {_pyrefly_error_key(error) for error in before_errors}
            errors = [
                error for error in after_errors
                if _pyrefly_error_key(error) not in before_keys
            ]
        else:
            errors = after_errors
        if errors:
            annotations = _read_function_annotations(file_path, func_name) or {}
            edited_params = set((annotations.get("params") or {}).keys())
            if edited_params:
                errors = [
                    error for error in errors
                    if not _is_default_wrapper_mismatch_error(error.message, edited_params)
                ]
        if not errors:
            self._llm_typecheck_feedback.pop(proj_path, None)
            return True
        if keep_on_failure:
            self._llm_typecheck_feedback.pop(proj_path, None)
            print(
                f"    [typecheck-keep] {proj_path}: final LLM attempt still caused "
                f"{len(errors)} new pyrefly error(s); keeping annotation"
            )
            for error in errors[:3]:
                try:
                    rel = error.file_path.relative_to(self.proj_root)
                except ValueError:
                    rel = error.file_path
                msg = f" - {error.message}" if error.message else ""
                print(f"      [typecheck-error] {rel}:{error.line}{msg}")
            if len(errors) > 3:
                print(f"      [typecheck-error] ... {len(errors) - 3} more")
            return True
        self._llm_typecheck_feedback[proj_path] = self._format_llm_typecheck_feedback(
            file_path, func_name, errors
        )
        try:
            file_path.write_text(before_src, encoding="utf-8")
        except Exception as e:
            print(f"    [typecheck-revert] failed to restore {file_path.name}: {e}")
            return False
        self._llm_deferred_blacklist.add(proj_path)
        self._llm_typecheck_reverted.add(proj_path)
        self._llm_annotated.discard(proj_path)
        self._next_static_dirty.discard(proj_path)
        self._isolated_stub_locked.discard(proj_path)
        self._isolated_stub_lock.pop((file_path.resolve(), func_name), None)
        print(
            f"    [typecheck-revert] {proj_path}: LLM edit caused "
            f"{len(errors)} new pyrefly error(s); deferred for next sweep"
        )
        for error in errors[:3]:
            try:
                rel = error.file_path.relative_to(self.proj_root)
            except ValueError:
                rel = error.file_path
            msg = f" - {error.message}" if error.message else ""
            print(f"      [typecheck-error] {rel}:{error.line}{msg}")
        if len(errors) > 3:
            print(f"      [typecheck-error] ... {len(errors) - 3} more")
        return False

    def _validate_and_revert(
        self,
        annotated: dict[Path, dict[str, set[str]]],
        proj: PythonProject,
    ) -> set[ProjectPath]:
        """
        pyrefly check로 새 에러 확인.
        에러 위치에서 culprit 함수를 찾아 annotation revert 후 blacklist에 추가할 ProjectPath 반환.

        귀속 규칙:
          - 에러 줄이 우리가 annotate한 함수 내부 → 그 함수
          - 에러 줄이 우리가 annotate한 함수를 호출하는 곳 → 그 callee
        """
        validate_total_t0 = time.perf_counter()
        check_t0 = time.perf_counter()
        errors = run_pyrefly_check_new_errors(self.proj_root, self.baseline_path)
        check_elapsed = time.perf_counter() - check_t0
        if not errors:
            if check_elapsed >= 2.0:
                print(f"    [time] validate detail: check={check_elapsed:.2f}s no-new-errors", flush=True)
            return set()

        print(
            f"    [typecheck-revert:static] static annotations caused "
            f"{len(errors)} new pyrefly error(s)",
            flush=True,
        )
        for error in errors[:8]:
            try:
                rel = error.file_path.relative_to(self.proj_root)
            except ValueError:
                rel = error.file_path
            msg = f" - {error.message}" if error.message else ""
            print(f"      [typecheck-error] {rel}:{error.line}{msg}", flush=True)
        if len(errors) > 8:
            print(f"      [typecheck-error] ... {len(errors) - 8} more", flush=True)

        # file → list of (func_path_str, start_line, end_line, ProjectPath)
        index_t0 = time.perf_counter()
        pos_index: dict[Path, list[tuple[str, int, int, ProjectPath]]] = {}
        for func in proj.all_funcs():
            src_rel = proj.module2src_file.get(func.path.module)
            if src_rel is None:
                continue
            abs_file = (self.proj_root / src_rel).resolve()
            pos = proj.modules[func.path.module].elem2pos.get(func.path.path)
            if pos is None:
                continue
            pos_index.setdefault(abs_file, []).append((
                func.path.path.split(".")[-1],
                pos.start.line,
                pos.end.line,
                func.path,
            ))

        index_elapsed = time.perf_counter() - index_t0
        usage_t0 = time.perf_counter()
        ua = self._cached_ua if self._cached_ua is not None else UsageAnalysis(proj)
        usage_elapsed = time.perf_counter() - usage_t0

        to_revert: set[ProjectPath] = set()
        to_revert_params: dict[ProjectPath, set[str]] = {}
        attribution: dict[ProjectPath, list[str]] = {}

        def _error_label(error: PyreflyError) -> str:
            try:
                rel = error.file_path.relative_to(self.proj_root)
            except ValueError:
                rel = error.file_path
            msg = f" - {error.message}" if error.message else ""
            return f"{rel}:{error.line}{msg}"

        def _message_param_names(message: str) -> set[str]:
            return _pyrefly_message_param_names(message)

        def _is_default_wrapper_mismatch(message: str, params: set[str]) -> bool:
            return _is_default_wrapper_mismatch_error(message, params)

        call_names_by_line: dict[tuple[Path, int], set[str]] = {}

        def _call_name(node: _ast_mod.AST) -> str | None:
            if isinstance(node, _ast_mod.Name):
                return node.id
            if isinstance(node, _ast_mod.Attribute):
                base = _call_name(node.value)
                return f"{base}.{node.attr}" if base else node.attr
            return None

        def _call_names_covering_line(abs_file: Path, line: int) -> set[str]:
            key = (abs_file, line)
            if key in call_names_by_line:
                return call_names_by_line[key]
            names: set[str] = set()
            try:
                tree = _ast_mod.parse(abs_file.read_text(encoding="utf-8"))
            except Exception:
                call_names_by_line[key] = names
                return names

            class _CallLineVisitor(_ast_mod.NodeVisitor):
                def visit_Call(self, node: _ast_mod.Call) -> None:
                    start = getattr(node, "lineno", None)
                    end = getattr(node, "end_lineno", start)
                    if start is not None and end is not None and start <= line <= end:
                        name = _call_name(node.func)
                        if name:
                            names.add(name)
                    self.generic_visit(node)

            _CallLineVisitor().visit(tree)
            call_names_by_line[key] = names
            return names

        def _usage_matches_error_line(usage: ProjectUsage, call_names: set[str]) -> bool:
            if not call_names:
                return False
            used_parts = usage.used.path.split(".")
            for call_name in call_names:
                call_parts = call_name.split(".")
                if not call_parts:
                    continue
                # Constructor call: Text(...) resolves to Text.__init__.
                if (
                    used_parts[-1:] == ["__init__"]
                    and len(used_parts) >= 2
                    and call_parts[-1] == used_parts[-2]
                ):
                    return True
                # Method/function call: Text.from_ansi(...) or module_func(...).
                if len(used_parts) >= len(call_parts) and used_parts[-len(call_parts):] == call_parts:
                    return True
                if used_parts[-1] == call_parts[-1] and len(call_parts) == 1:
                    return True
            return False

        attribute_t0 = time.perf_counter()
        for error in errors:
            abs_file = error.file_path.resolve()
            funcs_in_file = pos_index.get(abs_file, [])

            # 에러 줄을 포함하는 가장 안쪽 함수 찾기
            enclosing: ProjectPath | None = None
            best_size = float("inf")
            for fname, start, end, ppath in funcs_in_file:
                if start <= error.line <= end and (end - start) < best_size:
                    best_size = end - start
                    enclosing = ppath

            if enclosing is None:
                continue

            file_path = path_to_file(self.proj_root, enclosing)
            enc_func_name = enclosing.path.split(".")[-1]
            ann_in_file = annotated.get(file_path, {}) if file_path else {}

            if enclosing.path in ann_in_file or enc_func_name in ann_in_file:
                # 직접: 에러가 우리가 annotate한 함수 내부.
                # 메시지가 특정 parameter를 지목하면 그 parameter만 되돌린다.
                # 예: list.extend(iterable=...) 에러는 enclosing 함수의 style과 무관하다.
                annotated_params = ann_in_file.get(enclosing.path) or ann_in_file.get(enc_func_name, set())
                message_params = _message_param_names(error.message)
                if message_params:
                    related_params = annotated_params & message_params
                    if not related_params:
                        continue
                    if _is_default_wrapper_mismatch(error.message, related_params):
                        continue
                    to_revert_params.setdefault(enclosing, set()).update(related_params)
                elif _is_default_wrapper_mismatch(error.message, annotated_params):
                    continue
                to_revert.add(enclosing)
                attribution.setdefault(enclosing, []).append(
                    f"direct in {enclosing}: {_error_label(error)}"
                )
            else:
                # 간접: enclosing 함수가 호출하는 함수 중 우리가 annotate한 것.
                # Only call-argument errors should be attributed to callees.
                # Errors such as bad-function-definition belong to the enclosing
                # function itself and otherwise falsely revert unrelated callees
                # like Text.__init__ because Pretty.__rich_console__ calls Text(...).
                if (
                    "[bad-argument-type]" not in error.message
                    and "[unknown-name]" not in error.message
                ):
                    continue
                call_names = _call_names_covering_line(abs_file, error.line)
                for usage in ua.user2used.get(enclosing, []):
                    if not usage.is_certain:
                        continue
                    if not _usage_matches_error_line(usage, call_names):
                        continue
                    callee_file = path_to_file(self.proj_root, usage.used)
                    callee_full = usage.used.path
                    callee_func = callee_full.split(".")[-1]
                    callee_ann = annotated.get(callee_file, {}) if callee_file else {}
                    if callee_full in callee_ann or callee_func in callee_ann:
                        annotated_params = callee_ann.get(callee_full) or callee_ann.get(callee_func, set())
                        message_params = _message_param_names(error.message)
                        if message_params:
                            related_params = annotated_params & message_params
                            if not related_params:
                                continue
                            to_revert_params.setdefault(usage.used, set()).update(related_params)
                        to_revert.add(usage.used)
                        attribution.setdefault(usage.used, []).append(
                            f"via caller {enclosing}: {_error_label(error)}"
                        )

        attribute_elapsed = time.perf_counter() - attribute_t0

        # Revert
        revert_t0 = time.perf_counter()
        for proj_path in to_revert:
            file_path = path_to_file(self.proj_root, proj_path)
            if file_path is None:
                continue
            file_ann = annotated.get(file_path, {})
            # full path 우선, 없으면 method name만으로 조회 (module-level 함수)
            full_path = proj_path.path
            func_name = full_path.split(".")[-1]
            params = to_revert_params.get(proj_path) or file_ann.get(full_path) or file_ann.get(func_name, set())
            if revert_param_annotations(file_path, full_path, params):
                print(f"    [revert] {proj_path}: {params}")
                for reason in attribution.get(proj_path, [])[:3]:
                    print(f"      [revert-cause] {reason}", flush=True)
                if len(attribution.get(proj_path, [])) > 3:
                    print(
                        f"      [revert-cause] ... {len(attribution[proj_path]) - 3} more",
                        flush=True,
                    )

        revert_elapsed = time.perf_counter() - revert_t0
        validate_total_elapsed = time.perf_counter() - validate_total_t0
        if validate_total_elapsed >= 2.0:
            print(
                f"    [time] validate detail: total={validate_total_elapsed:.2f}s "
                f"check={check_elapsed:.2f}s index={index_elapsed:.2f}s "
                f"usage={usage_elapsed:.2f}s attribute={attribute_elapsed:.2f}s "
                f"revert={revert_elapsed:.2f}s",
                flush=True,
            )

        return to_revert

    def _fix_bad_argument_types(self) -> int:
        """bad-argument-type pyrefly 에러를 분석하고 callee param annotation 수정.

        각 에러에 대해:
          1. callee 함수 특정
          2. filtered context 빌드 (callee 본문 + caller 콜사이트 스니펫)
          3. LLM에 parameter annotation 수정 요청

        Returns:
            LLM 호출 횟수 (callee 기준으로 그룹화).
        """
        print("\n[bad-argument-type] Checking for argument type mismatches...")
        errors = run_pyrefly_bad_arg_errors(self.proj_root)
        if not errors:
            print("  [bad-argument-type] No errors found.")
            return 0
        print(f"  [bad-argument-type] {len(errors)} error(s) found.")

        proj = parse_project(self.proj_root)
        from usage_analysis import UsageAnalysis as _UA
        ua = _UA(proj)
        annotated_sigs = self._read_annotated_sigs_cached(proj)

        # Group errors by callee function string
        callee_groups: dict[str, list[BadArgumentError]] = {}
        for err in errors:
            callee_groups.setdefault(err.callee_func, []).append(err)

        llm_calls = 0
        for callee_str, err_list in callee_groups.items():
            callee_proj_path = _find_proj_path_by_str(proj, callee_str)
            if callee_proj_path is None:
                print(f"  [bad-argument-type] callee not in project: {callee_str}")
                continue

            callee_file = path_to_file(self.proj_root, callee_proj_path)
            if callee_file is None:
                print(f"  [bad-argument-type] file not found for: {callee_proj_path}")
                continue

            rel_file = str(callee_file.relative_to(self.proj_root))

            # Build context: callee filtered context + per-error caller snippets
            context_parts: list[str] = []

            callee_ctx = build_filtered_context(callee_file, callee_proj_path, ua, annotated_sigs)
            context_parts.append(f"# {rel_file}\n{callee_ctx}")

            seen_callsites: set[tuple[Path, int]] = set()
            for err in err_list:
                key = (err.callsite_file, err.callsite_line)
                if key in seen_callsites:
                    continue
                seen_callsites.add(key)
                snippet = _find_enclosing_func_source(err.callsite_file, err.callsite_line)
                if snippet:
                    try:
                        caller_rel = str(err.callsite_file.relative_to(self.proj_root))
                    except ValueError:
                        caller_rel = str(err.callsite_file)
                    context_parts.append(
                        f"# Caller in {caller_rel} (line {err.callsite_line},"
                        f" passes `{err.actual_type}` to `{err.param_name}`):\n{snippet}"
                    )

            filtered_content = "\n\n".join(context_parts)

            # Build static_hints describing the mismatches
            mismatch_lines = [
                f"  - `{e.param_name}`: declared `{e.declared_type}`,"
                f" callers pass `{e.actual_type}`"
                for e in err_list
            ]
            static_hints = "\n".join(mismatch_lines)

            print(f"  [bad-argument-type] Fixing {callee_proj_path.path}:")
            for line in mismatch_lines:
                print(f"   {line}")

            if self.dry_run:
                print(f"    [dry] would call aider on {rel_file}::{callee_proj_path.path}")
                llm_calls += 1
                continue

            snap_before = self._snap_file_call_defaults(callee_file)
            aider_t0 = time.perf_counter()
            aider_result = run_aider(
                self.proj_root,
                rel_file,
                callee_proj_path.path,
                static_hints,
                model=self.model,
                model_metadata_file=self.model_metadata_file,
                model_settings_file=self.model_settings_file,
                reasoning_effort=self.reasoning_effort,
                thinking_tokens=self.thinking_tokens,
                check_model_accepts_settings=self.check_model_accepts_settings,
                map_tokens=self.aider_map_tokens,
                aider_verbose=self.verbose,
                prompt_prefix=self.aider_prompt_prefix,
                log_file=self.log_file,
                edit_format=self.edit_format,
                context_mode="filtered",
                filtered_content=filtered_content,
                prompt_template=BAD_ARG_PROMPT_TEMPLATE,
            )
            aider_elapsed = time.perf_counter() - aider_t0
            _aider_timings = dict(aider_result.timings)
            _aider_timings["total"] = aider_elapsed
            print(
                "    [time] aider detail: "
                + " ".join(f"{k}={v:.2f}s" for k, v in _aider_timings.items()),
                flush=True,
            )
            self._total_sent += aider_result.tokens_sent
            self._total_received += aider_result.tokens_received
            self._total_reasoning += aider_result.tokens_reasoning
            self._total_cached += aider_result.tokens_cached
            self._total_llm_calls += 1
            llm_calls += 1

            new_pairs = self._snap_file_call_defaults(callee_file) - snap_before
            if new_pairs:
                self._permanent_call_default_skip.setdefault(callee_file.resolve(), set()).update(new_pairs)

            if aider_result.tokens_sent:
                reasoning_part = f"  reasoning={aider_result.tokens_reasoning:,}" if aider_result.tokens_reasoning else ""
                cached_part = f"  cached={aider_result.tokens_cached:,}" if aider_result.tokens_cached else ""
                print(
                    f"    [tokens] sent={aider_result.tokens_sent:,}"
                    f"  received={aider_result.tokens_received:,}"
                    f"{reasoning_part}"
                    f"{cached_part}  elapsed={aider_elapsed:.1f}s"
                )

        return llm_calls

    def _get_updated_proj(self) -> PythonProject:
        """캐시된 PythonProject를 반환하되, mtime이 바뀐 파일만 다시 파싱해 업데이트."""
        if self._cached_proj is None:
            proj = parse_project(self.proj_root)
            self._cached_proj = proj
            # mtime + content hash 초기화
            for mod_name, rel_path in proj.module2src_file.items():
                abs_path = proj.root_dir / rel_path
                try:
                    content = abs_path.read_bytes()
                    self._file_mtimes[abs_path] = abs_path.stat().st_mtime
                    self._file_hashes[abs_path] = hash(content)
                except OSError:
                    pass
            return proj

        proj = self._cached_proj
        changed: list[str] = []
        for mod_name, rel_path in proj.module2src_file.items():
            abs_path = proj.root_dir / rel_path
            try:
                mtime = abs_path.stat().st_mtime
            except OSError:
                continue
            if mtime == self._file_mtimes.get(abs_path):
                continue  # mtime 동일 → 변경 없음
            # mtime이 바뀐 경우 content hash로 실제 변경 여부 확인
            try:
                content = abs_path.read_bytes()
            except OSError:
                continue
            content_hash = hash(content)
            self._file_mtimes[abs_path] = mtime   # mtime은 항상 갱신
            if content_hash == self._file_hashes.get(abs_path):
                continue  # pyrefly 등이 mtime만 건드리고 내용은 그대로 → skip
            self._file_hashes[abs_path] = content_hash
            # 내용이 실제로 바뀐 파일만 재파싱
            try:
                src_text = content.decode("utf-8", errors="replace")
                repaired_text, repaired_changed = repair_invalid_callable_annotations_in_text(src_text)
                if repaired_changed:
                    abs_path.write_text(repaired_text, encoding="utf-8")
                    src_text = repaired_text
                    content = repaired_text.encode("utf-8")
                    self._file_hashes[abs_path] = hash(content)
                cst_mod = remove_comments(parse_module_with_ast_fallback(src_text))
                if cst_mod is not None:
                    new_mod = PythonModule.from_cst(cst_mod, mod_name)
                    proj.modules[mod_name] = new_mod
                    changed.append(mod_name)
                    # UsageAnalysis caches must point at the same CST nodes as
                    # the reparsed module.  Updating only path2elem leaves
                    # mod2analysis.node2qnames keyed by old nodes, so local
                    # inference can miss calls inside changed functions.
                    if self._cached_ua is not None:
                        for elem in new_mod.all_elements():
                            self._cached_ua.path2elem[elem.path] = elem
                        new_analysis = ModuleAnalysis(new_mod)
                        new_analysis.update_superclasses_()
                        self._cached_ua.mod2analysis[mod_name] = new_analysis
                        self._cached_backward_engine = None
            except Exception:
                pass

        if changed:
            print(f"  [proj cache] reparsed {len(changed)} changed module(s): "
                  f"{', '.join(changed[:5])}{'...' if len(changed) > 5 else ''}")
        return proj

    def _is_target_project_path(self, proj_path: ProjectPath) -> bool:
        if self.target_rel_files is None:
            return True
        file_path = path_to_file(self.proj_root, proj_path)
        if file_path is None:
            return False
        try:
            rel = file_path.relative_to(self.proj_root).as_posix()
        except ValueError:
            return False
        return rel in self.target_rel_files

    def _filter_target_paths(self, paths: set[ProjectPath] | None) -> set[ProjectPath] | None:
        if paths is None or self.target_rel_files is None:
            return paths
        return {p for p in paths if self._is_target_project_path(p)}

    def _filter_target_scores(self, scores):
        if self.target_rel_files is None:
            return list(scores)
        return [s for s in scores if self._is_target_project_path(s.path)]

    def _run_round(self, round_i: int) -> bool:
        """한 라운드 = 정적 전파 수렴 + LLM 1회. 진전이 있으면 True 반환."""
        round_t0 = time.perf_counter()

        aider_only = not self.use_backward_inference and not self.use_pyrefly

        proj = self._get_updated_proj()
        n_before = count_fully_annotated(proj)
        static_sig_fps_before = signature_fingerprints_for_dirty(proj)
        static_done_before = get_fully_annotated_set(proj) if self.verbose else set()
        print(f"  [*] Fully annotated: {n_before} functions")

        # 1. 정적 전파 (pyrefly + backward) — aider-only면 스킵
        if aider_only or (not self.use_feedback_propagation and self._first_static_done):
            static_applied = 0
            static_elapsed = 0.0
        else:
            print("\n  [static propagation]")
            static_t0 = time.perf_counter()

            # incremental focus: 첫 라운드는 전체 스캔, 이후는 dirty set 이웃만
            if not self._first_static_done or not self._next_static_dirty:
                static_focus = None
            else:
                _ua_focus = self._cached_ua or UsageAnalysis(proj, add_override_usages=True)
                static_focus = set(self._next_static_dirty)
                return_flow_extra: set[ProjectPath] = set()
                for p in self._next_static_dirty:
                    caller_paths = {usage.user for usage in _ua_focus.used2user.get(p, [])}
                    for caller in caller_paths:
                        static_focus.add(caller)
                        # If p's newly learned return type is assigned inside the caller
                        # and then passed onward, the downstream callee needs a chance to
                        # re-run. Use a cheap one-hop widening over the caller's callees.
                        for downstream in _ua_focus.user2used.get(caller, []):
                            if downstream.is_certain:
                                return_flow_extra.add(downstream.used)
                    for usage in _ua_focus.user2used.get(p, []):
                        static_focus.add(usage.used)
                static_focus.update(return_flow_extra)
                extra_msg = (
                    f", return-flow +{len(return_flow_extra)}"
                    if return_flow_extra else ""
                )
                print(f"  [static] incremental focus: {len(static_focus)} functions "
                      f"(dirty={len(self._next_static_dirty)}{extra_msg})")

            static_focus = self._filter_target_paths(static_focus)
            static_applied, newly_static_paths = self._run_static_until_convergence(focus=static_focus)
            proj_after_static = self._get_updated_proj()
            static_dirty_paths = diff_signature_fingerprints(
                static_sig_fps_before,
                signature_fingerprints_for_dirty(proj_after_static),
            )
            self._first_static_done = True
            # The static pass itself already runs to convergence.  Carrying every
            # static-produced signature diff into the next outer round makes the
            # incremental focus balloon back toward a full backward pass.  The
            # next round should be seeded by successful LLM edits below.
            self._next_static_dirty = set()

            static_elapsed = time.perf_counter() - static_t0
            print(f"  [time] static propagation: {static_elapsed:.1f}s")
            if self.pyrefly_params_llm and self.baseline_path and not self.dry_run:
                run_pyrefly_update_baseline(self.proj_root, self.baseline_path)
            if self.verbose:
                print(f"  [v] static final dirty signatures: {len(static_dirty_paths)}", flush=True)

            if self.verbose and static_applied > 0:
                static_done_after = get_fully_annotated_set(proj_after_static)
                newly_static_verbose = sorted(str(p) for p in static_done_after - static_done_before)
                if newly_static_verbose:
                    print(f"  [v] Functions completed by static analysis ({len(newly_static_verbose)}):")
                    for p in newly_static_verbose:
                        print(f"      {p}")

        if self._ablation is not None and not self.use_feedback_propagation:
            self._ablation.freeze()

        if self.static_only:
            return static_applied > 0

        # 2. LLM 후보 선택 — pyrefly/subclass-return 등 backward 이외의 정적 기여분도
        # 파일을 바꿀 수 있으므로, static_applied와 무관하게 항상 재파싱한다.
        # (예: backward=0이지만 pyrefly가 return type을 추가해 완전히 annotated된 경우,
        #  재파싱 없이 stale CST를 쓰면 select_next가 해당 함수를 candidate로 잘못 선택)
        candidate_t0 = time.perf_counter()
        candidate_parse_t0 = time.perf_counter()
        proj = self._get_updated_proj()   # static phase가 수정한 파일만 재파싱
        annotated_sigs = self._read_annotated_sigs_cached(proj)
        candidate_parse_elapsed = time.perf_counter() - candidate_parse_t0
        # UsageAnalysis: call graph은 annotation 추가와 무관하므로 캐시 재사용
        candidate_ua_t0 = time.perf_counter()
        ua_built = False
        if self._cached_ua is None:
            self._cached_ua = UsageAnalysis(proj, add_override_usages=True)
            ua_built = True
        _ua = self._cached_ua if self.context_mode != "full" else None
        candidate_ua_elapsed = time.perf_counter() - candidate_ua_t0
        print(f"\n  [LLM] Selecting candidates (top_k={self.llm_top_k})...")
        candidate_pipeline_t0 = time.perf_counter()
        pipeline = (
            self._ablation.frozen_pipeline
            if self._ablation is not None and self._ablation.frozen_pipeline is not None
            else TypeInferencePipeline(
                proj, annotated_sigs,
                use_backward_inference=self.use_backward_inference,
                ua=self._cached_ua,
                backward_engine=self._cached_backward_engine,
            )
        )
        if self.use_backward_inference:
            self._cached_backward_engine = pipeline._backward
        candidate_pipeline_elapsed = time.perf_counter() - candidate_pipeline_t0
        # static progress로 새 annotation이 생기면 이전 실패 기록 초기화
        if static_applied > 0:
            self._llm_no_progress.clear()
            self._llm_sweep_no_progress = 0
        candidate_select_t0 = time.perf_counter()
        if aider_only:
            all_candidates = pipeline.select_in_order()
        elif self.pure_callee_first_llm:
            all_candidates = pipeline.select_pure_callee_first(top_k=None)
        elif self.callee_first_llm:
            all_candidates = pipeline.select_impact_callee_first(top_k=None)
        else:
            richness_top_n = (
                max(self.llm_top_k * 4, 64)
                + len(self._llm_exhausted)
                + len(self._llm_deferred_blacklist)
                + len(self._llm_no_progress)
            )
            all_candidates = pipeline.select_next(
                top_k=None,
                cached_hints=self._last_backward_hints,
                richness_top_n=richness_top_n,
                impact_tie_callee_first=self.impact_tie_callee_first,
            )
        candidate_select_elapsed = time.perf_counter() - candidate_select_t0
        all_candidates = self._filter_target_scores(all_candidates)
        if not self.use_feedback_propagation:
            # Selection evidence stays frozen; completion tracking uses real output.
            done = get_fully_annotated_set(proj)
            all_candidates = [s for s in all_candidates if s.path not in done]
        hint_stats = getattr(pipeline, "_last_select_hint_stats", {})
        candidate_filter_t0 = time.perf_counter()
        # exhausted/deferred만 제외, no_progress는 뒤로 밀어서 fresh 함수를 우선 선출
        non_exhausted = [
            c for c in all_candidates
            if c.path not in self._llm_exhausted
            and c.path not in self._llm_deferred_blacklist
        ]
        if not non_exhausted and self._llm_deferred_blacklist:
            print(
                f"  [LLM] Releasing {len(self._llm_deferred_blacklist)} "
                f"typecheck-deferred candidate(s)."
            )
            self._llm_no_progress.clear()
            self._llm_deferred_blacklist.clear()
            non_exhausted = [c for c in all_candidates if c.path not in self._llm_exhausted]
        # isolated stubs: pyrefly가 -> None으로 채워 select_next에 안 잡힐 수 있으므로 강제 주입
        _isolated_all = self._filter_target_paths(pipeline.get_isolated_stubs()) or set()
        _existing_paths = {c.path for c in non_exhausted}
        _isolated_inject = [
            FunctionScore(path=p, cascade_count=0, is_stub=True)
            for p in _isolated_all
            if p not in self._llm_exhausted
            and p not in self._llm_deferred_blacklist
            and p not in self._isolated_stub_locked
            and p not in _existing_paths
        ]
        non_exhausted = non_exhausted + _isolated_inject
        candidates = sorted(
            non_exhausted,
            key=lambda c: (c.is_stub, c.path in self._llm_no_progress),  # stub 뒤로, no_progress 뒤로
        )[:self.llm_top_k]
        # cascade_count=0인 non-stub 함수가 top-k에 들어오지 못해 영원히 시도되지 않는
        # 문제 방지: 선택된 후보가 모두 이미 시도된 함수(ever_tried)이면 미시도 non-stub
        # 함수를 1개 주입해 반드시 처리 기회를 부여한다.
        _never_tried_nonstub = [
            c for c in non_exhausted
            if not c.is_stub and c.path not in self._llm_ever_tried
            and c.path not in {s.path for s in candidates}
        ]
        if _never_tried_nonstub:
            if all(c.path in self._llm_ever_tried for c in candidates):
                # 선택된 후보 전부 재시도 — 미시도 non-stub 1개를 끝에 추가
                candidates = list(candidates) + [_never_tried_nonstub[0]]
            elif len(candidates) < self.llm_top_k:
                # top_k에 여유가 있으면 추가
                candidates = list(candidates) + [_never_tried_nonstub[0]]
        candidate_filter_elapsed = time.perf_counter() - candidate_filter_t0
        candidate_elapsed = time.perf_counter() - candidate_t0
        aider_api_elapsed = 0.0
        print(f"  [time] candidate selection: {candidate_elapsed:.1f}s")
        print(
            f"  [time] candidate detail: parse={candidate_parse_elapsed:.2f}s "
            f"ua={candidate_ua_elapsed:.2f}s({'built' if ua_built else 'cached'}) "
            f"pipeline={candidate_pipeline_elapsed:.2f}s "
            f"select={candidate_select_elapsed:.2f}s "
            f"hint_window={int(hint_stats.get('window', 0))} "
            f"hint_cache={int(hint_stats.get('hits', 0))}/{int(hint_stats.get('misses', 0))} "
            f"hint_infer={float(hint_stats.get('infer_time', 0.0)):.2f}s "
            f"hint_score={float(hint_stats.get('richness_time', 0.0)):.2f}s "
            f"filter={candidate_filter_elapsed:.2f}s "
            f"all={len(all_candidates)} non_exhausted={len(non_exhausted)} selected={len(candidates)}",
            flush=True,
        )

        if not non_exhausted:
            round_elapsed = time.perf_counter() - round_t0
            if all_candidates:
                print("  [LLM] No candidates — all done (all exhausted).")
            else:
                print("  [LLM] No candidates — all done.")
            _llm_api_label = "direct LLM" if self.direct_llm else "aider"
            print(f"  [time] {_llm_api_label} API: {aider_api_elapsed:.1f}s")
            print(
                f"  [time] Round {round_i}: static={static_elapsed:.1f}s, "
                f"candidate={candidate_elapsed:.1f}s, "
                f"llm_api={aider_api_elapsed:.1f}s, total={round_elapsed:.1f}s"
            )
            return static_applied > 0

        # 3. aider 실행 (상위 top-k 후보 순차 처리)
        # Earlier LLM calls in the same round may annotate callees that later
        # candidates depend on. Refresh signatures/hints lazily before the next
        # candidate instead of waiting for the next static round.
        llm_context_dirty = False
        for i, score in enumerate(candidates, start=1):
            print(
                f"  [LLM] Selected #{i}: {score.path}  "
                f"(richness={score.richness_score:.2f}, impact={score.cascade_count})"
            )

            if llm_context_dirty and self.use_feedback_propagation:
                proj = self._get_updated_proj()
                annotated_sigs = self._read_annotated_sigs_cached(proj)
                if self.use_backward_inference and self._cached_ua is not None:
                    self._cached_backward_engine = BackwardInferenceEngine(
                        self._cached_ua, annotated_sigs,
                    )
                    elem = self._cached_ua.path2elem.get(score.path)
                    if isinstance(elem, PythonFunction):
                        score.backward_hints = self._cached_backward_engine.infer(elem)
                        if not self.use_static_filling:
                            score.backward_hints = self._ablation.retained_hints(
                                score.path, score.backward_hints,
                            )
                _ua = self._cached_ua if self.context_mode != "full" else None
                llm_context_dirty = False

            file_path = path_to_file(self.proj_root, score.path)
            if file_path is None:
                print(f"  [!] File not found for {score.path}")
                continue

            rel_file = str(file_path.relative_to(self.proj_root))
            func_name = score.path.path
            _existing_annotations = _read_function_annotations(file_path, func_name) or {}
            _annotated_params = set((_existing_annotations.get("params") or {}).keys())
            static_hints = _format_static_hints(
                score,
                include_hints=self.use_llm_hints,
                annotated_params=_annotated_params,
            )
            retry_feedback = self._llm_typecheck_feedback.get(score.path)
            if retry_feedback:
                static_hints = f"{static_hints}\n\n### Previous failed LLM attempt:\n{retry_feedback}"

            print(f"  [LLM] → {rel_file}::{func_name}")
            print(textwrap.indent(static_hints, "    [hint] "))
            if self.dry_run:
                print(f"    [dry] would call {'direct LLM' if self.direct_llm else 'aider'}")
                continue

            # 같은 라운드 내 이전 LLM 호출이 이미 annotate했을 수 있음 — CST로 재확인
            if _is_func_fully_annotated_in_file(file_path, func_name):
                print(f"    [skip] already fully annotated by earlier LLM call this round")
                # tried/exhausted 처리: 이 함수를 계속 재선택해 무한루프 방지
                self._llm_ever_tried.add(score.path)
                self._llm_no_progress.add(score.path)
                continue

            snap_before = self._snap_file_call_defaults(file_path)
            try:
                llm_src_before = file_path.read_text(encoding="utf-8")
            except Exception:
                llm_src_before = ""
            llm_errors_before = (
                self._llm_validation_errors(file_path, func_name)
                if self.llm_typecheck_revert and self.baseline_path and not self.dry_run
                else None
            )
            aider_t0 = time.perf_counter()
            # Build filtered content if needed
            context_t0 = time.perf_counter()
            query_root = (
                self._ablation.frozen_root
                if self._ablation is not None and self._ablation.frozen_root is not None
                else self.proj_root
            )
            query_file = query_root / rel_file
            context_ua = (
                self._ablation.frozen_pipeline.ua
                if query_root != self.proj_root else _ua
            )
            if self.context_mode != "full" and _ua is not None:
                if self.context_mode == "project-filtered":
                    typed_engine = None
                    if self.direct_llm:
                        typed_engine = self._cached_backward_engine
                        if typed_engine is None:
                            typed_engine = BackwardInferenceEngine(_ua, annotated_sigs)
                    filtered_content = build_project_filtered_context(
                        query_root,
                        query_file,
                        score.path,
                        context_ua,
                        annotated_sigs,
                        typed_engine=typed_engine,
                        enable_typed_edges=self.direct_llm,
                    )
                else:
                    filtered_content = build_filtered_context(
                        query_file, score.path, context_ua, annotated_sigs
                    )
            else:
                filtered_content = None
            aider_context_elapsed = time.perf_counter() - context_t0
            if self.direct_llm:
                aider_result = run_direct_llm(
                    self.proj_root,
                    rel_file,
                    func_name,
                    static_hints,
                    model=self.model,
                    log_file=self.log_file,
                    context_content=filtered_content,
                    temperature=self.direct_temperature,
                )
                llm_label = "direct-llm"
            else:
                aider_result = self._query_aider(
                    query_root,
                    rel_file,
                    func_name,
                    static_hints,
                    model=self.model,
                    model_metadata_file=self.model_metadata_file,
                    model_settings_file=self.model_settings_file,
                    reasoning_effort=self.reasoning_effort,
                    thinking_tokens=self.thinking_tokens,
                    check_model_accepts_settings=self.check_model_accepts_settings,
                    map_tokens=self.aider_map_tokens,
                    aider_verbose=self.verbose,
                    prompt_prefix=self.aider_prompt_prefix,
                    log_file=self.log_file,
                    edit_format=self.edit_format,
                    context_mode="filtered" if self.context_mode == "project-filtered" else self.context_mode,
                    filtered_content=filtered_content,
                )
                llm_label = "aider"
            aider_call_elapsed = time.perf_counter() - aider_t0
            aider_api_elapsed += aider_call_elapsed
            _aider_timings = {"context": aider_context_elapsed, **aider_result.timings}
            _aider_timings["total"] = aider_call_elapsed
            print(
                f"    [time] {llm_label} detail: "
                + " ".join(f"{k}={v:.2f}s" for k, v in _aider_timings.items()),
                flush=True,
            )
            self._total_sent += aider_result.tokens_sent
            self._total_received += aider_result.tokens_received
            self._total_reasoning += aider_result.tokens_reasoning
            self._total_cached += aider_result.tokens_cached
            self._total_llm_calls += 1
            self._llm_ever_tried.add(score.path)  # 한 번이라도 시도된 함수 기록
            self._llm_call_counts[score.path] = self._llm_call_counts.get(score.path, 0) + 1

            if aider_result.success:
                if self._ablation is not None and self._ablation.frozen_root is not None:
                    self._ablation.postprocess_target(file_path, func_name, score)
                else:
                    self._postprocess_llm_file(file_path, func_name, score)
                kept = self._validate_llm_edit_or_revert(
                    file_path,
                    func_name,
                    score.path,
                    llm_src_before,
                    llm_errors_before,
                    keep_on_failure=self._llm_call_counts[score.path] >= 2,
                )
                if not kept:
                    llm_context_dirty = True
                    if self._llm_call_counts[score.path] >= 2:
                        self._llm_exhausted.add(score.path)
                        print(f"    [LLM] {score.path}: 2회 실패 — final annotation keep 후 영구 skip")
                    continue
                self._llm_annotated.add(score.path)  # LLM이 처리 → 이후 backward에서 제외
                # LLM이 성공적으로 annotation → 다음 static 라운드의 dirty set에 추가
                if self.use_feedback_propagation:
                    self._next_static_dirty.add(score.path)
                    self._invalidate_backward_hint_cache({score.path}, pipeline)
                    llm_context_dirty = True

            if self._llm_call_counts[score.path] >= 2:
                self._llm_exhausted.add(score.path)
                print(f"    [LLM] {score.path}: 2회 호출 완료 — 현재 annotation keep 후 영구 skip")
            new_pairs = self._snap_file_call_defaults(file_path) - snap_before
            if new_pairs:
                self._permanent_call_default_skip.setdefault(file_path.resolve(), set()).update(new_pairs)
            # isolated stub이면 LLM이 쓴 annotation을 lock — pyrefly가 지워도 복원됨
            if score.path in _isolated_all:
                _locked = _read_function_annotations(file_path, func_name)
                if _locked and (_locked.get("params") or _locked.get("return")):
                    self._isolated_stub_lock[(file_path.resolve(), func_name)] = _locked
                    self._isolated_stub_locked.add(score.path)
                    print(f"    [lock] Isolated stub locked: {func_name}")
            if aider_result.tokens_sent:
                reasoning_part = f"  reasoning={aider_result.tokens_reasoning:,}" if aider_result.tokens_reasoning else ""
                cached_part = f"  cached={aider_result.tokens_cached:,}" if aider_result.tokens_cached else ""
                print(
                    f"    [tokens] sent={aider_result.tokens_sent:,}  "
                    f"received={aider_result.tokens_received:,}"
                    f"{reasoning_part}"
                    f"{cached_part}"
                )

        round_elapsed = time.perf_counter() - round_t0
        _llm_api_label = "direct LLM" if self.direct_llm else "aider"
        print(f"  [time] {_llm_api_label} API: {aider_api_elapsed:.1f}s")
        print(
            f"  [time] Round {round_i}: static={static_elapsed:.1f}s, "
            f"candidate={candidate_elapsed:.1f}s, "
            f"llm_api={aider_api_elapsed:.1f}s, total={round_elapsed:.1f}s"
        )

        # 4. 진전 확인
        if self.dry_run:
            print(f"\n  [*] Round {round_i} complete (dry-run)")
            return False
        proj_after = self._get_updated_proj()   # LLM이 수정한 파일만 재파싱
        n_after = count_fully_annotated(proj_after)
        delta = n_after - n_before
        print(f"\n  [*] Round {round_i} complete: "
              f"+{delta} fully annotated  ({n_before} → {n_after})")

        if delta > 0 or static_applied > 0:
            # 진전이 있었으면 실패 기록 초기화 (새 annotation으로 이전 실패 함수가 풀릴 수 있음)
            self._llm_no_progress.clear()
            self._llm_sweep_no_progress = 0
            return True
        else:
            # 이번 라운드에서 시도한 함수들을 실패 목록에 추가
            for score in candidates:
                self._llm_no_progress.add(score.path)
            # 수렴 판정: 모든 non-exhausted 후보가 "시도됨+실패"이면 sweep 완료
            # 단, 한 번도 시도되지 않은 함수(ever_tried 미포함)는 sweep에서 제외 —
            # 이 함수들은 위의 injection 로직으로 다음 라운드에 반드시 처리된다.
            _tried_ne = [c for c in non_exhausted if c.path in self._llm_ever_tried]
            _untried_ne = [c for c in non_exhausted if c.path not in self._llm_ever_tried]
            if not _untried_ne and all(c.path in self._llm_no_progress for c in _tried_ne):
                self._llm_sweep_no_progress += 1
                if self._llm_deferred_blacklist:
                    print(
                        f"  [LLM] Sweep complete — releasing "
                        f"{len(self._llm_deferred_blacklist)} typecheck-deferred candidate(s)."
                    )
                    self._llm_deferred_blacklist.clear()
                    self._llm_no_progress.clear()
                    self._llm_sweep_no_progress = 0
                    return True
                if self._llm_sweep_no_progress >= 2:
                    print(f"  [LLM] Full sweep #{self._llm_sweep_no_progress} with no progress — stopping.")
                    return False
                print(f"  [LLM] All {len(non_exhausted)} candidates tried (sweep #{self._llm_sweep_no_progress}) — retrying all.")
                self._llm_no_progress.clear()
            return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Type inference pipeline: pyrefly + backward inference + aider"
    )
    parser.add_argument("project", type=Path, help="Project root directory")
    parser.add_argument("--no-backward-inference", action="store_true",
                        help="Disable backward type inference")
    parser.add_argument("--no-pyrefly", action="store_true",
                        help="Disable pyrefly (use only backward inference + LLM)")
    parser.add_argument("--static-only", action="store_true",
                        help="Run static analysis (Pyrefly + backward inference) only, without LLM calls")
    parser.add_argument("--static-only-pyrefly", action="store_true",
                        help="Run only raw pyrefly infer and stop; disables backward/static return inference and LLM")
    parser.add_argument("--pyrefly-params-llm", action="store_true",
                        help="Run raw pyrefly infer with parameter types, then continue with LLM; disables backward/static return inference")
    parser.add_argument("--callee-first-llm", action="store_true",
                        help="Select LLM candidates by impact, then callee-to-caller order, without richness")
    parser.add_argument("--pure-callee-first-llm", action="store_true",
                        help="Select LLM candidates only in callee-to-caller order, without impact or richness")
    parser.add_argument("--impact-tie-callee-first", action="store_true",
                        help="When impact scores tie, rank LLM candidates in callee-to-caller order before richness")
    parser.add_argument("--direct-llm", action="store_true",
                        help="Call the chat completion API directly instead of using aider")
    parser.add_argument("--context-mode", choices=["full", "filtered", "project-filtered"], default="full",
                        help="LLM context mode: full, filtered=same-file pruned, project-filtered=filtered plus external caller/callee snippets")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="temperature for --direct-llm requests (default: 0.0)")
    parser.add_argument("--model", default=AIDER_MODEL,
                        help=f"Provider-qualified LLM model ID for Aider/LiteLLM (default: {AIDER_MODEL})")
    parser.add_argument("--api-base", default=None,
                        help="OpenAI-compatible server URL for local GPU servers or custom gateways (e.g., http://localhost:9000/v1; falls back to SALT_API_BASE)")
    parser.add_argument("--api-key-env", default=None,
                        help="Environment variable name holding the API key (overrides automatic provider lookup, e.g., OPENAI_API_KEY, CEREBRAS_API_KEY, or a custom var)")
    parser.add_argument("--model-metadata-file", default="model_metadata.json",
                        help="aider model metadata JSON file (relative to project root)")
    parser.add_argument("--model-settings-file", default=None,
                        help="aider model settings YAML file (relative to project root)")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                        help="aider reasoning effort to pass to reasoning models")
    parser.add_argument("--thinking-tokens", type=int, default=None,
                        help="aider thinking token budget for supported reasoning models")
    parser.add_argument("--no-check-model-accepts-settings", action="store_true",
                        help="Pass reasoning settings even if aider has no model metadata for them")
    parser.add_argument("--log-dir", type=Path, default=None,
                        help="Directory for aider logs")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without making changes")
    parser.add_argument("--backward-workers", type=int, default=1,
                        help="Number of parallel worker processes for backward inference (default: 1)")
    parser.add_argument("--llm-top-k", type=int, default=None,
                        help="Number of candidate functions to query per round (default: 5%% of project functions)")
    parser.add_argument("--baseline-path", type=Path, default=None,
                        help="Pyrefly baseline file path; when set, reverts annotations introducing new errors")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-stage timing and diagnostic logs")
    parser.add_argument("--llm-hints", dest="llm_hints", action="store_true", default=True,
                        help="Include static backward-inference hints in LLM prompts (default: enabled)")
    parser.add_argument("--no-llm-hints", dest="llm_hints", action="store_false",
                        help="Exclude hint-only backward-inference hints from LLM prompts")
    parser.add_argument("--no-return-inference", action="store_true",
                        help="Disable static return-type inference from return statements")
    parser.add_argument("--type-check-fix", action="store_true",
                        help="Enable post-convergence LLM repair for bad-argument-type errors (default: disabled)")
    parser.add_argument("--no-llm-typecheck-revert", action="store_true",
                        help="Disable immediate Pyrefly error check/revert after each LLM annotation")
    parser.add_argument("--no-static-filling", action="store_true",
                        help="Keep shadow static evidence/hints, but only the LLM fills output annotations")
    parser.add_argument("--no-context-compression", action="store_true",
                        help="Use the full target file and standard Aider RepoMap")
    parser.add_argument("--no-feedback-propagation", action="store_true",
                        help="Complete initial static filling, then freeze analysis, scheduling evidence and context")
    parser.add_argument("--aider-source-root", type=Path, default=None,
                        help="Pin the Aider package source directory (the directory containing aider/)")
    args = parser.parse_args()

    if not args.project.exists():
        print(f"[!] Project not found: {args.project}")
        sys.exit(1)
    if args.pure_callee_first_llm and args.callee_first_llm:
        parser.error("--pure-callee-first-llm and --callee-first-llm are mutually exclusive")

    global API_BASE, API_KEY, API_KEY_TARGET_ENV
    need_llm_key = not (args.dry_run or args.static_only or args.static_only_pyrefly)
    try:
        llm_cfg = resolve_llm_config(
            args.model,
            api_base=args.api_base,
            api_key_env=args.api_key_env,
            require_api_key=need_llm_key,
        )
    except RuntimeError as exc:
        parser.error(str(exc))
    API_BASE = llm_cfg.api_base
    API_KEY = llm_cfg.api_key
    API_KEY_TARGET_ENV = llm_cfg.target_env_var

    runner = TypeInferenceRunner(
        proj_root=args.project,
        use_backward_inference=not args.no_backward_inference,
        use_pyrefly=not args.no_pyrefly,
        static_only=args.static_only,
        static_only_pyrefly=args.static_only_pyrefly,
        pyrefly_params_llm=args.pyrefly_params_llm,
        callee_first_llm=args.callee_first_llm,
        pure_callee_first_llm=args.pure_callee_first_llm,
        impact_tie_callee_first=args.impact_tie_callee_first,
        model=args.model,
        model_metadata_file=args.model_metadata_file,
        model_settings_file=args.model_settings_file,
        reasoning_effort=args.reasoning_effort,
        thinking_tokens=args.thinking_tokens,
        check_model_accepts_settings=not args.no_check_model_accepts_settings,
        log_dir=args.log_dir,
        dry_run=args.dry_run,
        backward_workers=args.backward_workers,
        llm_top_k=args.llm_top_k,
        baseline_path=args.baseline_path,
        verbose=args.verbose,
        use_llm_hints=args.llm_hints,
        use_return_inference=not args.no_return_inference,
        use_type_check_fix=args.type_check_fix,
        llm_typecheck_revert=not args.no_llm_typecheck_revert,
        context_mode=args.context_mode,
        direct_llm=args.direct_llm,
        direct_temperature=args.temperature,
        use_static_filling=not args.no_static_filling,
        use_context_compression=not args.no_context_compression,
        use_feedback_propagation=not args.no_feedback_propagation,
        aider_source_root=args.aider_source_root,
    )
    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
