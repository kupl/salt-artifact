"""
Run TypeGen prompt+context inference per typybench project using vLLM (LiteLLM).

Input target file format (JSON):
[
  {
    "project": "flask",
    "file": "src/flask/app.py",
    "name": "dispatch_request",
    "scope": "function",
    "loc": "dispatch_request@Flask",
    "gt_type": "(self) -> Response"
  }
]

Required keys per target: project, file, name, scope, loc
Optional keys: gt_type, usertypes
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from inference_gptoss import TypeGenVLLMInference


DEFAULT_TYPPYBENCH_ROOT = Path.home() / "typybenchdata"
DEFAULT_SPLIT_FILE = DEFAULT_TYPPYBENCH_ROOT / "split.json"
DEFAULT_OUTPUT_ROOT = Path.home() / "logs" / "typegen_typybench_vllm"
DEFAULT_WORK_ROOT = Path.home() / "processed_typybench_typegen"
EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git", "site-packages"}
DEFAULT_ALLOWED_PROJECTS = [
    "pre-commit-hooks",
    "flake8",
    "typer",
    "flask",
    "pre-commit",
    "fastapi",
    "click",
    "urllib3",
    "black",
    "jinja2",
    "werkzeug",
    "rich",
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_projects(
    typybench_root: Path,
    split_name: str,
    explicit_projects: List[str],
    use_all_projects: bool,
) -> List[str]:
    if explicit_projects:
        projects = sorted(set(explicit_projects))
    else:
        split_file = typybench_root / "split.json"
        if not split_file.exists():
            raise FileNotFoundError(f"split.json not found: {split_file}")

        split_data = load_json(split_file)
        if split_name == "all":
            projects = []
            for v in split_data.values():
                projects.extend(v)
            projects = sorted(set(projects))
        else:
            if split_name not in split_data:
                available = ", ".join(sorted(split_data.keys()))
                raise ValueError(f"Unknown split: {split_name}. Available: {available}")
            projects = sorted(split_data[split_name])

    if use_all_projects:
        return projects

    allowed_set = set(DEFAULT_ALLOWED_PROJECTS)
    return [p for p in projects if p in allowed_set]


def filter_targets(
    targets: Iterable[Dict[str, Any]],
    projects: List[str],
) -> List[Dict[str, Any]]:
    project_set = set(projects)
    selected = [t for t in targets if t.get("project") in project_set]

    required = ["project", "file", "name", "scope", "loc"]
    for idx, t in enumerate(selected):
        missing = [k for k in required if k not in t or t[k] in (None, "")]
        if missing:
            missing_str = ", ".join(missing)
            raise ValueError(f"Target #{idx} missing keys: {missing_str}")
    return selected


def group_by_project(targets: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in targets:
        grouped[t["project"]].append(t)
    return grouped


def _iter_python_files(project_root: Path) -> Iterable[Path]:
    for path in project_root.rglob("*.py"):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def _collect_functions_from_source(
    project: str,
    rel_file: str,
    source: str,
    include_private: bool,
    target_scope: str = "function",
) -> List[Dict[str, Any]]:
    try:
        root = ast.parse(source)
    except Exception:
        return []

    items: List[Dict[str, Any]] = []

    def should_keep(name: str) -> bool:
        if include_private:
            return True
        return not name.startswith("_")

    def node_n_lines(node: ast.AST) -> int:
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", None)
        if isinstance(start, int) and isinstance(end, int) and end >= start:
            return end - start + 1
        return 10**9

    def walk_statements(statements: List[ast.stmt], class_stack: List[str]) -> None:
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if should_keep(stmt.name):
                    class_name = class_stack[-1] if class_stack else "global"
                    loc = f"{stmt.name}@{class_name}"
                    n_lines = node_n_lines(stmt)
                    if target_scope in {"function", "all"}:
                        items.append(
                            {
                                "project": project,
                                "file": rel_file,
                                "name": stmt.name,
                                "scope": "function",
                                "loc": loc,
                                "func_n_lines": n_lines,
                            }
                        )
                    if target_scope in {"arg-return", "all"}:
                        args = []
                        args += list(getattr(stmt.args, "posonlyargs", []))
                        args += list(stmt.args.args)
                        args += list(stmt.args.kwonlyargs)
                        if stmt.args.vararg is not None:
                            args.append(stmt.args.vararg)
                        if stmt.args.kwarg is not None:
                            args.append(stmt.args.kwarg)
                        for arg in args:
                            if arg.arg in {"self", "cls"}:
                                continue
                            items.append(
                                {
                                    "project": project,
                                    "file": rel_file,
                                    "name": arg.arg,
                                    "scope": "arg",
                                    "loc": loc,
                                    "func_n_lines": n_lines,
                                }
                            )
                        items.append(
                            {
                                "project": project,
                                "file": rel_file,
                                "name": stmt.name,
                                "scope": "return",
                                "loc": loc,
                                "func_n_lines": n_lines,
                            }
                        )
            elif isinstance(stmt, ast.ClassDef):
                walk_statements(stmt.body, class_stack + [stmt.name])

    walk_statements(root.body, [])
    return items


def collect_all_function_targets(
    typybench_root: Path,
    projects: List[str],
    include_private: bool,
    target_scope: str = "function",
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    targets: List[Dict[str, Any]] = []
    project_counts: Dict[str, int] = {p: 0 for p in projects}
    for project in projects:
        project_root = typybench_root / project
        if not project_root.exists():
            continue

        for py_file in _iter_python_files(project_root):
            rel_file = str(py_file.relative_to(project_root)).replace("\\", "/")
            source = py_file.read_text(encoding="utf-8", errors="ignore")
            collected = _collect_functions_from_source(
                project=project,
                rel_file=rel_file,
                source=source,
                include_private=include_private,
                target_scope=target_scope,
            )
            targets.extend(collected)
            project_counts[project] += len(collected)

    targets.sort(key=lambda x: (x["project"], x["file"], x["loc"], x["name"]))
    return targets, project_counts


def print_project_function_counts(project_counts: Dict[str, int]) -> None:
    print("Targets per project:")
    for project in sorted(project_counts):
        print(f"  - {project}: {project_counts[project]}")


def copy_projects_to_work_root(
    typybench_root: Path,
    projects: List[str],
    work_root: Path,
    reset_work_root: bool,
    src_suffix: str,
) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    for project in projects:
        project_root = typybench_root / project
        src = project_root / f"repo_{src_suffix}"
        dst = work_root / project
        if not project_root.exists():
            print(f"[copy] missing source project dir: {project_root}")
            continue
        if not src.exists():
            print(f"[copy] missing source repo_{src_suffix}: {src}")
            continue
        if dst.exists() and reset_work_root:
            shutil.rmtree(dst)
        if dst.exists():
            print(f"[copy] already exists, skip: {project}")
            continue
        shutil.copytree(src, dst)
        print(f"[copy] copied: {project}")


def _split_top_level_types(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            token = "".join(cur).strip()
            if token:
                parts.append(token)
            cur = []
            continue
        cur.append(ch)
    token = "".join(cur).strip()
    if token:
        parts.append(token)
    return parts


def _strip_type_candidate(candidate: str) -> str:
    candidate = candidate.strip().strip("` ")
    candidate = candidate.strip().rstrip(".,;:")
    return candidate.strip()


def _balanced_prefix(text: str) -> str:
    pairs = {"[": "]", "(": ")", "{": "}"}
    closing = set(pairs.values())
    stack: List[str] = []
    end = 0
    for idx, ch in enumerate(text):
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if stack and ch == stack[-1]:
                stack.pop()
            elif not stack:
                break
        elif not stack and ch in "\n`":
            break
        end = idx + 1
    return text[:end].strip()


def _extract_callable_signature(candidate: str) -> str | None:
    start = re.search(r"(?:typing\.)?Callable\s*\[", candidate)
    if not start:
        return None
    callable_text = _balanced_prefix(candidate[start.start():]).strip().rstrip(".,")
    m = re.match(r"(?:typing\.)?Callable\s*\[\s*\[(.*)\]\s*,\s*(.+)\]$", callable_text)
    if m:
        args = m.group(1).strip()
        ret = m.group(2).strip()
        return f"({args}) -> {ret}" if ret else None
    m = re.match(r"(?:typing\.)?Callable\s*\[\s*\.\.\.\s*,\s*(.+)\]$", callable_text)
    if m:
        return f"(...) -> {m.group(1).strip()}"
    return None



_BUILTIN_TYPE_NAMES = {
    "Any", "None", "bool", "int", "float", "complex", "str", "bytes", "bytearray",
    "list", "dict", "tuple", "set", "frozenset", "object", "type", "PathLike",
    "Iterable", "Iterator", "Sequence", "Mapping", "MutableMapping", "Callable",
    "Optional", "Union", "Literal", "Generator", "Coroutine", "Awaitable",
    "List", "Dict", "Tuple", "Set", "FrozenSet", "Type",
}
_TYPE_MODULE_NAMES = {
    "typing", "typing_extensions", "collections", "collections.abc", "abc",
    "pathlib", "os", "types", "ctypes", "ctypes.wintypes", "enum",
}


def _is_type_name(name: str) -> bool:
    if name in _BUILTIN_TYPE_NAMES:
        return True
    if name.startswith("c_"):
        return True
    return bool(name) and name[0].isupper()


def _is_type_expr_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return _is_type_name(node.id)
    if isinstance(node, ast.Constant):
        return node.value is None
    if isinstance(node, ast.Subscript):
        return _is_type_expr_node(node.value) and _is_type_expr_node(node.slice)
    if isinstance(node, ast.Tuple):
        return all(_is_type_expr_node(elt) or isinstance(elt, ast.Constant) and elt.value is Ellipsis for elt in node.elts)
    if isinstance(node, ast.List):
        return all(_is_type_expr_node(elt) for elt in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_type_expr_node(node.left) and _is_type_expr_node(node.right)
    if isinstance(node, ast.Attribute):
        parts = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts = list(reversed(parts))
            module = ".".join(parts[:-1])
            attr = parts[-1]
            return module in _TYPE_MODULE_NAMES and _is_type_name(attr)
        return False
    return False


def _looks_like_type_expr(candidate: str) -> bool:
    expr = _to_annotation_expr(candidate)
    if expr is None:
        return False
    return _is_type_expr_node(expr)

def _extract_predicted_type_text(completions: List[str], scope: str = "function", target_name: str = "") -> str | None:
    def _normalize_function(candidate: str) -> str | None:
        candidate = _strip_type_candidate(candidate)
        if not candidate:
            return None

        m = re.search(r"\([^\n\)]*\)\s*->\s*[^\n`]+", candidate)
        if m:
            return _strip_type_candidate(m.group(0))

        m = re.search(r"def\s+\w+\s*\((.*?)\)\s*->\s*([^:\n`]+)", candidate)
        if m:
            params_str = m.group(1)
            ret_str = _strip_type_candidate(m.group(2))
            arg_types: List[str] = []
            for raw in _split_top_level_types(params_str, sep=","):
                token = raw.strip()
                if not token:
                    continue
                if token.startswith("*"):
                    token = token.lstrip("*").strip()
                if token in {"self", "cls"}:
                    continue
                if ":" in token:
                    ann = token.split(":", 1)[1].strip()
                    if "=" in ann:
                        ann = ann.split("=", 1)[0].strip()
                    if ann:
                        arg_types.append(ann)
            return f"({', '.join(arg_types)}) -> {ret_str}" if ret_str else None

        callable_sig = _extract_callable_signature(candidate)
        if callable_sig:
            return callable_sig
        return None

    def _normalize_slot(candidate: str) -> str | None:
        candidate = _strip_type_candidate(candidate)
        if not candidate:
            return None
        lowered = candidate.lower()
        if lowered in {"none type", "nonetype"}:
            return "None"
        if lowered in {"true", "false"}:
            return "bool"
        if candidate.startswith("def "):
            return None
        if " -> " in candidate or candidate.startswith("Callable") or candidate.startswith("typing.Callable"):
            return None
        if not _looks_like_type_expr(candidate):
            return None
        return candidate

    normalize = _normalize_function if scope == "function" else _normalize_slot

    for comp in completions:
        if not comp:
            continue
        text = comp.strip()
        if not text:
            continue

        for bt in re.findall(r"`([^`]+)`", text):
            if target_name and bt.strip() == target_name:
                continue
            normalized = normalize(bt)
            if normalized:
                return normalized

        m = re.search(r"type of .*? is\s*`?([^`\n]+)`?", text, flags=re.IGNORECASE)
        if m:
            normalized = normalize(m.group(1))
            if normalized:
                return normalized

        if scope != "function":
            first = text.splitlines()[0].strip()
            normalized = normalize(first)
            if normalized:
                return normalized

        normalized = normalize(comp)
        if normalized:
            return normalized
    return None

def _parse_function_type(type_text: str) -> Tuple[List[str], str] | None:
    m = re.match(r"^\((.*)\)\s*->\s*(.+)$", type_text.strip())
    if not m:
        return None
    args_str = m.group(1).strip()
    ret_str = m.group(2).strip()
    if not ret_str:
        return None
    arg_types = [] if args_str == "" else _split_top_level_types(args_str, sep=",")
    return arg_types, ret_str


def _to_annotation_expr(type_str: str) -> ast.expr | None:
    try:
        return ast.parse(type_str, mode="eval").body
    except Exception:
        return None


def _find_target_function(root: ast.Module, func_name: str, class_name: str):
    if class_name == "global":
        for stmt in root.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == func_name:
                return stmt
    else:
        for stmt in root.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == class_name:
                for child in stmt.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == func_name:
                        return child
    for node in ast.walk(root):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            return node
    return None


def _collect_function_sizes_from_source(source: str) -> Dict[str, int]:
    try:
        root = ast.parse(source)
    except Exception:
        return {}

    sizes: Dict[str, int] = {}

    def node_n_lines(node: ast.AST) -> int:
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", None)
        if isinstance(start, int) and isinstance(end, int) and end >= start:
            return end - start + 1
        return 10**9

    def walk_statements(statements: List[ast.stmt], class_stack: List[str]) -> None:
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                class_name = class_stack[-1] if class_stack else "global"
                loc = f"{stmt.name}@{class_name}"
                n_lines = node_n_lines(stmt)
                prev = sizes.get(loc)
                if prev is None or n_lines < prev:
                    sizes[loc] = n_lines
            elif isinstance(stmt, ast.ClassDef):
                walk_statements(stmt.body, class_stack + [stmt.name])

    walk_statements(root.body, [])
    return sizes


def apply_function_annotation(
    file_path: Path,
    func_name: str,
    loc: str,
    predicted_type: str,
) -> bool:
    parsed = _parse_function_type(predicted_type)
    if parsed is None:
        return False
    arg_types, return_type = parsed

    try:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        root = ast.parse(source)
    except Exception:
        return False

    try:
        _, class_name = loc.split("@", 1)
    except ValueError:
        class_name = "global"

    node = _find_target_function(root, func_name, class_name)
    if node is None:
        return False

    params = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
    non_self = [p for p in params if p.arg not in {"self", "cls"}]
    targets = non_self if len(arg_types) == len(non_self) else params if len(arg_types) == len(params) else None
    if targets is None:
        return False

    for p, t in zip(targets, arg_types):
        ann = _to_annotation_expr(t)
        if ann is None:
            return False
        p.annotation = ann

    ret_ann = _to_annotation_expr(return_type)
    if ret_ann is None:
        return False
    node.returns = ret_ann

    try:
        file_path.write_text(ast.unparse(root) + "\n", encoding="utf-8")
        return True
    except Exception:
        return False


def apply_slot_annotation(
    file_path: Path,
    func_name: str,
    loc: str,
    scope: str,
    target_name: str,
    predicted_type: str,
) -> bool:
    ann = _to_annotation_expr(predicted_type)
    if ann is None:
        return False

    try:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        root = ast.parse(source)
    except Exception:
        return False

    try:
        _, class_name = loc.split("@", 1)
    except ValueError:
        class_name = "global"

    node = _find_target_function(root, func_name, class_name)
    if node is None:
        return False

    if scope == "return":
        node.returns = ann
    elif scope == "arg":
        args = []
        args += list(getattr(node.args, "posonlyargs", []))
        args += list(node.args.args)
        args += list(node.args.kwonlyargs)
        if node.args.vararg is not None:
            args.append(node.args.vararg)
        if node.args.kwarg is not None:
            args.append(node.args.kwarg)
        target = next((arg for arg in args if arg.arg == target_name), None)
        if target is None:
            return False
        target.annotation = ann
    else:
        return False

    try:
        file_path.write_text(ast.unparse(root) + "\n", encoding="utf-8")
        return True
    except Exception:
        return False



_DEMO_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _demo_tokens(text: str) -> set[str]:
    return {token.lower() for token in _DEMO_TOKEN_RE.findall(text or "")}


def _load_optional_json(path: Path) -> Any:
    if not path.exists():
        return None
    return load_json(path)


def _load_typegen_train_metadata(data_dir: Path) -> Dict[str, Tuple[str, str, str]]:
    """Return key -> (name, gt_type, scope) from a TypeGen/ManyTypes4Py data folder."""
    transformed = _load_optional_json(data_dir / "trainset_transformed.json")
    if isinstance(transformed, dict):
        records: Dict[str, Tuple[str, str, str]] = {}
        for key, value in transformed.items():
            if not isinstance(value, (list, tuple)) or len(value) < 2:
                continue
            scope = key.split("--")[-1]
            records[str(key)] = (str(value[0]), str(value[1]), scope)
        if records:
            return records

    raw = _load_optional_json(data_dir / "trainset.json")
    records = {}
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = "{}--{}--{}--{}".format(
                item.get("file", ""),
                item.get("loc", ""),
                item.get("name", ""),
                item.get("scope", ""),
            )
            gt_type = item.get("processed_gttype") or item.get("gt_type") or item.get("type")
            if gt_type:
                records[key] = (str(item.get("name", "")), str(gt_type), str(item.get("scope", "")))
    elif isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                gt_type = value.get("processed_gttype") or value.get("gt_type") or value.get("type")
                name = value.get("name") or str(key).split("--")[-2]
                scope = value.get("scope") or str(key).split("--")[-1]
            elif isinstance(value, (list, tuple)) and len(value) >= 2:
                name, gt_type = value[0], value[1]
                scope = str(key).split("--")[-1]
            else:
                continue
            if gt_type:
                records[str(key)] = (str(name), str(gt_type), str(scope))
    return records


def _load_typegen_train_source(data_dir: Path, forward_hop: int) -> Dict[str, str]:
    candidates = [
        data_dir / f"trainset_staticsliced_hop{forward_hop}.json",
        data_dir / "trainset_source.json",
    ]
    for path in candidates:
        data = _load_optional_json(path)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    return {}


def _load_typegen_train_usertypes(data_dir: Path) -> Dict[str, List[str]]:
    raw = _load_optional_json(data_dir / "trainset_usertypes.json")
    if not isinstance(raw, dict):
        return {}
    parsed: Dict[str, List[str]] = {}
    for key, value in raw.items():
        if isinstance(value, (list, tuple)) and len(value) >= 2 and isinstance(value[1], list):
            parsed[str(key)] = [str(v) for v in value[1]]
        elif isinstance(value, list):
            parsed[str(key)] = [str(v) for v in value]
    return parsed


def _load_typegen_train_cots(data_dir: Path, forward_hop: int) -> Dict[str, str]:
    raw = _load_optional_json(data_dir / f"trainset_cots_hop{forward_hop}.json")
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


class TypeGenDemoSelector:
    def __init__(
        self,
        data_dir: Path,
        inference: TypeGenVLLMInference,
        forward_hop: int,
        use_cot: bool,
        use_usertypes: bool,
    ) -> None:
        self.data_dir = data_dir
        self.inference = inference
        self.forward_hop = forward_hop
        self.use_cot = use_cot
        self.use_usertypes = use_usertypes
        metadata = _load_typegen_train_metadata(data_dir)
        source = _load_typegen_train_source(data_dir, forward_hop)
        usertypes = _load_typegen_train_usertypes(data_dir) if use_usertypes else {}
        cots = _load_typegen_train_cots(data_dir, forward_hop) if use_cot else {}

        self.records: List[Dict[str, Any]] = []
        for key, code in source.items():
            if key not in metadata:
                continue
            name, gt_type, scope = metadata[key]
            if not name or not gt_type or not scope:
                continue
            record_tokens = _demo_tokens(code + " " + name + " " + scope)
            if not record_tokens:
                continue
            self.records.append(
                {
                    "key": key,
                    "code": code,
                    "name": name,
                    "gt_type": gt_type,
                    "scope": scope,
                    "usertypes": usertypes.get(key),
                    "cot": cots.get(key),
                    "tokens": record_tokens,
                }
            )

        df: Dict[str, int] = defaultdict(int)
        for record in self.records:
            for token in record["tokens"]:
                df[token] += 1
        total = max(len(self.records), 1)
        self.idf = {token: 1.0 + (total / (1 + count)) for token, count in df.items()}

    def __len__(self) -> int:
        return len(self.records)

    def build_prefix(self, target_context: str, target_name: str, demo_num: int) -> Tuple[str, List[str]]:
        if demo_num <= 0 or not self.records:
            return "", []
        query = _demo_tokens(target_context + " " + target_name)
        if not query:
            return "", []

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for record in self.records:
            overlap = query & record["tokens"]
            if not overlap:
                continue
            score = sum(self.idf.get(token, 1.0) for token in overlap) / max(len(record["tokens"]), 1) ** 0.5
            scored.append((score, record))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        selected = [record for _, record in scored[:demo_num]]
        prompts: List[str] = []
        keys: List[str] = []
        for record in reversed(selected):
            usertypes = record.get("usertypes") if self.use_usertypes else None
            cot_text = record.get("cot")
            item_cot = cot_text or (
                "Let's analyze the code step by step. "
                f"Therefore, the type of the {record['scope']} {record['name']} is `{record['gt_type']}`."
            )
            prompt = self.inference.build_prompt(
                record["code"],
                record["name"],
                record["scope"],
                record["gt_type"],
                use_cot=self.use_cot,
                usertypes=usertypes,
                omit_type=False,
                cot_text=item_cot,
            )
            prompts.append(prompt)
            keys.append(record["key"])
        return "".join(prompts), keys

def _safe_filename(text: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    safe = safe.strip("._")
    return safe or "item"


def run_pipeline(
    work_root: Path,
    targets: List[Dict[str, Any]],
    output_root: Path,
    vllm_url: str,
    model: str,
    api_key: str,
    provider: str,
    cot: bool,
    forward_hop: int,
    temperature: float,
    n_completions: int,
    max_tokens: int,
    auto_usertypes: bool = False,
    demo_data: Optional[Path] = None,
    demo_num: int = 0,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    inference = TypeGenVLLMInference(
        vllm_base_url=vllm_url,
        api_key=api_key,
        provider=provider,
    )
    demo_selector: Optional[TypeGenDemoSelector] = None
    if demo_data is not None and demo_num > 0:
        demo_selector = TypeGenDemoSelector(
            data_dir=demo_data,
            inference=inference,
            forward_hop=forward_hop,
            use_cot=cot,
            use_usertypes=auto_usertypes,
        )
        print(f"Loaded TypeGen demos: {len(demo_selector)} from {demo_data}")
    grouped = group_by_project(targets)

    summary: Dict[str, Any] = {
        "provider": provider,
        "vllm_url": vllm_url,
        "model": model,
        "projects": {},
        "total_targets": len(targets),
        "demo_data": str(demo_data) if demo_data is not None else None,
        "demo_num": demo_num,
    }

    ordered_projects = sorted(grouped.items(), key=lambda kv: (len(kv[1]), kv[0]))
    print("Project execution order (fewest targets first):")
    for project, items in ordered_projects:
        print(f"  - {project}: {len(items)}")

    total_done = 0
    total_llm_calls = 0
    total_failed_before_llm = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    total_reasoning_tokens = 0

    all_functions_jsonl = run_dir / "functions_all.jsonl"
    for project, items in ordered_projects:
        file_size_cache: Dict[str, Dict[str, int]] = {}

        def item_n_lines(item: Dict[str, Any]) -> int:
            if item.get("scope") != "function":
                return 10**9

            if isinstance(item.get("func_n_lines"), int):
                return int(item["func_n_lines"])

            rel_file = item["file"]
            if rel_file not in file_size_cache:
                abs_file = work_root / project / rel_file
                if not abs_file.exists():
                    file_size_cache[rel_file] = {}
                else:
                    source = abs_file.read_text(encoding="utf-8", errors="ignore")
                    file_size_cache[rel_file] = _collect_function_sizes_from_source(source)

            return file_size_cache[rel_file].get(item["loc"], 10**9)

        items = sorted(
            items,
            key=lambda item: (
                item_n_lines(item),
                item.get("file", ""),
                item.get("loc", ""),
                item.get("name", ""),
            ),
        )

        project_dir = run_dir / project
        project_dir.mkdir(parents=True, exist_ok=True)
        function_json_dir = project_dir / "functions"
        function_json_dir.mkdir(parents=True, exist_ok=True)
        project_jsonl = project_dir / "functions.jsonl"

        project_results: List[Dict[str, Any]] = []
        project_llm_calls = 0
        project_failed_before_llm = 0
        project_input_tokens = 0
        project_output_tokens = 0
        project_total_tokens = 0
        project_reasoning_tokens = 0
        print(f"[project] {project} ({len(items)} targets)")

        for i, item in enumerate(items, start=1):
            abs_file = work_root / project / item["file"]
            if not abs_file.exists():
                print(f"  [{i}/{len(items)}] missing file: {abs_file}")
                project_failed_before_llm += 1
                project_results.append(
                    {
                        "ok": False,
                        "error": "file_not_found",
                        "project": project,
                        "file": item["file"],
                        "name": item["name"],
                        "scope": item["scope"],
                        "loc": item["loc"],
                    }
                )
                continue

            print(f"  [{i}/{len(items)}] {item['name']} ({item['scope']})")
            try:
                demo_prefix = ""
                demo_keys: List[str] = []
                if demo_selector is not None:
                    target_context = inference.extract_context(
                        str(abs_file),
                        item["name"],
                        item["scope"],
                        item["loc"],
                        forward_hop,
                    )
                    demo_prefix, demo_keys = demo_selector.build_prefix(
                        target_context,
                        item["name"],
                        demo_num,
                    )
                result = inference.infer(
                    filename=str(abs_file),
                    var_name=item["name"],
                    scope=item["scope"],
                    loc=item["loc"],
                    gt_type=item.get("gt_type", ""),
                    use_cot=cot,
                    usertypes=item.get("usertypes"),
                    auto_usertypes=auto_usertypes and item.get("usertypes") is None,
                    project_root=str(work_root / project),
                    forward_hop=forward_hop,
                    model=model,
                    temperature=temperature,
                    n_completions=n_completions,
                    max_tokens=max_tokens,
                    demo_prefix=demo_prefix,
                )
                project_llm_calls += 1
                result["llm_call"] = True
                result["demo_keys"] = demo_keys
                result["demo_count"] = len(demo_keys)

                predicted_type = _extract_predicted_type_text(
                    result.get("completions", []),
                    scope=item.get("scope", "function"),
                    target_name=item.get("name", ""),
                )

                annotation_applied = False
                if predicted_type:
                    if item.get("scope") == "function":
                        annotation_applied = apply_function_annotation(
                            file_path=abs_file,
                            func_name=item["name"],
                            loc=item["loc"],
                            predicted_type=predicted_type,
                        )
                    elif item.get("scope") in {"arg", "return"}:
                        func_name = item["loc"].split("@", 1)[0]
                        annotation_applied = apply_slot_annotation(
                            file_path=abs_file,
                            func_name=func_name,
                            loc=item["loc"],
                            scope=item["scope"],
                            target_name=item["name"],
                            predicted_type=predicted_type,
                        )
                result["predicted_type"] = predicted_type
                result["annotation_applied"] = annotation_applied
                result["ok"] = True

                fn_input = int(result.get("input_tokens", 0) or 0)
                fn_output = int(result.get("output_tokens", 0) or 0)
                fn_total = int(result.get("total_tokens", 0) or 0)
                fn_reasoning = int(result.get("reasoning_tokens", 0) or 0)
                result["function_input_tokens"] = fn_input
                result["function_output_tokens"] = fn_output
                result["function_total_tokens"] = fn_total
                result["function_reasoning_tokens"] = fn_reasoning

                project_input_tokens += fn_input
                project_output_tokens += fn_output
                project_total_tokens += fn_total
                project_reasoning_tokens += fn_reasoning

                print(
                    f"    tokens(in={fn_input}, out={fn_output}, total={fn_total}, reasoning={fn_reasoning})"
                )

                project_results.append(result)

                fn_base = _safe_filename(f"{i:05d}_{item['name']}_{item['loc']}")
                fn_file = function_json_dir / f"{fn_base}.json"
                fn_file.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                with project_jsonl.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(result, ensure_ascii=False) + "\n")
                with all_functions_jsonl.open("a", encoding="utf-8") as af:
                    af.write(json.dumps(result, ensure_ascii=False) + "\n")
            except Exception as e:
                project_failed_before_llm += 1
                project_results.append(
                    {
                        "ok": False,
                        "error": str(e),
                        "project": project,
                        "file": item["file"],
                        "name": item["name"],
                        "scope": item["scope"],
                        "loc": item["loc"],
                    }
                )

            total_done += 1

        total_llm_calls += project_llm_calls
        total_failed_before_llm += project_failed_before_llm
        total_input_tokens += project_input_tokens
        total_output_tokens += project_output_tokens
        total_tokens += project_total_tokens
        total_reasoning_tokens += project_reasoning_tokens

        print(
            f"[project tokens] {project}: "
            f"in={project_input_tokens:,}, out={project_output_tokens:,}, "
            f"total={project_total_tokens:,}, reasoning={project_reasoning_tokens:,}"
        )

        out_file = project_dir / "results.json"
        out_file.write_text(
            json.dumps(project_results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        summary["projects"][project] = {
            "targets": len(items),
            "ok": sum(1 for r in project_results if r.get("ok")),
            "failed": sum(1 for r in project_results if not r.get("ok")),
            "annotated": sum(1 for r in project_results if r.get("annotation_applied")),
            "llm_calls": project_llm_calls,
            "failed_before_llm": project_failed_before_llm,
            "input_tokens": project_input_tokens,
            "output_tokens": project_output_tokens,
            "total_tokens": project_total_tokens,
            "reasoning_tokens": project_reasoning_tokens,
            "avg_input_tokens_per_call": (project_input_tokens / project_llm_calls) if project_llm_calls else 0,
            "avg_output_tokens_per_call": (project_output_tokens / project_llm_calls) if project_llm_calls else 0,
            "avg_total_tokens_per_call": (project_total_tokens / project_llm_calls) if project_llm_calls else 0,
            "result_file": str(out_file),
            "functions_json_dir": str(function_json_dir),
            "functions_jsonl": str(project_jsonl),
        }

    summary["processed_targets"] = total_done
    summary["llm_calls"] = total_llm_calls
    summary["failed_before_llm"] = total_failed_before_llm
    summary["input_tokens"] = total_input_tokens
    summary["output_tokens"] = total_output_tokens
    summary["total_tokens"] = total_tokens
    summary["reasoning_tokens"] = total_reasoning_tokens
    summary["avg_input_tokens_per_call"] = (total_input_tokens / total_llm_calls) if total_llm_calls else 0
    summary["avg_output_tokens_per_call"] = (total_output_tokens / total_llm_calls) if total_llm_calls else 0
    summary["avg_total_tokens_per_call"] = (total_tokens / total_llm_calls) if total_llm_calls else 0
    summary["functions_all_jsonl"] = str(all_functions_jsonl)
    summary_file = run_dir / "summary.json"
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[total tokens] calls={total_llm_calls:,}, in={total_input_tokens:,}, "
        f"out={total_output_tokens:,}, total={total_tokens:,}, reasoning={total_reasoning_tokens:,}"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="TypeGen typybench project-wise pipeline")
    parser.add_argument("--targets", default=None, help="Target JSON file path")
    parser.add_argument(
        "--auto-collect",
        action="store_true",
        help="Automatically collect all function targets from selected projects",
    )
    parser.add_argument(
        "--include-private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include private/dunder functions during auto collection (default: enabled)",
    )
    parser.add_argument(
        "--target-scope",
        choices=["function", "arg-return", "all"],
        default="function",
        help="Auto-collect function signatures, arg/return slots, or both",
    )
    parser.add_argument(
        "--collected-targets-out",
        default=None,
        help="Optional path to save auto-collected targets JSON",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect targets and exit without inference",
    )
    parser.add_argument(
        "--typybench-root",
        default=str(DEFAULT_TYPPYBENCH_ROOT),
        help="typybench root path",
    )
    parser.add_argument(
        "--split",
        default="all",
        help="split name from split.json (train/dev/test1/test2/all)",
    )
    parser.add_argument(
        "--projects",
        nargs="*",
        default=[],
        help="Explicit project names (overrides --split)",
    )
    parser.add_argument(
        "--use-all-projects",
        action="store_true",
        help="Disable default allowed-project filtering and run all selected projects",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Output root directory",
    )
    parser.add_argument(
        "--work-root",
        default=str(DEFAULT_WORK_ROOT),
        help="Working directory where selected projects are copied and annotated",
    )
    parser.add_argument(
        "--src-suffix",
        default="stripped",
        help="Copy source from typybenchdata/<project>/repo_{suffix} (default: stripped)",
    )
    parser.add_argument(
        "--reset-work-root",
        action="store_true",
        help="Re-copy selected projects into work root even if they already exist",
    )

    parser.add_argument(
        "--provider",
        choices=("openai-compatible", "cerebras"),
        default="openai-compatible",
        help="LLM provider backend",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://localhost:9003",
        help="OpenAI-compatible vLLM base URL",
    )
    parser.add_argument(
        "--model",
        default="openai/openai/gpt-oss-120b",
        help="Model name. Use gpt-oss-120b with --provider cerebras.",
    )
    parser.add_argument("--api-key", default="anything", help="API key; for Cerebras defaults to CEREBRAS_API_KEY")

    parser.add_argument("--cot", action="store_true", help="Enable CoT prompt")
    parser.add_argument("--auto-usertypes", action="store_true", help="Auto-collect user-defined types from project")
    parser.add_argument(
        "--demo-data",
        default=None,
        help="TypeGen/ManyTypes4Py data folder containing trainset_*.json files",
    )
    parser.add_argument(
        "--demo-num",
        type=int,
        default=0,
        help="Number of ManyTypes4Py train demonstrations to prepend to each prompt",
    )
    parser.add_argument("--forward-hop", type=int, default=3, help="Slicing hop count")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--n-completions", type=int, default=1, help="Number of completions")
    parser.add_argument("--max-tokens", type=int, default=110_000, help="Max generated tokens")

    args = parser.parse_args()

    typybench_root = Path(args.typybench_root)
    work_root = Path(args.work_root)
    projects = resolve_projects(
        typybench_root,
        args.split,
        args.projects,
        args.use_all_projects,
    )

    if not args.use_all_projects:
        print(f"Allowed projects filter enabled: {len(DEFAULT_ALLOWED_PROJECTS)} projects")
        print(f"Selected projects after filter: {len(projects)}")

    copy_projects_to_work_root(
        typybench_root=typybench_root,
        projects=projects,
        work_root=work_root,
        reset_work_root=args.reset_work_root,
        src_suffix=args.src_suffix,
    )

    output_root = Path(args.output_root) if args.output_root else (work_root / "typegen_results")
    if args.auto_collect:
        targets, project_counts = collect_all_function_targets(
            typybench_root=work_root,
            projects=projects,
            include_private=args.include_private,
            target_scope=args.target_scope,
        )
        print_project_function_counts(project_counts)
        out_path = Path(args.collected_targets_out) if args.collected_targets_out else None
        print(f"Auto-collected targets: {len(targets)}")
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(targets, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Saved collected targets: {out_path}")
        if args.collect_only:
            print("Collect-only mode: skip inference")
            return
    else:
        if not args.targets:
            raise ValueError("Provide --targets or enable --auto-collect")
        target_file = Path(args.targets)
        if not target_file.exists():
            raise FileNotFoundError(f"Targets file not found: {target_file}")
        raw_targets = load_json(target_file)
        targets = filter_targets(raw_targets, projects)
        project_counts: Dict[str, int] = defaultdict(int)
        for t in targets:
            project_counts[t["project"]] += 1
        print_project_function_counts(dict(project_counts))

    if not targets:
        print("No targets selected for the given split/projects.")
        return

    run_dir = run_pipeline(
        work_root=work_root,
        targets=targets,
        output_root=output_root,
        vllm_url=args.vllm_url,
        model=args.model,
        api_key=args.api_key,
        provider=args.provider,
        cot=args.cot,
        forward_hop=args.forward_hop,
        temperature=args.temperature,
        n_completions=args.n_completions,
        max_tokens=args.max_tokens,
        auto_usertypes=args.auto_usertypes,
        demo_data=Path(args.demo_data) if args.demo_data else None,
        demo_num=args.demo_num,
    )

    print("Done")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
