"""
Evaluate type annotation accuracy on typybenchdata.

Ground truth : ~/typybenchdata/{project}/original_repo
Predicted    : <work_dir>/{project}
               work_dir은 --work-dir로 직접 지정하거나 --mode로 자동 결정됨.
               (StaticTyper 실험: PROJECT_ROOT/processed_typybench_{mode})

Metrics
  exact  — normalised type string matches exactly
  base   — outermost type name matches (list[int] vs list[str] → match)

Usage:
    # StaticTyper 실험 결과 자동 경로
    python evaluate_typybench.py --mode pipeline_static_run1
    python evaluate_typybench.py --mode all --split test1

    # 직접 경로 지정
    python evaluate_typybench.py --work-dir /path/to/processed_typybench_foo

    # 기존 HOME 기준 모드
    python evaluate_typybench.py --mode aider --no-parallel
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import site
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from python_type import parse_type_str
_TYPET5 = True

HOME         = Path.home()
PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT    = Path(os.environ.get("TYPYBENCH_ROOT", HOME / "typybenchdata")).expanduser().resolve()
SPLIT_FILE   = DATA_ROOT / "split.json"
DEFAULT_TYPESIM_ROOT = HOME / "typybench"
OUTPUT_DIR = Path(__file__).parent

EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git"}



_TYPING_ALIASES: dict[str, str] = {
    "List": "list", "Dict": "dict", "Tuple": "tuple",
    "Set": "set", "FrozenSet": "frozenset", "Type": "type",
}
_TYPING_QUALIFIED_RE = re.compile(
    r'\btyping\.(' + '|'.join(_TYPING_ALIASES) + r')\b'
)
_TYPING_BARE_RE = re.compile(
    r'(?<![.\w])(' + '|'.join(_TYPING_ALIASES) + r')(?![.\w])'
)
# Strip `typing.` / `typing_extensions.` prefix from any uppercase symbol
# e.g. typing.Callable → Callable, typing.Any → Any, typing_extensions.Protocol → Protocol
_TYPING_MODULE_PREFIX_RE = re.compile(
    r'\b(?:typing_extensions|typing)\.([A-Z][A-Za-z_0-9]*)\b'
)

_EQUIVALENT_TYPE_ALIASES: dict[str, str] = {
    # ctypes.wintypes.HANDLE is an alias for ctypes.c_void_p on the target
    # platforms used by these benchmarks. Treat them as the same for eval.
    "ctypes.wintypes.HANDLE": "ctypes.c_void_p",
    "pydantic_core.ErrorDetails": "dict[str, Any]",
    "ErrorDetails": "dict[str, Any]",
    # Evaluation leniency: several tools use NoReturn/Never for functions that
    # only raise/exit, while TypyBench ground truth often records None.
    "NoReturn": "None",
    "Never": "None",
    "typing.NoReturn": "None",
    "typing.Never": "None",
    "typing_extensions.Never": "None",
}
_EQUIVALENT_TYPE_ALIAS_RE = re.compile(
    r'(?<![.\w])('
    + '|'.join(re.escape(k) for k in _EQUIVALENT_TYPE_ALIASES)
    + r')(?![\w])'
)

PROJECT_EXCLUDE_DIRS: dict[str, set[str]] = {
    "urllib3": {"dummyserver"},
}

# dict ↔ Mapping, list ↔ Sequence 동치 정규화
_DICT_MAPPING_RE = re.compile(r'(?<!\w)(?:(?:collections\.abc|typing)\.(?:MutableMapping|Mapping)|(?<![.\w])(?:MutableMapping|Mapping))(?![.\w])')
_LIST_SEQUENCE_RE = re.compile(r'(?<!\w)(?:typing\.Sequence|(?<![.\w])Sequence)(?![.\w])')
_LIST_SEQUENCE_PRIVATE_RE = re.compile(r'(?<!\w)(?:(?:collections\.abc|typing)\.Sequence|(?<![.\w])Sequence)(?![.\w])')
_ANNOTATED_RE = re.compile(r'(?:typing_extensions\.|typing\.)?Annotated\[')


def _strip_annotated(s: str) -> str:
    """Annotated[T, ...] → T を재귀적으로 제거."""
    if "Annotated" not in s:
        return s
    result: list[str] = []
    i = 0
    while i < len(s):
        m = _ANNOTATED_RE.search(s, i)
        if not m:
            result.append(s[i:])
            break
        result.append(s[i:m.start()])
        depth = 1
        j = m.end()
        while j < len(s) and depth > 0:
            if s[j] in "([":
                depth += 1
            elif s[j] in ")]":
                depth -= 1
            j += 1
        inner = s[m.end():j - 1]
        parts = _top_level_split(inner, ",")
        first_arg = parts[0].strip() if parts else inner
        result.append(first_arg)
        i = j
    stripped = "".join(result)
    # 중첩 Annotated 처리를 위해 반복하되, 더 이상 줄어들지 않는
    # malformed/alias 문자열에서는 무한 재귀를 피한다.
    if "Annotated" in stripped and stripped != s:
        return _strip_annotated(stripped)
    return stripped


def _coerce_pred(s: str | None) -> str | None:
    """PRED 전용: Annotated만 제거 (Mapping/Sequence는 그대로)."""
    if not s:
        return s
    if "Annotated" in s:
        s = _strip_annotated(s)
    return s


def _coerce_gt(s: str | None) -> str | None:
    """GT 전용: Annotated 제거 + Mapping→dict, Sequence→list 정규화."""
    if not s:
        return s
    if "Annotated" in s:
        s = _strip_annotated(s)
    s = _DICT_MAPPING_RE.sub("dict", s)
    s = _LIST_SEQUENCE_RE.sub("list", s)
    return s


# 하위 호환용 alias
_coerce = _coerce_gt


def _coerce_gt_for_project(project: str | None, s: str | None) -> str | None:
    """Project-specific GT coercion.

    Keep the historical global leniency for every project, and extend it only
    for private-gpt so collections.abc.Sequence compares equal to list.
    """
    if project not in {"private_gpt", "private-gpt"}:
        return _coerce_gt(s)
    if not s:
        return s
    if "Annotated" in s:
        s = _strip_annotated(s)
    s = _DICT_MAPPING_RE.sub("dict", s)
    s = _LIST_SEQUENCE_PRIVATE_RE.sub("list", s)
    return s

MODES = ["aider", "claude", "pipeline", "typegen", "ours", "pyrefly_run1", "pipeline_static_run1"]


def _resolve_work_root(mode: str) -> Path:
    """mode 이름으로 work_root를 결정. StaticTyper PROJECT_ROOT를 우선, 없으면 HOME."""
    candidate = PROJECT_ROOT / f"processed_typybench_{mode}"
    if candidate.exists():
        return candidate
    return HOME / f"processed_typybench_{mode}"


def _discover_modes() -> list[str]:
    """PROJECT_ROOT와 HOME에서 processed_typybench_* 디렉토리를 자동 탐색."""
    seen: dict[str, Path] = {}
    for base in [PROJECT_ROOT, HOME]:
        for d in sorted(base.glob("processed_typybench_*")):
            if d.is_dir():
                suffix = d.name[len("processed_typybench_"):]
                if suffix not in seen:
                    seen[suffix] = d
    return list(seen.keys())

sys.path.insert(0, str(Path(__file__).parent))
from type_compare_utils import (
    build_import_map as _build_import_map,
    resolve_type as _resolve_type,
)


# ── type normalisation ────────────────────────────────────────────────────────

def _norm(type_str: str | None) -> str | None:
    if not type_str:
        return None
    s = type_str.strip()
    # forward reference 따옴표 제거: "Foo" → Foo
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1]
    if _TYPET5:
        try:
            return str(parse_type_str(s).normalized())
        except Exception:
            pass
    return s


def _canon(type_str: str | None) -> str | None:
    """typing.List → list, List → list, typing.Any → Any 등 표준 형식으로 통일."""
    if not type_str:
        return None
    # 1) typing.List → list, typing.Dict → dict (+ bare List/Dict variants)
    s = _TYPING_QUALIFIED_RE.sub(lambda m: _TYPING_ALIASES[m.group(1)], type_str)
    s = _TYPING_BARE_RE.sub(lambda m: _TYPING_ALIASES[m.group(1)], s)
    # 2) typing.Callable → Callable, typing.Any → Any, typing_extensions.X → X
    s = _TYPING_MODULE_PREFIX_RE.sub(r'\1', s)
    # 3) benchmark/runtime aliases with equivalent semantics
    s = _EQUIVALENT_TYPE_ALIAS_RE.sub(lambda m: _EQUIVALENT_TYPE_ALIASES[m.group(1)], s)
    # 4) Literal values are order-insensitive for type equality.
    s = _canonicalize_literal_args(s) or s
    return s


_COROUTINE_RE = re.compile(
    r'\bCoroutine\s*\[\s*Any\s*,\s*Any\s*,\s*(.+?)\s*\]'
)
_GENERATOR_RE = re.compile(
    r'\bGenerator\s*\[\s*(.+?)\s*,\s*None\s*,\s*None\s*\]'
)


def _normalize_async_types(s: str | None) -> str | None:
    """동치 비동기/제너레이터 타입을 공통 형식으로 정규화.

    Coroutine[Any, Any, T] → Awaitable[T]
    Generator[T, None, None] → Iterator[T]
    """
    if not s:
        return s
    s = _COROUTINE_RE.sub(lambda m: f"Awaitable[{m.group(1)}]", s)
    s = _GENERATOR_RE.sub(lambda m: f"Iterator[{m.group(1)}]", s)
    return s


def _base(type_str: str | None) -> str | None:
    if not type_str:
        return None
    return re.split(r"[\[\(]", type_str.strip())[0].strip().lower() or None


def _top_level_split(s: str, sep: str) -> list[str]:
    """sep으로 문자열을 분리하되, 괄호 안쪽은 무시."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    i = 0
    slen = len(sep)
    while i < len(s):
        c = s[i]
        if c in "([":
            depth += 1; cur.append(c); i += 1
        elif c in ")]":
            depth -= 1; cur.append(c); i += 1
        elif depth == 0 and s[i:i + slen] == sep:
            parts.append("".join(cur).strip())
            cur = []; i += slen
        else:
            cur.append(c); i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _canonicalize_literal_args(s: str | None) -> str | None:
    if not s or "Literal[" not in s:
        return s

    def _normalize_literal_value(part: str) -> str:
        p = part.strip()
        if len(p) >= 2 and p[0] == p[-1] and p[0] in {"'", '"'}:
            return repr(p[1:-1])
        # Some static tools emit Literal[foo] for string literal values.
        # Treat only simple bare identifiers as strings; keep bool/None,
        # numbers, and dotted enum-like values unchanged.
        if re.fullmatch(r"[A-Za-z_]\w*", p) and p not in {"True", "False", "None"}:
            return repr(p)
        return p

    result: list[str] = []
    i = 0
    while i < len(s):
        m = re.search(r"(?:typing\.)?Literal\[", s[i:])
        if not m:
            result.append(s[i:])
            break
        start = i + m.start()
        open_end = i + m.end()
        result.append(s[i:start])
        depth = 1
        j = open_end
        while j < len(s) and depth > 0:
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
            j += 1
        inner = s[open_end:j - 1]
        parts = [_normalize_literal_value(p) for p in _top_level_split(inner, ",")]
        result.append("Literal[" + ", ".join(sorted(dict.fromkeys(parts))) + "]")
        i = j
    return "".join(result)


def _sort_union(s: str | None) -> str | None:
    """Union 멤버를 정렬해 순서 무관 비교에 사용."""
    if not s:
        return s
    m = re.match(r"^Union\[(.+)\]$", s)
    if m:
        parts = _top_level_split(m.group(1), ", ")
        return "Union[" + ", ".join(sorted(parts)) + "]"
    if " | " in s:
        parts = _top_level_split(s, " | ")
        return " | ".join(sorted(parts))
    return s


def _strip_outer_generic(s: str, head: str) -> str | None:
    s = s.strip()
    prefix = f"{head}["
    if not s.startswith(prefix) or not s.endswith("]"):
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return None
    return s[len(prefix):-1]


def _top_level_union_parts(s: str) -> list[str] | None:
    inner = _strip_outer_generic(s, "Union")
    if inner is not None:
        return _top_level_split(inner, ",")
    parts = _top_level_split(s, " | ")
    if len(parts) > 1:
        return parts
    return None


def _tuple_union_variants(s: str | None) -> set[tuple[str, ...]] | None:
    if not s:
        return None
    s = s.strip()
    union_parts = _top_level_union_parts(s)
    if union_parts is not None:
        variants: set[tuple[str, ...]] = set()
        for part in union_parts:
            part_variants = _tuple_union_variants(part)
            if part_variants is None:
                return None
            variants.update(part_variants)
        return variants

    tuple_inner = _strip_outer_generic(s, "tuple")
    if tuple_inner is None:
        return None
    arg_choices: list[list[str]] = []
    for arg in _top_level_split(tuple_inner, ","):
        choices = _top_level_union_parts(arg.strip())
        arg_choices.append([p.strip() for p in choices] if choices else [arg.strip()])

    variants: set[tuple[str, ...]] = {()}
    for choices in arg_choices:
        if len(variants) * len(choices) > 64:
            return None
        variants = {prefix + (choice,) for prefix in variants for choice in choices}
    return variants


def _simplify_union_members(parts: list[str]) -> str:
    unique = sorted(dict.fromkeys(p.strip() for p in parts if p.strip()))
    if "Any" in unique:
        return "Any"
    if len(unique) == 1:
        return unique[0]
    return "Union[" + ", ".join(unique) + "]"


def _tuple_union_canonical(s: str | None) -> str | None:
    variants = _tuple_union_variants(s)
    if not variants:
        return None
    lengths = {len(v) for v in variants}
    if len(lengths) != 1:
        return None
    arity = next(iter(lengths))
    columns = [
        _simplify_union_members([variant[i] for variant in variants])
        for i in range(arity)
    ]
    return "tuple[" + ", ".join(columns) + "]"


def _tuple_union_equivalent(a: str | None, b: str | None) -> bool:
    a_canon = _tuple_union_canonical(a)
    b_canon = _tuple_union_canonical(b)
    if a_canon is None or b_canon is None:
        return False
    return _sort_union(a_canon) == _sort_union(b_canon)


# ── TypeAlias / TypeVar expand map ────────────────────────────────────────────

# 외부 패키지 bare-name aliases (pydantic 등)
_EXTERNAL_EXPAND: dict[str, str] = {
    # bare name → expansion (for project-local aliases without qualified prefix)
    "JsonSchemaValue": "dict[str, Any]",
    # fully-qualified external type aliases
    "starlette.types.Scope": "dict[str, Any]",
}

# qualified name 패턴: A.B (최소 1개의 점)
_QNAME_RE = re.compile(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+')

# 모듈 prefix 제거: flake8.plugins.finder.Plugins → Plugins
# (소문자 모듈 체인 + 최종 식별자)
_MODULE_PREFIX_RE = re.compile(r'\b(?:[a-z_]\w*\.)+([A-Za-z_]\w*)\b')


def _strip_module_prefixes(s: str | None) -> str | None:
    """타입 문자열에서 모듈 경로 prefix 제거. flake8.X.Plugins → Plugins."""
    if not s:
        return s
    return _MODULE_PREFIX_RE.sub(r'\1', s)

_TYPE_EXPR_KWS = ("Union", "Optional", "Literal", "Callable", "Tuple",
                  "List", "Dict", "Set", "Sequence", "Iterable", "|", "typing.", "Type[")


def _file_to_module(py_file: Path, src_roots: list[Path]) -> str | None:
    """파일 경로를 dotted module name으로 변환."""
    for src_root in src_roots:
        try:
            rel = py_file.relative_to(src_root)
        except ValueError:
            continue
        parts = list(rel.parts)
        if parts[-1] == "__init__.py":
            parts = parts[:-1]
        else:
            parts[-1] = parts[-1][:-3]
        return ".".join(parts) if parts else None
    return None


_SIMPLE_CLASS_RE = re.compile(r'^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$')


def _build_alias_expand_map(pred_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """소스 파일에서 TypeAlias / TypeVar(bound=) / 단순 클래스 별칭 정의를 수집.

    반환: (qualified_expand_map, typevar_short_map)
      - qualified_expand_map: {qualified_name: expansion}
        e.g. {"fastapi.types.DecoratedCallable": "Callable[..., Any]"}
      - typevar_short_map: {bare_name: expansion}
        TypeVar(bound=...) 전용 및 단순 클래스 별칭 (FileMode = Mode).
        GT에 locally-defined TypeVar/alias가 bare name으로 등장할 때 확장에 사용.
    """
    src_roots = [r for r in [pred_root, pred_root / "src"] if r.exists()]
    expand_map: dict[str, str] = {}
    short_map:  dict[str, str] = {}  # bare name → resolved expansion

    for py_file in pred_root.rglob("*.py"):
        module_name = _file_to_module(py_file, src_roots)
        if not module_name:
            continue
        try:
            src = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            continue

        file_imap = _build_import_map(tree)
        if module_name and "." in module_name:
            _resolve_relative_imap(file_imap, tree, module_name.rsplit(".", 1)[0])
        local_type_names = {
            node.name for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }

        def _canonical_alias_rhs(raw: str) -> str:
            rhs = _canon(raw) or raw
            # Literal values are values, not forward-reference type names.
            # Keep quotes so Literal["left"] and Literal['left'] normalize alike.
            if re.search(r"\b(?:typing\.)?Literal\s*\[", rhs):
                rhs = _resolve_type(rhs, file_imap)
                return _canon(_norm(rhs)) or _canon(rhs) or rhs
            # Forward references inside aliases: Union[str, "Style"] -> Union[str, Style]
            rhs = re.sub(
                r"(['\"])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)\1",
                lambda m: m.group(2),
                rhs,
            )
            rhs = _resolve_type(rhs, file_imap)
            for local_name in sorted(local_type_names, key=len, reverse=True):
                rhs = re.sub(
                    rf"(?<![.\w]){re.escape(local_name)}(?![\w])",
                    f"{module_name}.{local_name}",
                    rhs,
                )
            return _canon(_norm(rhs)) or _canon(rhs) or rhs

        for stmt in tree.body:
            if not (isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)):
                continue
            name = stmt.targets[0].id
            val = stmt.value
            qname = f"{module_name}.{name}"

            # TypeVar(bound=...) → bound expression
            func_name = None
            if isinstance(val, ast.Call):
                func_name = (getattr(val.func, "id", None)
                             or getattr(val.func, "attr", None))
            if func_name == "TypeVar":
                for kw in val.keywords:
                    if kw.arg == "bound":
                        try:
                            raw = ast.unparse(kw.value)
                            expansion = _canonical_alias_rhs(raw)
                            expand_map[qname] = expansion
                            short_map[name] = expansion
                        except Exception:
                            pass
                        break
                continue

            # TypeAlias heuristic: RHS가 타입 표현식
            try:
                rhs = ast.unparse(val)
            except Exception:
                continue
            if any(kw in rhs for kw in _TYPE_EXPR_KWS):
                expansion = _canonical_alias_rhs(rhs)
                expand_map[qname] = expansion
                short_map.setdefault(name, expansion)
                continue

            # 단순 클래스 별칭: FileMode = Mode, ErrorFormatter = Callable[..., str] 제외
            # RHS가 순수 identifier/dotted-name이고 첫 글자가 대문자면 클래스 별칭으로 간주
            if (not name.startswith("_")
                    and _SIMPLE_CLASS_RE.match(rhs)
                    and rhs[0].isupper()):
                resolved = _resolve_type(rhs, file_imap)
                canonical = _canon(resolved) or resolved
                if canonical and canonical != name:
                    expand_map[qname] = canonical
                    short_map[name] = canonical

    return expand_map, short_map


_BARE_IDENT_RE = re.compile(r'\b[A-Za-z_]\w*\b')


def _apply_alias_expand(
    type_str: str | None,
    expand_map: dict[str, str],
    short_map: dict[str, str] | None = None,
) -> str | None:
    """TypeAlias/TypeVar name을 재귀적으로 확장.

    expand_map: qualified name → expansion (pred/gt 모두 적용)
    short_map:  bare TypeVar name → expansion (GT의 locally-defined TypeVar 대응)
    """
    if not type_str:
        return type_str

    result = type_str
    short_keys = sorted((short_map or {}).keys(), key=len, reverse=True)
    bare_re = (
        re.compile(r'\b(' + '|'.join(re.escape(k) for k in short_keys) + r')\b')
        if short_keys else None
    )

    for _ in range(8):
        before = result
        if expand_map:
            def _replace(m: re.Match) -> str:
                qname = m.group(0)
                if qname in expand_map:
                    return expand_map[qname]
                if qname in _EXTERNAL_EXPAND:
                    return _EXTERNAL_EXPAND[qname]
                bare = qname.rsplit(".", 1)[-1]
                return _EXTERNAL_EXPAND.get(bare, qname)

            result = _QNAME_RE.sub(_replace, result)

        if bare_re is not None and short_map:
            def _replace_bare(m: re.Match) -> str:
                return short_map.get(m.group(0), m.group(0))

            result = bare_re.sub(_replace_bare, result)

        if result == before:
            break

    if result != type_str:
        return _canon(_norm(result)) or _canon(result) or result
    return type_str


# ── External package re-export map ────────────────────────────────────────────

@lru_cache(maxsize=1)
def _build_site_packages_reexport_map() -> dict[str, str]:
    """site-packages 최상위 패키지 __init__.py의 re-export로 단축 경로 맵 구축.

    e.g. click/__init__.py: from .core import Context
      → {"click.core.Context": "click.Context"}

    최상위 __init__.py만 스캔 (서브패키지는 미포함, 속도 최적화).
    """
    result: dict[str, str] = {}

    # site-packages 디렉토리 수집 (사용자 + 시스템)
    site_dirs: list[Path] = []
    try:
        site_dirs += [Path(p) for p in site.getsitepackages()]
    except Exception:
        pass
    try:
        site_dirs.append(Path(site.getusersitepackages()))
    except Exception:
        pass

    for site_dir in site_dirs:
        if not site_dir.exists():
            continue
        for init_file in site_dir.glob("*/__init__.py"):
            pkg_name = init_file.parent.name
            try:
                src = init_file.read_text(encoding="utf-8", errors="ignore")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tree = ast.parse(src)
            except Exception:
                continue

            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module or node.level == 0:
                    continue
                # 상대 import만: from .submodule import Name
                sub_parts = [pkg_name] + (node.module.split(".") if node.level == 1 else [])
                full_module = ".".join(sub_parts)
                for alias in node.names:
                    name = alias.name
                    as_name = alias.asname or name
                    long_path  = f"{full_module}.{name}"
                    short_path = f"{pkg_name}.{as_name}"
                    if long_path != short_path and len(short_path) < len(long_path):
                        if long_path not in result or len(short_path) < len(result[long_path]):
                            result[long_path] = short_path

    return result


# ── AST collection ────────────────────────────────────────────────────────────

def _has_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


class _Collector(ast.NodeVisitor):
    """Collect annotations and class inheritance information from a module."""

    def __init__(self) -> None:
        self.annotations: dict[str, dict] = {}
        self.class_bases: dict[str, set[str]] = {}
        self._scope: list[str] = []
        self._in_func: int = 0  # 함수 안에 있는 깊이

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # pipeline(usage_analysis)과 동일하게 nested function / @overload 제외
        if self._in_func > 0:
            return
        if _has_overload(node):
            return

        self._scope.append(node.name)
        qname = ".".join(self._scope)

        args = [
            (arg.arg, ast.unparse(arg.annotation) if arg.annotation else None)
            for arg in [*node.args.args, *node.args.kwonlyargs]
        ]
        ret = ast.unparse(node.returns) if node.returns else None
        self.annotations[qname] = {"args": args, "return": ret}

        self._in_func += 1
        self.generic_visit(node)
        self._in_func -= 1
        self._scope.pop()

    visit_FunctionDef      = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        qname = ".".join(self._scope)
        bases = {ast.unparse(base) for base in node.bases}
        if bases:
            self.class_bases[qname] = bases
        self.generic_visit(node)
        self._scope.pop()


def _resolve_relative_imap(imap: dict[str, str], tree: ast.Module, package: str) -> None:
    """imap의 relative import 항목을 절대경로로 교체.

    build_import_map은 `from .models import X`를 `X → models.X`로 저장하지만
    _build_alias_expand_map은 절대경로(typer.models.X)로 수집하므로 불일치가 생긴다.
    package(예: "typer")를 알면 relative prefix를 절대경로로 보정할 수 있다.
    """
    if not package:
        return
    pkg_parts = package.split(".")
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        # level=1 → 현재 패키지, level=2 → 부모 패키지, …
        base_parts = pkg_parts[:max(0, len(pkg_parts) - (node.level - 1))]
        base = ".".join(base_parts)
        abs_module = f"{base}.{node.module}" if node.module else base
        for alias in node.names:
            key = alias.asname or alias.name
            rel_fqn = f"{node.module}.{alias.name}" if node.module else alias.name
            if imap.get(key) == rel_fqn:
                imap[key] = f"{abs_module}.{alias.name}"


def _collect_file(path: Path, src_roots: list[Path] | None = None) -> tuple[dict[str, dict], dict[str, str], dict[str, set[str]]]:
    """(annotations, import_alias_map, class_bases) 반환. 파싱 실패 시 빈 dict들."""
    import warnings
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return {}, {}, {}
    c = _Collector()
    c.visit(tree)
    imap = _build_import_map(tree)
    if src_roots:
        module_path = _file_to_module(path, src_roots)
        if module_path and "." in module_path:
            _resolve_relative_imap(imap, tree, module_path.rsplit(".", 1)[0])
    return c.annotations, imap, c.class_bases


def _py_files(root: Path, extra_exclude: set[str] | None = None) -> list[Path]:
    exclude = EXCLUDE_DIRS | (extra_exclude or set())
    return [
        p for p in root.rglob("*.py")
        if not any(part in p.parts for part in exclude)
    ]


def _ast_parseable(path: Path) -> bool:
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(src)
        return True
    except SyntaxError:
        return False


# ── per-project evaluation ────────────────────────────────────────────────────

def _normalize_with_reexport(s: str | None, reexport_sorted: list[tuple[str, str]]) -> str | None:
    """resolve_type 이후 긴 모듈 경로를 __init__ re-export 기반 짧은 경로로 정규화.

    reexport_sorted: (long_path, short_path) 쌍을 long_path 길이 내림차순으로 미리 정렬한 리스트.
    호출마다 sort를 반복하지 않도록 evaluate_project에서 한 번만 정렬해서 넘긴다.
    """
    if not s or not reexport_sorted:
        return s
    for long_path, short_path in reexport_sorted:
        if long_path in s:          # 빠른 substring 체크로 regex 호출 최소화
            s = s.replace(long_path, short_path)
    return s


def _self_class_from_qname(qname: str) -> str | None:
    parts = qname.split(".")
    return parts[-2] if len(parts) >= 2 else None


def _replace_self_type(type_str: str | None, self_class: str | None) -> str | None:
    if not type_str or not self_class:
        return type_str
    return re.sub(r'(?<![.\w])Self(?![\w])', self_class, type_str)


def _ancestor_classes(class_name: str | None, class_bases: dict[str, set[str]] | None) -> set[str]:
    if not class_name or not class_bases:
        return set()
    result: set[str] = set()
    stack = list(class_bases.get(class_name, set()))
    seen: set[str] = set()
    while stack:
        base = stack.pop()
        if base in seen:
            continue
        seen.add(base)
        result.add(base)
        result.add(_strip_module_prefixes(base))
        bare = base.rsplit(".", 1)[-1]
        result.add(bare)
        for parent in class_bases.get(base, set()):
            stack.append(parent)
        for parent in class_bases.get(bare, set()):
            stack.append(parent)
    return result


def _self_prediction_matches_gt(
    raw_gt: str | None,
    raw_pred: str | None,
    self_class: str | None,
    self_base_classes: set[str] | None,
) -> bool:
    if not raw_gt or not raw_pred or not self_class:
        return False
    if not re.search(r'(?<![.\w])Self(?![\w])', raw_pred):
        return False
    gt_names = {_strip_module_prefixes(raw_gt), raw_gt}
    accepted = {self_class}
    for base in self_base_classes or set():
        accepted.add(base)
        accepted.add(_strip_module_prefixes(base))
    return bool(gt_names & accepted)


def _compare_slot(
    gt_type: str | None,
    pred_type: str | None,
    gt_imap: dict,
    pred_imap: dict,
    project: str | None = None,
    reexport_sorted: list[tuple[str, str]] | None = None,
    alias_expand_map: dict[str, str] | None = None,
    typevar_short_map: dict[str, str] | None = None,
    self_class: str | None = None,
    self_base_classes: set[str] | None = None,
    self_class_bases: dict[str, set[str]] | None = None,
) -> tuple[bool, bool]:
    """(exact_match, base_match) 반환."""
    _re_sorted = reexport_sorted or []
    raw_gt   = _normalize_with_reexport(_canon(_norm(_resolve_type(gt_type,   gt_imap))), _re_sorted) if gt_type   else None
    raw_pred = _normalize_with_reexport(_canon(_norm(_resolve_type(pred_type, pred_imap))), _re_sorted) if pred_type else None
    # Coroutine[Any, Any, T]→Awaitable[T], Generator[T,None,None]→Iterator[T]
    raw_gt   = _normalize_async_types(raw_gt)
    raw_pred = _normalize_async_types(raw_pred)
    if self_class_bases:
        self_base_classes = set(self_base_classes or set()) | _ancestor_classes(self_class, self_class_bases)
    if _self_prediction_matches_gt(raw_gt, raw_pred, self_class, self_base_classes):
        return True, True
    raw_gt   = _replace_self_type(raw_gt, self_class)
    raw_pred = _replace_self_type(raw_pred, self_class)
    # TypeAlias / TypeVar(bound=) expand: qualified name → concrete type.
    # 확장 전에 이미 동일하면(예: gt/pred 둘 다 DecoratedCallable) 바로 True.
    if raw_gt and raw_pred and raw_gt == raw_pred:
        return True, True
    # typevar_short_map: locally-defined TypeVar bare name → bound 타입
    # (e.g. T_template_filter → ft.TemplateFilterCallable)
    # pred/gt 양쪽 모두에 적용: bare TypeVar가 pred에 있어도, gt에 있어도 bound 타입으로 확장
    if alias_expand_map or typevar_short_map:
        em = alias_expand_map or {}
        if raw_pred:
            raw_pred = _apply_alias_expand(raw_pred, em, typevar_short_map)
            # TypeVar(bound=ft.Foo) expansion may produce a bare alias name
            # (e.g. T_error_handler -> ErrorHandlerCallable). Resolve it in
            # the prediction file namespace and apply re-export normalization
            # before comparing with GT's qualified/re-exported spelling.
            raw_pred = _normalize_with_reexport(
                _canon(_norm(_resolve_type(raw_pred, pred_imap))), _re_sorted
            )
        if raw_gt:
            expanded_gt = _apply_alias_expand(raw_gt, em, typevar_short_map)
            expanded_gt = _normalize_with_reexport(
                _canon(_norm(_resolve_type(expanded_gt, gt_imap))), _re_sorted
            )
            if raw_pred and expanded_gt == raw_pred:
                return True, True
            raw_gt = expanded_gt

    n_gt        = _coerce_gt_for_project(project, raw_gt)
    n_pred_raw  = _coerce_pred(raw_pred)  # PRED: Annotated 제거만, Mapping/Sequence 유지
    n_pred_full = _coerce_gt(raw_pred)    # PRED: GT와 동일한 정규화 (동일 abstract 타입 비교용)

    # GT가 abstract 타입을 포함했는지 여부
    gt_was_abstract = bool(raw_gt and n_gt != _coerce_pred(raw_gt))

    # exact match:
    # (a) PRED(raw) == GT(normalized): GT=abstract+PRED=concrete, 또는 둘 다 concrete/동일
    # (b) GT도 abstract였을 때 PRED(normalized) == GT(normalized): 둘 다 같은 abstract 타입
    _sn_gt        = _sort_union(n_gt)
    _sn_pred_raw  = _sort_union(n_pred_raw)
    _sn_pred_full = _sort_union(n_pred_full)
    exact = bool(n_pred_raw and (
        _sn_pred_raw == _sn_gt
        or (gt_was_abstract and _sn_pred_full == _sn_gt)
    ))
    # Also accept abstract mapping predictions for concrete dict ground truth:
    # dict[K, V] ≈ Mapping[K, V] / MutableMapping[K, V].
    if (
        not exact
        and raw_pred
        and _DICT_MAPPING_RE.search(raw_pred)
        and _sn_pred_full == _sn_gt
    ):
        exact = True
    if not exact and _tuple_union_equivalent(n_gt, n_pred_raw):
        exact = True
    # module prefix 무시 비교: 양쪽 strip 후 일치 + 최소 한쪽에서 실제 strip 발생
    # tuple[flake8.X.Plugins, argparse.Namespace] vs tuple[Plugins, argparse.Namespace] → True
    if not exact and n_gt and n_pred_raw:
        s_gt   = _strip_module_prefixes(n_gt)
        s_pred = _strip_module_prefixes(n_pred_raw)
        if s_gt == s_pred and (s_gt != n_gt or s_pred != n_pred_raw):
            exact = True
    base  = exact or bool(_base(n_gt) and _base(n_gt) == _base(n_pred_full))
    return exact, base


def _avg_or_none(values) -> float | None:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def _typesim_data_by_dict(score_dict: dict, result) -> dict:
    if not score_dict:
        return {
            "overall_score": None,
            "overall_score_wo_missing": None,
            "missing_ratio": None,
            "depth_scores": {},
            "lower_than_5_average": None,
            "lower_than_10_average": None,
        }
    missing_vars = getattr(result, "missing_vars", set())
    overall = sum(score_dict.values()) / len(score_dict)
    present = len(score_dict) - len(missing_vars)
    overall_wo_missing = overall * len(score_dict) / present if present else 0

    by_depth: dict[int, list[float]] = {i: [] for i in range(1, 6)}
    type_to_scores: dict[str, list[float]] = {}
    for var_name, score in score_dict.items():
        meta = result.a_meta_dict.get(var_name)
        if meta is None:
            continue
        depth = min(getattr(meta, "depth", 1), 5)
        by_depth.setdefault(depth, []).append(score)
        type_label = str(getattr(meta, "mypy_type", ""))
        type_to_scores.setdefault(type_label, []).append(score)

    def avg_for_rare(limit: int) -> float | None:
        avgs = [sum(v) / len(v) for v in type_to_scores.values() if 0 < len(v) < limit]
        return _avg_or_none(avgs)

    return {
        "overall_score": overall,
        "overall_score_wo_missing": overall_wo_missing,
        "missing_ratio": len(missing_vars) / len(score_dict),
        "depth_scores": {d: _avg_or_none(scores) for d, scores in by_depth.items()},
        "lower_than_5_average": avg_for_rare(5),
        "lower_than_10_average": avg_for_rare(10),
    }


def _load_typesim_result(
    project: str,
    pred_root: Path,
    typesim_root: Path,
    baseline_root: Path | None = None,
):
    """Load official TypyBench repo similarity result for one project."""
    src_dir = typesim_root / "src"
    if not src_dir.exists():
        raise RuntimeError(f"TypyBench src directory not found: {src_dir}")
    src_s = str(src_dir)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)

    from typybench.repo_similarity import get_repo_similarity

    gt_root = DATA_ROOT / project / "original_repo"
    if baseline_root is None:
        baseline_root = DATA_ROOT / project / "repo_without_types"
    return get_repo_similarity(
        str(gt_root),
        str(pred_root),
        base_line_repo_path=str(baseline_root) if baseline_root else None,
    )


def _summarize_typesim_result(result) -> dict:
    sim = _typesim_data_by_dict(result.score_dict, result)
    exact = _typesim_data_by_dict(result.exact_match_score_dict, result)
    return {
        "typesim_total_vars": len(result.score_dict),
        "typesim_missing_vars": len(getattr(result, "missing_vars", set())),
        "typesim_overall": sim["overall_score"],
        "typesim_wo_missing": sim["overall_score_wo_missing"],
        "typesim_missing_ratio": sim["missing_ratio"],
        "typesim_exact_overall": exact["overall_score"],
        "typesim_exact_wo_missing": exact["overall_score_wo_missing"],
        "typesim_depth_scores": sim["depth_scores"],
        "typesim_depth_exact_scores": exact["depth_scores"],
        "typesim_lower_than_5_average": sim["lower_than_5_average"],
        "typesim_lower_than_10_average": sim["lower_than_10_average"],
        "typesim_lower_than_5_average_exact": exact["lower_than_5_average"],
        "typesim_lower_than_10_average_exact": exact["lower_than_10_average"],
        "typesim_repo_a_consistency": result.a_repo_stat.get("filtered_errors_count"),
        "typesim_repo_b_consistency": result.b_repo_stat.get("filtered_errors_count"),
    }


def _compute_typesim_project(
    project: str,
    pred_root: Path,
    typesim_root: Path,
    baseline_root: Path | None = None,
) -> dict | None:
    """Compute official TypyBench TypeSim summary for one project."""
    result = _load_typesim_result(project, pred_root, typesim_root, baseline_root)
    return _summarize_typesim_result(result)


def _module_name_from_rel_file(file_name: str | None) -> str | None:
    if not file_name:
        return None
    parts = Path(file_name).with_suffix("").parts
    if parts and parts[0] in {"src", "lib"}:
        parts = parts[1:]
    if not parts:
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def _typesim_key_candidates_for_wrong(item: dict) -> list[str]:
    suffix = "::return" if item.get("param") == "return" else f"@{item['param']}"
    qname = item["function"]
    candidates = [f"{qname}{suffix}"]
    module = _module_name_from_rel_file(item.get("file"))
    if module and not qname.startswith(f"{module}."):
        candidates.insert(0, f"{module}.{qname}{suffix}")
    return candidates


def _summarize_wrong_typesim(wrong: list[dict], typesim_result) -> dict:
    scores = typesim_result.score_dict
    missing_vars = getattr(typesim_result, "missing_vars", set())
    scored_values: list[float] = []
    matched = 0
    missing = 0

    for item in wrong:
        key = next((k for k in _typesim_key_candidates_for_wrong(item) if k in scores), None)
        item["typesim_key"] = key
        if key is None:
            item["typesim_score"] = None
            item["typesim_missing"] = None
            continue
        matched += 1
        score = float(scores[key])
        item["typesim_score"] = score
        item["typesim_missing"] = key in missing_vars
        if key in missing_vars:
            missing += 1
        else:
            scored_values.append(score)

    wrong_scores = [float(item["typesim_score"]) for item in wrong if item.get("typesim_score") is not None]
    return {
        "typesim_wrong_total": len(wrong),
        "typesim_wrong_matched": matched,
        "typesim_wrong_unmatched": len(wrong) - matched,
        "typesim_wrong_missing": missing,
        "typesim_wrong_score_sum": sum(wrong_scores),
        "typesim_wrong_present_score_sum": sum(scored_values),
        "typesim_wrong_overall": _avg_or_none(wrong_scores),
        "typesim_wrong_wo_missing": _avg_or_none(scored_values),
    }


def evaluate_project(
    project: str,
    work_root: Path,
    strip_root: Path | None = None,
    use_typesim: bool = False,
    use_typesim_wrong_only: bool = False,
    typesim_root: Path = DEFAULT_TYPESIM_ROOT,
    sample_files: set[str] | None = None,
) -> dict | None:
    """Evaluate type annotation accuracy for a project.

    strip_root: stripped 입력 디렉토리. 지정 시 정적분석이 새로 추가한 annotation만
                평가(precision 모드). None이면 ground truth 전체 대비 평가(기존 동작).
    sample_files: 지정 시 manifest에 포함된 relative .py 파일만 평가.

    반환 dict에는 항상 'wrong' 키가 포함됩니다:
        [{"file", "function", "param", "gt_type", "pred_type"}, ...]
    """
    gt_root   = DATA_ROOT / project / "original_repo"
    pred_root = work_root / project

    if not gt_root.exists() or not pred_root.exists():
        return None

    # __init__.py re-export 기반 경로 정규화 맵 (typer.main.Typer → typer.Typer 등)
    # site-packages 맵(lru_cache)과 프로젝트 맵을 합쳐 길이 내림차순으로 한 번만 정렬
    from postprocess_type_aliases import _build_reexport_simplification_map
    _reexport_combined = {**_build_site_packages_reexport_map(),
                          **_build_reexport_simplification_map(gt_root)}
    reexport_sorted = sorted(_reexport_combined.items(), key=lambda kv: -len(kv[0]))

    # TypeAlias / TypeVar(bound=) expand 맵 (fastapi.types.DecoratedCallable → Callable[..., Any])
    alias_expand_map, typevar_short_map = _build_alias_expand_map(pred_root)

    gt_src_roots   = [r for r in [gt_root,   gt_root   / "src"] if r.exists()]
    pred_src_roots = [r for r in [pred_root, pred_root / "src"] if r.exists()]

    exact_c = base_c = total = total_possible = n_funcs = 0
    wrong: list[dict] = []

    extra_exclude = PROJECT_EXCLUDE_DIRS.get(project)
    for gt_file in _py_files(gt_root, extra_exclude):
        rel = gt_file.relative_to(gt_root)
        rel_s = rel.as_posix()
        if sample_files is not None and rel_s not in sample_files:
            continue
        pred_file = pred_root / rel
        if not pred_file.exists():
            continue
        if not _ast_parseable(pred_file):
            continue

        gt_anns,   gt_imap,   gt_bases   = _collect_file(gt_file,   gt_src_roots)
        pred_anns, pred_imap, pred_bases = _collect_file(pred_file, pred_src_roots)

        strip_anns: dict[str, dict] = {}
        if strip_root is not None:
            strip_file = strip_root / rel
            if strip_file.exists():
                strip_anns, _, _ = _collect_file(strip_file, pred_src_roots)

        for qname, gt in gt_anns.items():
            pred  = pred_anns.get(qname, {})
            strip = strip_anns.get(qname, {})
            n_funcs += 1

            strip_arg_map = dict(strip.get("args", []))
            pred_arg_map  = dict(pred.get("args", []))

            # ── args ──
            for arg_name, gt_type in gt["args"]:
                if gt_type is None or arg_name in ("self", "cls"):
                    continue

                pred_type = pred_arg_map.get(arg_name)

                if strip_root is not None:
                    if strip_arg_map.get(arg_name) is not None:
                        continue
                    total_possible += 1
                    if pred_type is None:
                        continue

                total += 1
                self_class = _self_class_from_qname(qname)
                self_bases = pred_bases.get(qname.rsplit(".", 1)[0], set()) or gt_bases.get(qname.rsplit(".", 1)[0], set())
                class_bases = {**gt_bases, **pred_bases}
                exact, base = _compare_slot(gt_type, pred_type, gt_imap, pred_imap, project, reexport_sorted, alias_expand_map, typevar_short_map, self_class, self_bases, class_bases)
                if exact:
                    exact_c += 1
                if base:
                    base_c += 1
                if not exact:
                    wrong.append({
                        "file":      str(rel),
                        "function":  qname,
                        "param":     arg_name,
                        "gt_type":   _canon(_norm(_resolve_type(gt_type, gt_imap))),
                        "pred_type": _canon(_norm(_resolve_type(pred_type, pred_imap))) if pred_type else None,
                    })

            # ── return ──
            gt_ret    = gt["return"]
            pred_ret  = pred.get("return")
            strip_ret = strip.get("return")

            if strip_root is not None:
                if strip_ret is not None:
                    continue
                if gt_ret is None:
                    continue
                total_possible += 1
                if pred_ret is None:
                    continue
                total += 1
                self_class = _self_class_from_qname(qname)
                self_bases = pred_bases.get(qname.rsplit(".", 1)[0], set()) or gt_bases.get(qname.rsplit(".", 1)[0], set())
                class_bases = {**gt_bases, **pred_bases}
                exact, base = _compare_slot(gt_ret, pred_ret, gt_imap, pred_imap, project, reexport_sorted, alias_expand_map, typevar_short_map, self_class, self_bases, class_bases)
                if exact:
                    exact_c += 1
                if base:
                    base_c += 1
                if not exact:
                    wrong.append({
                        "file":      str(rel),
                        "function":  qname,
                        "param":     "return",
                        "gt_type":   _canon(_norm(_resolve_type(gt_ret, gt_imap))),
                        "pred_type": _canon(_norm(_resolve_type(pred_ret, pred_imap))),
                    })
            else:
                if gt_ret is not None:
                    total += 1
                    self_class = _self_class_from_qname(qname)
                    self_bases = pred_bases.get(qname.rsplit(".", 1)[0], set()) or gt_bases.get(qname.rsplit(".", 1)[0], set())
                    class_bases = {**gt_bases, **pred_bases}
                    exact, base = _compare_slot(gt_ret, pred_ret, gt_imap, pred_imap, project, reexport_sorted, alias_expand_map, typevar_short_map, self_class, self_bases, class_bases)
                    if exact:
                        exact_c += 1
                    if base:
                        base_c += 1
                    if not exact:
                        wrong.append({
                            "file":      str(rel),
                            "function":  qname,
                            "param":     "return",
                            "gt_type":   _canon(_norm(_resolve_type(gt_ret, gt_imap))),
                            "pred_type": _canon(_norm(_resolve_type(pred_ret, pred_imap))) if pred_ret else None,
                        })

    if total == 0:
        return None

    tp = total_possible if strip_root is not None else total
    typesim: dict = {}
    if use_typesim or use_typesim_wrong_only:
        try:
            typesim_result = _load_typesim_result(
                project,
                pred_root,
                typesim_root=typesim_root,
                baseline_root=strip_root,
            )
            if use_typesim:
                typesim.update(_summarize_typesim_result(typesim_result))
            if use_typesim_wrong_only:
                typesim.update(_summarize_wrong_typesim(wrong, typesim_result))
        except Exception as e:
            print(f"  [typesim warn] {project}: {e}")
            typesim = {"typesim_error": str(e)}

    exact_precision = exact_c / total
    base_precision = base_c / total
    exact_recall = exact_c / tp if tp else 0.0
    base_recall = base_c / tp if tp else 0.0
    if "typesim_wrong_score_sum" in typesim:
        typesim["typesim_final_score"] = (exact_c + typesim["typesim_wrong_score_sum"]) / total
        typesim["typesim_final_score_wo_missing"] = (
            exact_c + typesim["typesim_wrong_present_score_sum"]
        ) / total

    result = {
        "project":        project,
        "n_funcs":        n_funcs,
        "total":          total,
        "total_possible": tp,
        "exact_correct":  exact_c,
        "base_correct":   base_c,
        "exact_acc":      round(exact_precision, 4),
        "base_acc":       round(base_precision, 4),
        "exact_precision": round(exact_precision, 4),
        "base_precision":  round(base_precision, 4),
        "exact_recall":    round(exact_recall, 4),
        "base_recall":     round(base_recall, 4),
        "coverage":       round(total / tp, 4) if tp else 0.0,
        "wrong":          wrong,
    }
    result.update(typesim)
    return result


def _load_sample_files(project: str, manifest_name: str | None) -> set[str] | None:
    if not manifest_name:
        return None
    path = DATA_ROOT / project / manifest_name
    if not path.exists():
        print(f"  [manifest warn] {project}: missing {path.name}")
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("selected_files", []))


def run_evaluation(
    mode: str,
    projects: list[str],
    parallel: bool,
    strip_suffix: str | None = None,
    work_root: Path | None = None,
    use_typesim: bool = False,
    use_typesim_wrong_only: bool = False,
    typesim_root: Path = DEFAULT_TYPESIM_ROOT,
    sample_manifest: str | None = None,
) -> list[dict]:
    if work_root is None:
        work_root = _resolve_work_root(mode)
    results: list[dict] = []

    def _sr(p: str) -> Path | None:
        return (DATA_ROOT / p / f"repo_{strip_suffix}") if strip_suffix else None

    sample_files_by_project = {p: _load_sample_files(p, sample_manifest) for p in projects}

    if parallel:
        workers = min(16, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(
                    evaluate_project, p, work_root, strip_root=_sr(p),
                    use_typesim=use_typesim,
                    use_typesim_wrong_only=use_typesim_wrong_only,
                    typesim_root=typesim_root,
                    sample_files=sample_files_by_project[p],
                ): p
                for p in projects
            }
            for fut in as_completed(futures):
                try:
                    r = fut.result(timeout=120)
                    if r:
                        results.append(r)
                except Exception as e:
                    print(f"  [!] {futures[fut]}: {e}")
    else:
        for p in projects:
            r = evaluate_project(
                p, work_root, strip_root=_sr(p),
                use_typesim=use_typesim,
                use_typesim_wrong_only=use_typesim_wrong_only,
                typesim_root=typesim_root,
                sample_files=sample_files_by_project[p],
            )
            if r:
                results.append(r)

    results.sort(key=lambda x: x["project"])
    return results


# ── output helpers ────────────────────────────────────────────────────────────

def _pct(v: float) -> str:
    return f"{v * 100:6.2f}%"


def _pct_opt(v) -> str:
    return "   N/A" if v is None else _pct(float(v))


def print_comparison_table(all_results: dict[str, list[dict]], split_label: str) -> None:
    """Print a side-by-side comparison table when --mode all is used."""
    modes = list(all_results.keys())
    col_w = 10

    # collect all projects across modes
    all_projects = sorted({r["project"] for rs in all_results.values() for r in rs})

    # index by project
    indexed = {
        mode: {r["project"]: r for r in results}
        for mode, results in all_results.items()
    }

    header_mode = "".join(f"{'Exact':>{col_w}}{'Base':>{col_w}}" for _ in modes)
    mode_label  = "".join(f"{m:>{col_w*2}}" for m in modes)
    sep = "-" * (35 + col_w * 2 * len(modes))

    print(f"\n{'='*len(sep)}")
    print(f"  Comparison   Split: {split_label}")
    print(f"{'='*len(sep)}")
    print(f"{'Project':<35}{mode_label}")
    print(f"{'':35}{header_mode}")
    print(sep)

    for proj in all_projects:
        row = f"{proj:<35}"
        for mode in modes:
            r = indexed[mode].get(proj)
            if r:
                row += f"{_pct(r['exact_acc']):>{col_w}}{_pct(r['base_acc']):>{col_w}}"
            else:
                row += f"{'N/A':>{col_w}}{'N/A':>{col_w}}"
        print(row)

    print(sep)
    row = f"{'OVERALL':<35}"
    for mode in modes:
        rs = all_results[mode]
        if rs:
            tot = sum(r["total"] for r in rs)
            ex  = sum(r["exact_correct"] for r in rs)
            ba  = sum(r["base_correct"]  for r in rs)
            row += f"{_pct(ex/tot):>{col_w}}{_pct(ba/tot):>{col_w}}"
        else:
            row += f"{'N/A':>{col_w}}{'N/A':>{col_w}}"
    print(row)
    print(f"{'='*len(sep)}")



def print_typesim_table(mode: str, results: list[dict], split_label: str) -> None:
    has_typesim = any("typesim_overall" in r for r in results)
    has_wrong_typesim = any("typesim_wrong_overall" in r for r in results)
    if not has_typesim and not has_wrong_typesim:
        print("[warn] --typesim-only-output requested, but no TypeSim data is available")
        return

    w = 35 + 8 + (20 if has_typesim else 0) + (50 if has_wrong_typesim else 0)
    print(f"\n{'='*w}")
    print(f"  Mode: {mode}   Split: {split_label}   Projects: {len(results)}")
    print(f"{'='*w}")
    header = f"{'Project':<35} {'Funcs':>6}"
    if has_typesim:
        header += f"  {'TypeSim':>8}  {'TSim-WM':>8}"
    if has_wrong_typesim:
        header += f"  {'WCount':>8}  {'WTypeSim':>8}  {'WTSim-WM':>8}  {'FinalTS':>8}  {'FinalWM':>8}"
    print(header)
    print(f"{'-'*w}")

    for r in results:
        row = f"{r['project']:<35} {r.get('n_funcs', '-'):>6}"
        if has_typesim:
            row += f"  {_pct_opt(r.get('typesim_overall')):>8}  {_pct_opt(r.get('typesim_wo_missing')):>8}"
        if has_wrong_typesim:
            row += (
                f"  {str(r.get('typesim_wrong_matched', '')):>8}"
                f"  {_pct_opt(r.get('typesim_wrong_overall')):>8}"
                f"  {_pct_opt(r.get('typesim_wrong_wo_missing')):>8}"
                f"  {_pct_opt(r.get('typesim_final_score')):>8}"
                f"  {_pct_opt(r.get('typesim_final_score_wo_missing')):>8}"
            )
        print(row)

    print(f"{'-'*w}")
    if results:
        n_f = sum(r.get("n_funcs", 0) for r in results)
        tsim_weight = sum(r.get("typesim_total_vars", 0) or 0 for r in results)
        tsim_overall = (
            sum((r.get("typesim_overall") or 0) * (r.get("typesim_total_vars", 0) or 0) for r in results) / tsim_weight
            if has_typesim and tsim_weight else None
        )
        tsim_present_weight = sum(
            max((r.get("typesim_total_vars", 0) or 0) - (r.get("typesim_missing_vars", 0) or 0), 0)
            for r in results
        )
        tsim_wo_missing = (
            sum(
                (r.get("typesim_wo_missing") or 0)
                * max((r.get("typesim_total_vars", 0) or 0) - (r.get("typesim_missing_vars", 0) or 0), 0)
                for r in results
            ) / tsim_present_weight
            if has_typesim and tsim_present_weight else None
        )
        wrong_weight = sum(r.get("typesim_wrong_matched", 0) or 0 for r in results)
        wrong_present_weight = sum(
            max((r.get("typesim_wrong_matched", 0) or 0) - (r.get("typesim_wrong_missing", 0) or 0), 0)
            for r in results
        )
        wrong_tsim = (
            sum((r.get("typesim_wrong_overall") or 0) * (r.get("typesim_wrong_matched", 0) or 0) for r in results) / wrong_weight
            if has_wrong_typesim and wrong_weight else None
        )
        wrong_tsim_wo_missing = (
            sum(
                (r.get("typesim_wrong_wo_missing") or 0)
                * max((r.get("typesim_wrong_matched", 0) or 0) - (r.get("typesim_wrong_missing", 0) or 0), 0)
                for r in results
            ) / wrong_present_weight
            if has_wrong_typesim and wrong_present_weight else None
        )
        total_slots = sum(r.get("total", 0) for r in results)
        exact_correct = sum(r.get("exact_correct", 0) for r in results)
        final_tsim = (
            (exact_correct + sum(r.get("typesim_wrong_score_sum", 0) or 0 for r in results)) / total_slots
            if has_wrong_typesim and total_slots else None
        )
        final_tsim_wo_missing = (
            (exact_correct + sum(r.get("typesim_wrong_present_score_sum", 0) or 0 for r in results)) / total_slots
            if has_wrong_typesim and total_slots else None
        )
        row = f"{'OVERALL':<35} {n_f:>6}"
        if has_typesim:
            row += f"  {_pct_opt(tsim_overall):>8}  {_pct_opt(tsim_wo_missing):>8}"
        if has_wrong_typesim:
            row += (
                f"  {wrong_weight:>8}  {_pct_opt(wrong_tsim):>8}"
                f"  {_pct_opt(wrong_tsim_wo_missing):>8}"
                f"  {_pct_opt(final_tsim):>8}  {_pct_opt(final_tsim_wo_missing):>8}"
            )
        print(row)
    print(f"{'='*w}")


def print_table(mode: str, results: list[dict], split_label: str, typesim_only_output: bool = False) -> None:
    if typesim_only_output:
        print_typesim_table(mode, results, split_label)
        return
    precision_mode = any(r.get("total_possible", r["total"]) != r["total"] for r in results)
    has_typesim = any("typesim_overall" in r for r in results)
    has_wrong_typesim = any("typesim_wrong_overall" in r for r in results)
    extra_cols = (2 if has_typesim else 0) + (5 if has_wrong_typesim else 0)
    w = (104 if precision_mode else 72) + extra_cols * 10
    print(f"\n{'='*w}")
    print(f"  Mode: {mode}   Split: {split_label}   Projects: {len(results)}")
    print(f"{'='*w}")
    if precision_mode:
        header = f"{'Project':<35} {'Funcs':>6} {'Ann/Tot':>10}  {'Cov':>6}  {'ExactP':>8}  {'BaseP':>8}  {'ExactR':>8}  {'BaseR':>8}"
    else:
        header = f"{'Project':<35} {'Funcs':>6} {'Slots':>6}  {'Exact':>8}  {'Base':>8}"
    if has_typesim:
        header += f"  {'TypeSim':>8}  {'TSim-WM':>8}"
    if has_wrong_typesim:
        header += f"  {'WCount':>8}  {'WTypeSim':>8}  {'WTSim-WM':>8}  {'FinalTS':>8}  {'FinalWM':>8}"
    print(header)
    print(f"{'-'*w}")
    for r in results:
        tp = r.get("total_possible", r["total"])
        tsim_cols = ""
        if has_typesim:
            tsim_cols += (
                f"  {_pct_opt(r.get('typesim_overall')):>8}"
                f"  {_pct_opt(r.get('typesim_wo_missing')):>8}"
            )
        if has_wrong_typesim:
            tsim_cols += (
                f"  {str(r.get('typesim_wrong_matched', '')):>8}"
                f"  {_pct_opt(r.get('typesim_wrong_overall')):>8}"
                f"  {_pct_opt(r.get('typesim_wrong_wo_missing')):>8}"
                f"  {_pct_opt(r.get('typesim_final_score')):>8}"
                f"  {_pct_opt(r.get('typesim_final_score_wo_missing')):>8}"
            )
        if precision_mode:
            print(
                f"{r['project']:<35} {r.get('n_funcs', '-'):>6} {r['total']:>4}/{tp:<5}"
                f"  {_pct(r.get('coverage', 1.0)):>6}  {_pct(r.get('exact_precision', r['exact_acc'])):>8}  {_pct(r.get('base_precision', r['base_acc'])):>8}"
                f"  {_pct(r.get('exact_recall', r['exact_acc'])):>8}  {_pct(r.get('base_recall', r['base_acc'])):>8}"
                f"{tsim_cols}"
            )
        else:
            print(
                f"{r['project']:<35} {r.get('n_funcs', '-'):>6} {r['total']:>6}"
                f"  {_pct(r['exact_acc']):>8}  {_pct(r['base_acc']):>8}"
                f"{tsim_cols}"
            )
    print(f"{'-'*w}")
    if results:
        n_f   = sum(r.get("n_funcs", 0) for r in results)
        tot   = sum(r["total"]          for r in results)
        tp_all = sum(r.get("total_possible", r["total"]) for r in results)
        ex    = sum(r["exact_correct"]  for r in results)
        ba    = sum(r["base_correct"]   for r in results)
        tsim_weight = sum(r.get("typesim_total_vars", 0) or 0 for r in results)
        tsim_overall = (
            sum((r.get("typesim_overall") or 0) * (r.get("typesim_total_vars", 0) or 0) for r in results) / tsim_weight
            if has_typesim and tsim_weight else None
        )
        tsim_present_weight = sum(
            max((r.get("typesim_total_vars", 0) or 0) - (r.get("typesim_missing_vars", 0) or 0), 0)
            for r in results
        )
        tsim_wo_missing = (
            sum(
                (r.get("typesim_wo_missing") or 0)
                * max((r.get("typesim_total_vars", 0) or 0) - (r.get("typesim_missing_vars", 0) or 0), 0)
                for r in results
            ) / tsim_present_weight
            if has_typesim and tsim_present_weight else None
        )
        wrong_weight = sum(r.get("typesim_wrong_matched", 0) or 0 for r in results)
        wrong_present_weight = sum(
            max((r.get("typesim_wrong_matched", 0) or 0) - (r.get("typesim_wrong_missing", 0) or 0), 0)
            for r in results
        )
        wrong_tsim = (
            sum((r.get("typesim_wrong_overall") or 0) * (r.get("typesim_wrong_matched", 0) or 0) for r in results) / wrong_weight
            if has_wrong_typesim and wrong_weight else None
        )
        wrong_tsim_wo_missing = (
            sum(
                (r.get("typesim_wrong_wo_missing") or 0)
                * max((r.get("typesim_wrong_matched", 0) or 0) - (r.get("typesim_wrong_missing", 0) or 0), 0)
                for r in results
            ) / wrong_present_weight
            if has_wrong_typesim and wrong_present_weight else None
        )
        final_tsim = (
            (ex + sum(r.get("typesim_wrong_score_sum", 0) or 0 for r in results)) / tot
            if has_wrong_typesim and tot else None
        )
        final_tsim_wo_missing = (
            (ex + sum(r.get("typesim_wrong_present_score_sum", 0) or 0 for r in results)) / tot
            if has_wrong_typesim and tot else None
        )
        tsim_cols = ""
        if has_typesim:
            tsim_cols += (
                f"  {_pct_opt(tsim_overall):>8}"
                f"  {_pct_opt(tsim_wo_missing):>8}"
            )
        if has_wrong_typesim:
            tsim_cols += (
                f"  {wrong_weight:>8}"
                f"  {_pct_opt(wrong_tsim):>8}"
                f"  {_pct_opt(wrong_tsim_wo_missing):>8}"
                f"  {_pct_opt(final_tsim):>8}"
                f"  {_pct_opt(final_tsim_wo_missing):>8}"
            )
        if precision_mode:
            print(
                f"{'OVERALL':<35} {n_f:>6} {tot:>4}/{tp_all:<5}"
                f"  {_pct(tot/tp_all if tp_all else 0):>6}  {_pct(ex/tot):>8}  {_pct(ba/tot):>8}"
                f"  {_pct(ex/tp_all if tp_all else 0):>8}  {_pct(ba/tp_all if tp_all else 0):>8}"
                f"{tsim_cols}"
            )
        else:
            print(
                f"{'OVERALL':<35} {n_f:>6} {tot:>6}"
                f"  {_pct(ex/tot):>8}  {_pct(ba/tot):>8}"
                f"{tsim_cols}"
            )
    print(f"{'='*w}")


def save_csv(mode: str, results: list[dict], split_label: str) -> Path:
    out = OUTPUT_DIR / f"eval_{mode}_{split_label}.csv"
    has_typesim = any("typesim_overall" in r for r in results)
    has_wrong_typesim = any("typesim_wrong_overall" in r for r in results)
    header = "project,n_funcs,total,total_possible,coverage,exact_correct,base_correct,exact_acc,base_acc,exact_precision,base_precision,exact_recall,base_recall"
    if has_typesim:
        header += ",typesim_total_vars,typesim_missing_vars,typesim_overall,typesim_wo_missing,typesim_missing_ratio,typesim_exact_overall,typesim_exact_wo_missing,typesim_repo_a_consistency,typesim_repo_b_consistency"
    if has_wrong_typesim:
        header += ",typesim_wrong_total,typesim_wrong_matched,typesim_wrong_unmatched,typesim_wrong_missing,typesim_wrong_score_sum,typesim_wrong_present_score_sum,typesim_wrong_overall,typesim_wrong_wo_missing,typesim_final_score,typesim_final_score_wo_missing"
    lines = [header]
    for r in results:
        tp = r.get("total_possible", r["total"])
        row = (
            f"{r['project']},{r.get('n_funcs', '')},"
            f"{r['total']},{tp},{r.get('coverage', 1.0)},"
            f"{r['exact_correct']},{r['base_correct']},{r['exact_acc']},{r['base_acc']},"
            f"{r.get('exact_precision', r['exact_acc'])},{r.get('base_precision', r['base_acc'])},"
            f"{r.get('exact_recall', r['exact_acc'])},{r.get('base_recall', r['base_acc'])}"
        )
        if has_typesim:
            row += (
                f",{r.get('typesim_total_vars', '')},{r.get('typesim_missing_vars', '')},"
                f"{r.get('typesim_overall', '')},{r.get('typesim_wo_missing', '')},"
                f"{r.get('typesim_missing_ratio', '')},{r.get('typesim_exact_overall', '')},"
                f"{r.get('typesim_exact_wo_missing', '')},{r.get('typesim_repo_a_consistency', '')},"
                f"{r.get('typesim_repo_b_consistency', '')}"
            )
        if has_wrong_typesim:
            row += (
                f",{r.get('typesim_wrong_total', '')},{r.get('typesim_wrong_matched', '')},"
                f"{r.get('typesim_wrong_unmatched', '')},{r.get('typesim_wrong_missing', '')},"
                f"{r.get('typesim_wrong_score_sum', '')},{r.get('typesim_wrong_present_score_sum', '')},"
                f"{r.get('typesim_wrong_overall', '')},{r.get('typesim_wrong_wo_missing', '')},"
                f"{r.get('typesim_final_score', '')},{r.get('typesim_final_score_wo_missing', '')}"
            )
        lines.append(row)
    out.write_text("\n".join(lines) + "\n")
    return out


def save_wrong_json(mode: str, results: list[dict], split_label: str) -> Path:
    """틀린 항목을 project별로 묶어 JSON으로 저장."""
    out = OUTPUT_DIR / f"eval_{mode}_{split_label}_wrong.json"
    payload = {
        r["project"]: r.get("wrong", [])
        for r in results
        if r.get("wrong")
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global OUTPUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory for evaluation CSV and wrong-slot JSON")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--mode",
        help=(
            "평가할 processed dir의 suffix (processed_typybench_{mode}). "
            "'all'이면 PROJECT_ROOT/HOME에서 자동 탐색한 모든 dir 평가."
        ),
    )
    mode_group.add_argument(
        "--work-dir",
        metavar="DIR",
        help="직접 work_root 경로 지정 (--mode 대신 사용)",
    )
    parser.add_argument(
        "--split", default="all",
        choices=["all", "train", "dev", "test1", "test2"],
        help="Which split to evaluate (default: all)",
    )
    parser.add_argument(
        "--no-parallel", action="store_true",
        help="Disable multiprocessing",
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Skip CSV output",
    )
    parser.add_argument(
        "--until", default=None,
        help="Evaluate repos sorted by size (smallest first) up to and including this repo name",
    )
    parser.add_argument(
        "--projects", nargs="+", default=None, metavar="REPO",
        help="Only evaluate the given project name(s), e.g. --projects black flake8",
    )
    parser.add_argument(
        "--precision-only", action="store_true",
        help="추론된 annotation만 평가 (precision 모드). repo_stripped 기준으로 새로 추가된 것만 체크.",
    )
    parser.add_argument(
        "--strip-suffix", default="stripped",
        help="stripped 기준 디렉토리: repo_{suffix} (기본: stripped)",
    )
    parser.add_argument(
        "--sample-manifest", default=None,
        help="평가 파일을 manifest selected_files로 제한. 'auto'면 repo_{strip_suffix}_manifest.json 사용",
    )
    parser.add_argument(
        "--typesim", action="store_true",
        help="공식 TypyBench TypeSim/TypySim 점수를 함께 계산",
    )
    parser.add_argument(
        "--typesim-wrong-only", action="store_true",
        help="exact 평가에서 틀린 슬롯만 TypeSim으로 평균내어 보정 점수를 계산",
    )
    parser.add_argument(
        "--typesim-only-output", action="store_true",
        help="테이블에는 TypeSim 관련 컬럼만 출력",
    )
    parser.add_argument(
        "--typesim-root", type=Path, default=DEFAULT_TYPESIM_ROOT,
        help=f"공식 typybench clone 경로 (기본: {DEFAULT_TYPESIM_ROOT})",
    )
    args = parser.parse_args()
    OUTPUT_DIR = args.output_dir.expanduser().resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # load project list
    splits: dict[str, list[str]] = json.loads(SPLIT_FILE.read_text())
    if args.split == "all":
        projects = [p for ps in splits.values() for p in ps]
    else:
        projects = splits[args.split]
    if args.projects:
        requested = set(args.projects)
        projects = [p for p in projects if p in requested]
        missing = sorted(requested - set(projects))
        if missing:
            print(f"[warn] requested project(s) not in split '{args.split}': {', '.join(missing)}")

    # --work-dir: 단일 디렉토리 직접 평가
    if args.work_dir:
        work_root = Path(args.work_dir).expanduser().resolve()
        mode_label = work_root.name
        modes_roots = [(mode_label, work_root)]
    elif args.mode == "all":
        discovered = _discover_modes()
        modes_roots = [(m, _resolve_work_root(m)) for m in discovered]
        if not modes_roots:
            print("[error] processed_typybench_* 디렉토리를 찾을 수 없습니다.")
            return
    else:
        modes_roots = [(args.mode, _resolve_work_root(args.mode))]

    all_results: dict[str, list[dict]] = {}

    for mode, work_root in modes_roots:
        if not work_root.exists():
            print(f"[skip] {work_root} does not exist")
            continue

        # only evaluate projects that exist in work_root
        available = [p for p in projects if (work_root / p).exists()]
        if not available:
            print(f"[skip] no matching projects in {work_root}")
            continue

        if args.until is not None:
            if args.until not in available:
                print(f"[error] --until repo '{args.until}' not found in available projects")
                continue

            def count_py_lines(p: str) -> int:
                total = 0
                for f in (DATA_ROOT / p / "repo_without_types").rglob("*.py"):
                    if any(part in f.parts for part in EXCLUDE_DIRS):
                        continue
                    try:
                        total += sum(1 for _ in f.open(encoding="utf-8", errors="ignore"))
                    except OSError:
                        pass
                return total

            available = sorted(available, key=count_py_lines)
            until_idx = available.index(args.until)
            available = available[: until_idx + 1]
            print(f"[{mode}] evaluating {len(available)} project(s) up to '{args.until}' (sorted by line count)...")
            for p in available:
                print(f"  {p} ({count_py_lines(p)} lines)")
        else:
            print(f"[{mode}] {work_root}")
            print(f"[{mode}] evaluating {len(available)} project(s)...")

        strip_suffix = args.strip_suffix if args.precision_only else None
        sample_manifest = args.sample_manifest
        if sample_manifest == "auto":
            if not strip_suffix:
                print(f"[{mode}] [warn] --sample-manifest auto ignored without --precision-only")
                sample_manifest = None
            else:
                sample_manifest = f"repo_{strip_suffix}_manifest.json"
        if strip_suffix:
            print(f"[{mode}] precision mode (repo_{strip_suffix})")
        if sample_manifest:
            print(f"[{mode}] sample manifest: {sample_manifest}")
        results = run_evaluation(
            mode, available, parallel=not args.no_parallel,
            strip_suffix=strip_suffix, work_root=work_root,
            use_typesim=args.typesim,
            use_typesim_wrong_only=args.typesim_wrong_only,
            typesim_root=args.typesim_root.expanduser().resolve(),
            sample_manifest=sample_manifest,
        )
        all_results[mode] = results

        split_label = args.split if args.until is None else f"{args.split}_until_{args.until}"
        print_table(mode, results, split_label, typesim_only_output=args.typesim_only_output)

        if not args.no_csv:
            csv_path = save_csv(mode, results, split_label)
            print(f"  CSV  → {csv_path}")
            json_path = save_wrong_json(mode, results, split_label)
            print(f"  JSON → {json_path}")

    if len(all_results) > 1:
        print_comparison_table(all_results, split_label)


if __name__ == "__main__":
    main()
