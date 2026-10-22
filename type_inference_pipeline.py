"""
LLM 기반 타입추론 파이프라인.

- BackwardInferenceEngine: 두 방향의 backward inference
    (1) infer_from_callees: func 안에서 호출하는 annotated callee로부터 func의 파라미터 추론
    (2) infer_from_callsites: func의 모든 call site를 보고 func의 파라미터 추론 (cross-file 포함)
- TypeInferencePipeline: 어떤 함수를 LLM에 넘길지 선택 (cascade score 기반)
"""

from typing import Sequence
from libcst._nodes.statement import SimpleStatementLine
from libcst._nodes.statement import If
from libcst._nodes.statement import BaseStatement
from libcst._nodes.statement import BaseSmallStatement
from libcst._nodes.statement import BaseCompoundStatement
from libcst._nodes.expression import BaseExpression
from libcst._nodes.expression import BaseElement
from libcst._nodes.expression import BaseAssignTargetExpression
import ast
import multiprocessing
import re
import libcst as cst
from dataclasses import dataclass, field
from typing import Callable, Iterator

from usage_analysis import (
    FunctionSignature,
    ModuleAnalysis,
    ProjectPath,
    PythonFunction,
    PythonClass,
    PythonProject,
    PythonVariable,
    UsageAnalysis,
    get_decorator_name,
    split_import_path,
    to_abs_import_path,
)

# ---------------------------------------------------------------------------
# Multiprocessing (fork CoW 패턴)
# ---------------------------------------------------------------------------
# Pool 생성 전에 _g_backward를 세팅해두면 fork된 worker들이 pickle 없이 공유함

_g_backward: "BackwardInferenceEngine | None" = None
# fork worker 내부에서 True로 설정 — jedi 함수가 cache miss 시 None 반환 (deadlock 방지)
_g_worker_mode: bool = False


def _infer_worker(
    path: "ProjectPath",
) -> "tuple[ProjectPath, list[BackwardInferenceResult]]":
    """fork worker: _g_backward를 통해 부모 메모리 접근."""
    global _g_worker_mode
    _g_worker_mode = True  # jedi 직접 호출 차단 (fork deadlock 방지)
    import os, time as _time
    t0 = _time.time()
    func = _g_backward.ua.path2elem.get(path)
    if not isinstance(func, PythonFunction):
        return path, []
    result = _g_backward.infer(func)
    elapsed = _time.time() - t0
    if elapsed > 2.0:
        print(f"    [worker {os.getpid()}] slow ({elapsed:.1f}s): {path}", flush=True)
    return path, result


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

_EMPTY_MODULE = cst.Module([])


def _annot_to_str(annot: cst.Annotation) -> str:
    return _EMPTY_MODULE.code_for_node(annot.annotation)


def _has_invalid_type_text(type_str: str) -> bool:
    return "\x00" in type_str or any(
        ord(ch) < 32 and ch not in {"\t", "\n", "\r"}
        for ch in type_str
    )


_SELF_TYPE_PARTS = {"Self", "typing.Self", "typing_extensions.Self"}


def _clean_type_parts(parts: list[str]) -> list[str]:
    cleaned: list[str] = []
    for part in parts:
        part = part.strip()
        if not part or _has_invalid_type_text(part):
            continue
        if _strip_type_quotes(part) in _SELF_TYPE_PARTS:
            continue
        cleaned.append(part)
    return cleaned


def _strip_self_union_members(type_str: str) -> str | None:
    parts = [
        p for p in _split_union_like(type_str)
        if _strip_type_quotes(p).strip() not in _SELF_TYPE_PARTS
    ]
    if not parts:
        return None
    return " | ".join(parts)


def _replace_self_type_with_class(type_str: str, class_name: str) -> str:
    parts = _split_union_like(type_str)
    replaced = [
        class_name if _strip_type_quotes(p).strip() in _SELF_TYPE_PARTS else p
        for p in parts
    ]
    return " | ".join(dict.fromkeys(replaced))


def _literal_type(expr: cst.BaseExpression) -> str | None:
    """CST 리터럴 / 단순 생성자 호출에서 타입 문자열 추론.

    annotation이 없는 self.attr = <expr> 패턴에서 사용한다.
    원소 타입 없이 bare 컨테이너만 반환하므로, 반환 타입 추론보단
    attr 존재 확인 / 파라미터 타입 추론 등 더 느슨한 용도에 적합하다.
    """
    if isinstance(expr, cst.List):
        return "list"
    if isinstance(expr, cst.Dict):
        return "dict"
    if isinstance(expr, cst.Set):
        return "set"
    if isinstance(expr, cst.Tuple):
        return "tuple"
    if isinstance(expr, (cst.SimpleString, cst.FormattedString, cst.ConcatenatedString)):
        return "str"
    if isinstance(expr, cst.Integer):
        return "int"
    if isinstance(expr, cst.Float):
        return "float"
    if isinstance(expr, cst.Name):
        if expr.value in ("True", "False"):
            return "bool"
        if expr.value == "None":
            return "None"
    if isinstance(expr, cst.Call) and isinstance(expr.func, cst.Name):
        name = expr.func.value
        _BUILTINS = {"set": "set", "dict": "dict", "list": "list",
                     "tuple": "tuple", "str": "str", "int": "int",
                     "float": "float", "bool": "bool"}
        if name in _BUILTINS:
            return _BUILTINS[name]
        if name and name[0].isupper():
            return name  # 생성자 호출: Visitor() → "Visitor"
    return None


def _is_stub_smalls(smalls: Sequence[BaseSmallStatement]) -> bool:
    """pass/ellipsis/docstring/raise NotImplementedError 로만 이뤄진 small statement 시퀀스인지 확인."""
    for small in smalls:
        if isinstance(small, cst.Pass):
            continue
        elif isinstance(small, cst.Expr):
            val = small.value
            if isinstance(val, cst.Ellipsis):
                continue
            elif isinstance(val, (cst.SimpleString, cst.FormattedString, cst.ConcatenatedString)):
                continue  # docstring
            else:
                return False
        elif isinstance(small, cst.Raise):
            exc = small.exc
            if exc is None:
                return False
            name = exc.func.value if isinstance(exc, cst.Call) and isinstance(exc.func, cst.Name) else (
                exc.value if isinstance(exc, cst.Name) else ""
            )
            if name in ("NotImplementedError", "NotImplemented"):
                continue
            return False
        else:
            return False
    return True


def _is_dataclass(elem: object) -> bool:
    """PythonClass가 @dataclass 데코레이터를 가지는지 확인."""
    from usage_analysis import PythonClass
    if not isinstance(elem, PythonClass):
        return False
    return _classdef_is_dataclass(elem.tree)


def _classdef_is_dataclass(classdef: cst.ClassDef) -> bool:
    """CST ClassDef 노드에 @dataclass 데코레이터가 있는지 확인."""
    for dec in classdef.decorators:
        d = dec.decorator
        name = (d.value if isinstance(d, cst.Name)
                else (d.attr.value if isinstance(d, cst.Attribute) and isinstance(d.attr, cst.Name)
                      else ""))
        if name == "dataclass":
            return True
    return False


def _is_stub_body(func: PythonFunction) -> bool:
    """True if the function is a stub: @abstractmethod, or body is only pass/ellipsis/docstring/raise NotImplementedError."""
    for dec in func.tree.decorators:
        if get_decorator_name(dec) == "abstractmethod":
            return True

    body = func.tree.body
    # def foo(): ...  →  SimpleStatementSuite (한 줄 바디)
    if isinstance(body, cst.SimpleStatementSuite):
        return _is_stub_smalls(body.body)
    if not isinstance(body, cst.IndentedBlock):
        return False

    for stmt in body.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            return False
        if not _is_stub_smalls(stmt.body):
            return False

    return True


# ---------------------------------------------------------------------------
# Type-string helpers
# ---------------------------------------------------------------------------

def _split_type_args(s: str) -> list[str]:
    """'str, list[int], float' → ['str', 'list[int]', 'float'] (bracket-aware)."""
    args, cur, depth = [], [], 0
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return [a for a in args if a]


def _split_generic_type(type_str: str) -> tuple[str, str] | None:
    """Return (head, args) for a top-level generic type, otherwise None."""
    s = type_str.strip()
    if not s.endswith("]"):
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch == "[":
            if depth == 0:
                head = s[:i].strip()
                if not head:
                    return None
                return head, s[i + 1:-1]
            depth += 1
        elif ch == "]":
            depth -= 1
    return None


# ---------------------------------------------------------------------------
# Feature flags (my_experiment_pipeline.py에서 실행 전에 세팅 가능)
# ---------------------------------------------------------------------------

#: isinstance union을 MRO 기반 LCA로 축약 (ast.Constant | ast.Delete → ast.AST)
USE_LCA_COLLAPSE: bool = True
_DEBUG_INFER: bool = False  # True로 설정하면 infer() 각 단계 타이밍 출력

# Sentinel stored in _vars when a variable is assigned but the type is unknown.
# This distinguishes "was never assigned" from "was assigned to something we can't resolve",
# so that if-branch merges don't let the pre-if value survive incorrectly.
# callsite 인자 타입으로 사용하기엔 너무 vague한 bare 컨테이너 타입들.
# list, dict 등 타입 인자 없는 리터럴([], {})에서 나오며 union을 오염시킴.
_BARE_CONTAINERS: frozenset[str] = frozenset({
    "list", "tuple", "set", "dict", "frozenset",
})

_STATIC_EXCLUDED_PARAM_NAMES: frozenset[str] = frozenset({"node", "leaf"})


def _is_static_excluded_param_name(name: str) -> bool:
    return name in _STATIC_EXCLUDED_PARAM_NAMES


_ASSIGNED_UNKNOWN: str = "\x00?"
_MODULE_DICT_SENTINEL: str = "__module_dict__:"  # module dict 타입 표현: "__module_dict__:m1|m2|..."
_FUNCTION_DICT_SENTINEL: str = "__function_dict__:"  # function dispatch dict: "module/path|..."

# 단순 subtype 관계 테이블: key가 value들의 subtype
_SUBTYPE_BASES: dict[str, list[str]] = {
    "list":      ["Sequence", "MutableSequence", "Iterable", "Collection", "Reversible"],
    "tuple":     ["Sequence", "Iterable", "Collection"],
    "str":       ["Sequence", "Iterable", "Collection"],
    "bytes":     ["Sequence", "Iterable", "Collection"],
    "bytearray": ["Sequence", "MutableSequence", "Iterable"],
    "dict":      ["Mapping", "MutableMapping", "Iterable"],
    "set":       ["AbstractSet", "MutableSet", "Iterable", "Collection"],
    "frozenset": ["AbstractSet", "Iterable", "Collection"],
    "NormalizedName": ["str"],
    "packaging.utils.NormalizedName": ["str"],
}


def _collapse_exception_union(parts: list[str]) -> str | None:
    """Collapse sibling exception unions to Exception.

    This catches cases like SyntaxError | tokenize.TokenError where both are
    concrete Exception subclasses but neither member is literally Exception.
    """
    if len(parts) < 2:
        return None
    classes: list[type] = []
    for part in parts:
        if "[" in part or " | " in part:
            return None
        cls = _resolve_class(part)
        if cls is None or not isinstance(cls, type):
            return None
        if cls is BaseException or not issubclass(cls, Exception):
            return None
        classes.append(cls)
    if not classes:
        return None
    if any(cls is not Exception for cls in classes):
        return "Exception"
    return None


_CLICK_PARAMETER_TYPES: frozenset[str] = frozenset({
    "typer.core.TyperArgument",
    "typer.core.TyperOption",
    "click.Argument",
    "click.core.Argument",
    "click.Option",
    "click.core.Option",
    "click.Parameter",
    "click.core.Parameter",
})


def _collapse_click_parameter_union(parts: list[str]) -> str | None:
    """Collapse Typer/click argument-option sibling unions to click.Parameter."""
    if len(parts) < 2:
        return None
    normalized: list[str] = []
    for part in parts:
        if "[" in part or " | " in part:
            return None
        normalized.append(part.removeprefix("typing.").removeprefix("builtins."))
    if not all(part in _CLICK_PARAMETER_TYPES for part in normalized):
        return None
    distinct = {part.rsplit(".", 1)[-1] for part in normalized}
    if distinct <= {"Parameter"}:
        return None
    return "click.Parameter"


def _simplify_union(union_str: str) -> str:
    """union 내에서 subtype 관계로 제거 가능한 멤버를 정리.

    예) list[str] | Sequence[str] → Sequence[str]
    int | float는 float로 축약한다. nested generic 내부도 재귀적으로 정리한다.
    """
    s = union_str.strip()

    def _parse(t: str) -> tuple[str, str | None]:
        generic = _split_generic_type(t)
        return generic if generic is not None else (t, None)

    union_match = re.match(r'^(?:typing\.)?Union\[(.+)\]$', s)
    if union_match:
        parts = [p.strip() for p in _split_type_args(union_match.group(1))]
    else:
        parts = _split_union(s)

    if len(parts) <= 1:
        generic = _split_generic_type(s)
        if generic is None:
            return union_str
        head, args = generic
        new_args = [_simplify_union(arg) for arg in _split_type_args(args)]
        rebuilt = f"{head}[{', '.join(new_args)}]"
        return rebuilt if rebuilt != s else union_str

    parts = list(dict.fromkeys(_simplify_union(p) for p in parts))
    if len(parts) <= 1:
        return parts[0] if parts else union_str

    exception_lca = _collapse_exception_union(parts)
    if exception_lca is not None:
        return exception_lca

    click_parameter_lca = _collapse_click_parameter_union(parts)
    if click_parameter_lca is not None:
        return click_parameter_lca

    # bytearray and bytes are not runtime subtypes of each other, but for
    # annotation purposes pyrefly/LLM often expands a single binary input into
    # bytearray | bytes.  Keep the more common bytes spelling when both appear.
    normalized_parts = {p.removeprefix("builtins.") for p in parts}
    bytes_like_remove: set[int] = set()
    if "bytes" in normalized_parts and "bytearray" in normalized_parts:
        bytes_like_remove = {
            i for i, p in enumerate(parts)
            if p.removeprefix("builtins.") == "bytearray"
        }
        parts = [p for i, p in enumerate(parts) if i not in bytes_like_remove]
        if len(parts) <= 1:
            return parts[0] if parts else union_str

    normalized_parts = {p.removeprefix("builtins.") for p in parts}
    if "float" in normalized_parts and "int" in normalized_parts:
        parts = [p for p in parts if p.removeprefix("builtins.") != "int"]
        if len(parts) <= 1:
            return parts[0] if parts else union_str

    parsed = [_parse(p) for p in parts]
    to_remove: set[int] = set()
    for i, (base_i, args_i) in enumerate(parsed):
        if i in to_remove:
            continue
        for j, (base_j, args_j) in enumerate(parsed):
            if i == j or j in to_remove:
                continue
            # args_i == "Never" (또는 모두 Never): bottom type → 어떤 supertype args에도 흡수됨
            args_i_is_never = args_i is not None and all(
                a.strip() == "Never" for a in args_i.split(",")
            )
            # 하드코딩 테이블: list ⊆ Sequence 등
            if base_j in _SUBTYPE_BASES.get(base_i, []) and (args_i == args_j or args_i_is_never):
                to_remove.add(i)
                break
            # MRO 기반: Path ⊆ PurePath 등 (generic 없는 타입에만 적용).
            # bool is a runtime subclass of int, but annotations commonly keep
            # bool | int distinct because they carry different API meaning.
            if (
                args_i is None
                and args_j is None
                and {base_i, base_j} != {"bool", "int"}
                and _is_subtype(base_i, base_j)
            ):
                to_remove.add(i)
                break

    result = [p for i, p in enumerate(parts) if i not in to_remove]
    return " | ".join(result) if result else union_str

# ---------------------------------------------------------------------------
# MRO 기반 공통 조상 (LCA) 탐색
# ---------------------------------------------------------------------------

# 이 타입들에 도달하면 LCA 탐색 중단 (너무 포괄적)
_LCA_CUTOFF_NAMES: frozenset[str] = frozenset({
    "object", "builtins.object",
    "type",   "builtins.type",
    "BaseException", "builtins.BaseException",
})
_lca_class_cache: dict[str, type | None] = {}


_BUILTIN_TYPES: dict[str, type] = {
    "int": int, "float": float, "complex": complex,
    "bool": bool, "str": str, "bytes": bytes, "bytearray": bytearray,
    "list": list, "tuple": tuple, "set": set, "frozenset": frozenset, "dict": dict,
    "type": type, "object": object,
    "memoryview": memoryview, "range": range, "slice": slice,
    "BaseException": BaseException, "Exception": Exception, "OSError": OSError,
    "RuntimeError": RuntimeError, "ValueError": ValueError, "TypeError": TypeError,
    "SyntaxError": SyntaxError, "AttributeError": AttributeError,
}


def _resolve_class(type_str: str) -> type | None:
    """'module.ClassName' 형태 문자열 → 실제 class 객체. 실패 시 None."""
    if type_str in _lca_class_cache:
        return _lca_class_cache[type_str]
    # builtin 타입 직접 조회 (importlib 불필요)
    if type_str in _BUILTIN_TYPES:
        result = _BUILTIN_TYPES[type_str]
        _lca_class_cache[type_str] = result
        return result
    if _g_worker_mode:
        return None  # fork worker에서 importlib 호출 금지 (import lock deadlock 방지)
    result: type | None = None
    # 점으로 분리해서 마지막 부분이 클래스명, 앞부분이 모듈
    parts = type_str.split(".")
    for i in range(len(parts) - 1, 0, -1):
        mod_name = ".".join(parts[:i])
        attr_path = parts[i:]
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            obj = mod
            for attr in attr_path:
                obj = getattr(obj, attr)
            if isinstance(obj, type):
                result = obj
                break
        except Exception:
            continue
    _lca_class_cache[type_str] = result
    return result


def _collapse_to_lca(type_strs: list[str]) -> str | None:
    """Union 멤버들의 LCA를 반환. object/Any에 닿거나 실패 시 None.

    예) ['ast.Constant', 'ast.TypeIgnore', 'ast.Delete'] → 'ast.AST'
        ['str', 'bytes'] → None  (LCA = object)
    """
    if len(type_strs) < 2:
        return None
    # 공통 모듈 접두어 빠른 체크 (ast.* 등 자주 쓰이는 패턴)
    # 제네릭 파라미터(list[int] 등) 포함이면 스킵
    if any("[" in t or " | " in t or "Union" in t for t in type_strs):
        return None
    classes = [_resolve_class(t) for t in type_strs]
    if any(c is None for c in classes):
        return None
    classes_: list[type] = classes  # type: ignore[assignment]
    mros = [list(c.__mro__) for c in classes_]
    # 첫 번째 타입의 MRO를 순서대로 탐색해 모든 타입이 공유하는 첫 조상 탐색
    for ancestor in mros[0]:
        fqn = f"{ancestor.__module__}.{ancestor.__qualname__}"
        short = ancestor.__qualname__
        if short in _LCA_CUTOFF_NAMES or fqn in _LCA_CUTOFF_NAMES:
            return None
        if all(ancestor in mro for mro in mros[1:]):
            # LCA가 입력 타입 중 하나와 동일하면 (이미 포함 관계) 가장 좁은 게 LCA
            # → 그 타입 하나가 다른 모든 타입의 부모: collapse 의미 있음
            mod = ancestor.__module__
            name = ancestor.__qualname__
            # Python 3.12+: pathlib._local 등 private submodule → public parent로 매핑
            if "._" in mod:
                public_mod = mod.split("._")[0]
                try:
                    import importlib as _il
                    _m = _il.import_module(public_mod)
                    _obj = _m
                    for _attr in name.split("."):
                        _obj = getattr(_obj, _attr)
                    if _obj is ancestor:
                        mod = public_mod
                except Exception:
                    pass
            return f"{mod}.{name}" if mod not in ("builtins", "__builtin__") else name
    return None


def _is_subtype(child: str, parent: str) -> bool:
    """child 타입이 parent 타입의 서브타입인지 MRO 기반으로 확인.

    제네릭 파라미터는 무시 (list[str]과 list[bytes]를 같은 list로 취급).
    예) _is_subtype('Path', 'PathLike') → True
        _is_subtype('list', 'Sequence') → True
        _is_subtype('str',  'int')      → False
    """
    if child == parent:
        return True
    child_bare  = child.split("[")[0].strip()
    parent_bare = parent.split("[")[0].strip()
    if child_bare == parent_bare:
        return True
    child_cls  = _resolve_class(child_bare)
    parent_cls = _resolve_class(parent_bare)
    if child_cls is None or parent_cls is None:
        return False
    return parent_cls in child_cls.__mro__


def _intersect_callee_constraints(constraint_sets: list[set[str]]) -> set[str]:
    """여러 callee 호출의 타입 제약을 서브타이핑 포함 교집합으로 좁힘.

    예) {int, str} ∩ {int, None} → {int}
        {list[str]} ∩ {Sequence[str]} → {list[str]}  (list ⊆ Sequence)
        {Unknown} ∩ {B} → {B}
    교집합이 공집합이면 빈 set 반환 → 해당 파라미터 추론 불가.
    """
    if not constraint_sets:
        return set()
    result = set(constraint_sets[0])
    for cs in constraint_sets[1:]:
        new_result: set[str] = set()
        result_has_unknown = "Unknown" in result
        cs_has_unknown = "Unknown" in cs
        result_concrete = {t for t in result if t != "Unknown"}
        cs_concrete = {t for t in cs if t != "Unknown"}

        for ta in result_concrete:
            for tb in cs_concrete:
                if ta == tb:
                    new_result.add(ta)
                elif _is_subtype(ta, tb):
                    new_result.add(ta)   # ta가 tb의 subtype → ta가 더 구체적
                elif _is_subtype(tb, ta):
                    new_result.add(tb)   # tb가 더 구체적

        # Unknown ∩ T = T. Unknown은 모르는 쪽이므로 상대 concrete를 살린다.
        if result_has_unknown:
            new_result.update(cs_concrete)
        if cs_has_unknown:
            new_result.update(result_concrete)
        if result_has_unknown and cs_has_unknown:
            new_result.add("Unknown")

        result = new_result
        if not result:
            break
    return result


def _remove_from_union(type_str: str, to_remove: str) -> str | None:
    """Union에서 특정 타입을 제거. 남은 것이 없으면 None.

    예) _remove_from_union('str | list', 'str') → 'list'
        _remove_from_union('str', 'str')         → None
    """
    parts = _split_union(type_str)
    remaining = [p for p in parts if p.strip() != to_remove.strip()]
    return " | ".join(remaining) if remaining else None


def _split_union(s: str) -> list[str]:
    """'X | Y | Z' → ['X', 'Y', 'Z'] (bracket-aware, | 기준 분리)."""
    parts, cur, depth = [], [], 0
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


def _single_after_strip_none(type_str: str) -> str | None:
    """Union에서 None을 제거했을 때 단일 타입이면 반환, 아니면 None.

    예) 'Sequence[str] | None' → 'Sequence[str]'
        'str | None'           → 'str'
        'str | bytes'          → None  (여전히 multi-type)
        'str'                  → 'str'
    """
    parts = _split_union(type_str)
    non_none = [p for p in parts if p.lower() != "none"]
    return non_none[0] if len(non_none) == 1 else None


def _isinstance_type_str(node: cst.BaseExpression) -> str | None:
    """isinstance의 두 번째 인자에서 타입 문자열 추출."""
    match node:
        case cst.Name(value=name):
            return name
        case cst.Attribute():
            return _EMPTY_MODULE.code_for_node(node)
        case cst.Tuple(elements=elems):
            parts = []
            for el in elems:
                inner = el.value if hasattr(el, "value") else el
                t = _isinstance_type_str(inner)
                if t:
                    parts.append(t)
            return " | ".join(parts) if parts else None
    return None


# ---------------------------------------------------------------------------
# External callee type lookup (via jedi)
# ---------------------------------------------------------------------------

def _cst_attr_chain(node: cst.BaseExpression) -> str | None:
    """CST Attribute/Name 노드에서 'a.b.c' 문자열 추출."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, cst.Attribute):
        parts.append(cur.attr.value)
        cur = cur.value
    if isinstance(cur, cst.Name):
        parts.append(cur.value)
        return ".".join(reversed(parts))
    return None


def _expr_literal_type(node: cst.BaseExpression) -> str | None:
    """literal expression → 타입 문자열. non-literal이면 None."""
    match node:
        case cst.Integer():   return "int"
        case cst.Float():     return "float"
        case cst.SimpleString(value=v):
            return "bytes" if v[:2].lower() in ("b'", 'b"') else "str"
        case cst.FormattedString() | cst.ConcatenatedString():
            return "str"
        case cst.Name(value="True") | cst.Name(value="False"):
            return "bool"
        case cst.Name(value="None"):  return "None"
        case cst.List(elements=[]):    return "list[Never]"   # 빈 리터럴 → bottom type
        case cst.List():               return "list"
        case cst.Dict(elements=[]):    return "dict[Never, Never]"
        case cst.Dict():               return "dict"
        case cst.Tuple(elements=[]):   return "tuple[Never, ...]"
        case cst.Tuple():              return "tuple"
        case cst.Set(elements=[]):     return "set[Never]"
        case cst.Set():                return "set"
    return None


_TYPESHED_ALIASES: dict[str, str] = {
    # typeshed broad path aliases → expand to constituent union so they become hint_only
    "AnyPath":   "str | bytes | PathLike[str] | PathLike[bytes]",
    "StrPath":   "str | PathLike[str]",
    "BytesPath": "bytes | PathLike[bytes]",
}

# typeshed 내부 타입 alias: 이름이 _로 시작하지 않아도 사용자 코드에서 직접 import 불가능.
# 타입 문자열에 이 이름 중 하나라도 포함되면 추론에서 제외한다.
_TYPESHED_INTERNAL_TYPES: frozenset[str] = frozenset({
    "FileDescriptorOrPath",
    "FileDescriptor",
    "GenericPath",
    "StrOrBytesPath",
    "ReadableBuffer",
    "WriteableBuffer",
    "ReadOnlyBuffer",
    "ExcInfo",
    "OptExcInfo",
    "OpenBinaryMode",
    "OpenTextMode",
    "SupportsRead",
    "SupportsWrite",
    "SupportsReadline",
    "SupportsSend",
    "SupportsRecv",
    "HasFileno",
    "AnyStr_co",
    "AnyStr_contra",
    "structseq",
    "DataclassInstance",  # dataclasses 모듈 내부 Protocol — 사용자 코드에서 import 불가
})

# ---------------------------------------------------------------------------
# Type heuristics: internal / implementation-detail types → public API types
# Applied in _convert_old_style_type after alias expansion.
# Add new entries here when jedi returns a CPython-internal type that has a
# clean public equivalent.
# ---------------------------------------------------------------------------
# (func_name, param_name) → 하드코딩 타입. 다른 추론이 실패했을 때만 fallback으로 사용.
_FUNC_PARAM_HEURISTICS: dict[tuple[str, str], str] = {
    ("main", "argv"): "Sequence[str] | None",
}

_TYPE_HEURISTICS: dict[str, str] = {
    # _io internals → typing equivalents
    "_io.BufferedRandom":    "typing.IO[bytes]",
    "_io.BufferedReader":    "typing.IO[bytes]",
    "_io.BufferedWriter":    "typing.IO[bytes]",
    "_io.FileIO":            "typing.IO[bytes]",
    "_io.TextIOWrapper":     "typing.IO[str]",
    "_io.StringIO":          "typing.IO[str]",
    "_io.BytesIO":           "typing.IO[bytes]",
    "TextIO":                "typing.IO[str]",
    "typing.TextIO":         "typing.IO[str]",
    "io.TextIOBase":         "typing.IO[str]",
    "_io.TextIOBase":        "typing.IO[str]",
}

def _convert_old_style_type(s: str) -> str:
    """
    jedi가 반환하는 구형 타입 표기를 Python 3.10+ 스타일로 변환.
    Optional[X] → X | None,  Union[X,Y] → X | Y,  Text → str,
    List/Dict/Tuple → list/dict/tuple
    알려진 typeshed alias(AnyPath 등)는 구성 union으로 펼쳐서 hint_only가 되도록 함.
    _로 시작하는 private typeshed alias(e.g. _FdOrAnyPath)는 사용자 코드에서
    import 불가능하므로 빈 문자열을 반환해 추론에서 제외.
    """
    s = s.strip()
    if s in _TYPESHED_ALIASES:
        return _TYPESHED_ALIASES[s]
    if s in _TYPE_HEURISTICS:
        return _TYPE_HEURISTICS[s]
    # private typeshed alias: 사용자 코드에서 참조 불가 → 추론 제외
    if re.match(r'^_[A-Za-z]', s):
        return ""
    # 이름이 _로 시작하지 않아도 import 불가능한 typeshed 내부 타입 → 추론 제외
    if any(t in s for t in _TYPESHED_INTERNAL_TYPES):
        return ""
    s = re.sub(r'\bText\b', 'str', s)
    m = re.match(r'^Optional\[(.+)\]$', s)
    if m:
        inner = _convert_old_style_type(m.group(1))
        return (inner + " | None") if inner else ""
    m = re.match(r'^Union\[(.+)\]$', s)
    if m:
        parts = _split_type_args(m.group(1))
        converted = [p for p in (_convert_old_style_type(p) for p in parts) if p]
        return " | ".join(converted) if converted else ""
    m = re.match(r'^(\w+)\[(.+)\]$', s)
    if m:
        outer, inner_str = m.group(1), m.group(2)
        outer = {"List": "list", "Dict": "dict", "Tuple": "tuple",
                 "Set": "set", "FrozenSet": "frozenset"}.get(outer, outer)
        inner_converted = ", ".join(_convert_old_style_type(p) for p in _split_type_args(inner_str))
        return f"{outer}[{inner_converted}]"
    return s


# fork된 worker에서 jedi를 직접 호출하면 deadlock 가능성이 있으므로
# apply_backward_inference에서 fork 전에 main process가 미리 채워둔다.
_jedi_cache: dict[tuple[str, int, int], dict[str, str] | None] = {}
_jedi_attr_cache: dict[tuple[str, str], str | None] = {}

# 잘 알려진 모듈 속성의 heuristic 타입 테이블 (jedi 없이 즉시 반환)
# (module_name, func_name) → return type
_KNOWN_MODULE_CALLS: dict[tuple[str, str], str] = {
    ("tempfile", "mkdtemp"):       "str",
    ("tempfile", "mkstemp"):       "tuple[int, str]",
    ("tempfile", "gettempdir"):    "str",
    ("os", "getcwd"):              "str",
    ("os", "getenv"):              "str | None",
    ("os.path", "join"):           "str",
    ("os.path", "abspath"):        "str",
    ("os.path", "dirname"):        "str",
    ("os.path", "basename"):       "str",
    ("os.path", "normpath"):       "str",
    ("os.path", "realpath"):       "str",
    ("os.path", "expanduser"):     "str",
    ("os.path", "expandvars"):     "str",
    ("os.path", "splitext"):       "tuple[str, str]",
    ("os.path", "split"):          "tuple[str, str]",
    ("os.path", "relpath"):        "str",
    ("os.path", "commonpath"):     "str",
    ("shutil", "which"):           "str | None",
    ("shutil", "copy"):            "str",
    ("shutil", "copy2"):           "str",
    ("shutil", "copytree"):        "str",
    ("uuid", "uuid4"):             "uuid.UUID",
    ("ast", "parse"):              "ast.AST",
    ("typing", "get_args"):        "tuple[Any, ...]",
    ("typing_extensions", "get_args"): "tuple[Any, ...]",
}

_KNOWN_MODULE_ATTRS: dict[tuple[str, str], str] = {
    ("sys", "argv"):        "list[str]",
    ("sys", "path"):        "list[str]",
    ("sys", "stdin"):       "typing.IO[str]",
    ("sys", "stdout"):      "typing.IO[str]",
    ("sys", "stderr"):      "typing.IO[str]",
    ("sys", "version"):     "str",
    ("sys", "platform"):    "str",
    ("os", "environ"):      "dict[str, str]",
    ("os", "sep"):          "str",
    ("os", "linesep"):      "str",
    ("os", "curdir"):       "str",
    ("os", "pardir"):       "str",
}


def _jedi_infer_attr(obj_code: str, attr_name: str) -> str | None:
    """jedi.Script.infer()로 attribute expression의 타입을 추론.

    예) obj_code='sys', attr_name='argv' → 'list[str]'
    단순 소문자 식별자면 import를 자동 추가해 typeshed에서 조회한다.
    """
    key = (obj_code, attr_name)
    if key in _jedi_attr_cache:
        return _jedi_attr_cache[key]
    if _g_worker_mode:
        return None  # fork worker에서 jedi 직접 호출 금지 (deadlock 방지)
    result = None
    try:
        import jedi  # optional dependency
        if re.match(r'^[a-z_]\w*(\.[a-z_]\w*)*$', obj_code):
            top = obj_code.split(".")[0]
            src = f"import {top}\n{obj_code}.{attr_name}"
        else:
            src = f"{obj_code}.{attr_name}"
        line = src.count("\n") + 1
        col = len(src.rsplit("\n", 1)[-1])
        names = jedi.Script(src).infer(line, col)
        for name in names:
            hint: str | None = None
            if hasattr(name, "get_type_hint"):
                try:
                    hint = name.get_type_hint() or None
                except Exception:
                    pass
            if not hint:
                m = re.match(r'(?:attribute \w+):\s*(.+)', name.description)
                if m:
                    hint = m.group(1).strip()
            if hint:
                result = _convert_old_style_type(hint)
                break
    except Exception:
        pass
    _jedi_attr_cache[key] = result
    return result


def _jedi_get_params(src: str, line: int, col: int, n_args: int = 0) -> dict[str, str] | None:
    """jedi.Script.get_signatures()로 파라미터 타입 맵을 반환. 실패 시 None.

    n_args: 실제 호출 인자 수. 인자 수에 가장 가까운 overload를 선택한다.
    결과는 _jedi_cache에 저장되어 fork된 worker가 재호출 없이 읽을 수 있다.
    """
    key = (src, line, col, n_args)
    if key in _jedi_cache:
        return _jedi_cache[key]
    if _g_worker_mode:
        return None  # fork worker에서 jedi 직접 호출 금지 (deadlock 방지)
    result: dict[str, str] | None = None
    try:
        import jedi  # optional dependency
        import threading
        _sig_result: list = [None]
        def _run_sigs() -> None:
            try:
                _sig_result[0] = jedi.Script(src).get_signatures(line, col)
            except Exception:
                pass
        _t = threading.Thread(target=_run_sigs, daemon=True)
        _t.start()
        _t.join(timeout=3.0)
        if _sig_result[0] is None:
            _jedi_cache[key] = None
            return None
        sigs = _sig_result[0]
        if sigs:
            def _parse_sig(sig) -> dict[str, str | None]:
                found: dict[str, str | None] = {}
                for param in sig.params:
                    m = re.match(r'param (\w+):\s*(.+?)(?:=.*)?$', param.description)
                    if m:
                        pname = m.group(1)
                        ptype = _convert_old_style_type(m.group(2).strip())
                        # None preserves positional slot even when type is filtered
                        found[pname] = ptype or None
                    else:
                        # No type annotation — still record to preserve positional order
                        m2 = re.match(r'param (\w+)', param.description)
                        if m2:
                            found[m2.group(1)] = None
                return found

            if len(sigs) == 1:
                parsed = _parse_sig(sigs[0])
            else:
                if n_args > 0:
                    positional_sigs = []
                    for sig in sigs:
                        sig_text = str(sig)
                        after_paren = sig_text.split("(", 1)[1].lstrip() if "(" in sig_text else ""
                        if not after_paren.startswith("*,"):
                            positional_sigs.append(sig)
                    if positional_sigs:
                        sigs = positional_sigs
                # overload가 여러 개: 첫 번째 overload의 파라미터 순서를 canonical로 사용.
                # 모든 overload에서 타입이 동일한 파라미터만 타입을 기록하고,
                # 타입이 다른(ambiguous) 파라미터는 None으로 순서만 유지.
                # → positional index 매핑이 밀리는 버그 방지.
                all_parsed = [_parse_sig(s) for s in sigs]
                # 첫 번째 overload 순서 기준, 나머지 overload에만 있는 키는 뒤에 추가
                seen: set[str] = set()
                ordered_keys: list[str] = []
                for d in all_parsed:
                    for k in d:
                        if k not in seen:
                            ordered_keys.append(k)
                            seen.add(k)
                parsed: dict[str, str | None] = {}
                for k in ordered_keys:
                    present = [d[k] for d in all_parsed if k in d]
                    if present and all(t == present[0] for t in present):
                        parsed[k] = present[0]
                    else:
                        parsed[k] = None  # ambiguous: 순서 자리만 차지

            result = parsed if any(v is not None for v in parsed.values()) else None
    except Exception:
        pass
    _jedi_cache[key] = result
    return result


_jedi_return_cache: dict[str, str | None] = {}


_jedi_signature_return_cache: dict[str, str | None] = {}


def _jedi_signature_call_return(call_chain: str) -> str | None:
    """Read a callable return annotation from Jedi signatures when infer() erases aliases."""
    if call_chain in _jedi_signature_return_cache:
        return _jedi_signature_return_cache[call_chain]
    if _g_worker_mode:
        return None
    result: str | None = None
    try:
        import jedi
        import threading
        mod = call_chain.rsplit(".", 1)[0]
        src = f"import {mod}\n{call_chain}("
        _sig_result: list = [None]

        def _run_sigs() -> None:
            try:
                _sig_result[0] = jedi.Script(src).get_signatures(2, len(src.rsplit("\n", 1)[-1]))
            except Exception:
                pass

        _t = threading.Thread(target=_run_sigs, daemon=True)
        _t.start()
        _t.join(timeout=3.0)
        sigs = _sig_result[0]
        if sigs:
            returns: list[str] = []
            for sig in sigs:
                text = str(sig)
                if " -> " not in text:
                    continue
                ret = text.rsplit(" -> ", 1)[-1].rstrip("> ").strip()
                if ret and ret not in {"None", "NoneType", "object", "Any"}:
                    returns.append(_convert_old_style_type(ret))
            unique = list(dict.fromkeys(returns))
            if len(unique) == 1:
                result = unique[0]
    except Exception:
        pass
    _jedi_signature_return_cache[call_chain] = result
    return result


def _jedi_infer_call_return(call_chain: str) -> str | None:
    """jedi.Script.infer()로 함수 호출의 return type을 추론.

    예) "tempfile.mkdtemp" → "str", "os.path.join" → "str"
    _jedi_return_cache에 저장해 worker가 CoW로 재사용한다.
    """
    if call_chain in _jedi_return_cache:
        return _jedi_return_cache[call_chain]
    if _g_worker_mode:
        return None
    result = None
    try:
        import jedi
        import threading
        mod = call_chain.rsplit(".", 1)[0]
        # 결과를 변수에 담아 그 변수의 타입을 조회
        src = f"import {mod}\n_r = {call_chain}()\n_r"
        _infer_result: list = [None]
        def _run_infer() -> None:
            try:
                _infer_result[0] = jedi.Script(src).infer(3, 2)
            except Exception:
                pass
        _t = threading.Thread(target=_run_infer, daemon=True)
        _t.start()
        _t.join(timeout=3.0)
        if _infer_result[0] is None:
            _jedi_return_cache[call_chain] = None
            return None
        names = _infer_result[0]
        for name in names:
            hint: str | None = None
            if hasattr(name, "get_type_hint"):
                try:
                    hint = name.get_type_hint() or None
                except Exception:
                    pass
            if not hint and name.description:
                # "instance str" → "str", "instance list[str]" → "list[str]"
                m = re.match(r'(?:instance |class )?(.+)', name.description)
                if m:
                    hint = m.group(1).strip()
            if hint and hint not in ("None", "NoneType", "object", "Any"):
                converted = _convert_old_style_type(hint)
                # bare CamelCase 단어(TypeVar / opaque alias)가 있으면 사용하지 않음.
                # 예) StrOrBytesPath, AnyStr, StrPath → 스킵
                # 허용: str, list[str], pathlib.Path (dotted), None
                tokens = re.findall(r'[A-Za-z_]\w*', converted)
                if any(
                    t[0].isupper() and "." not in t and t not in ("None",)
                    for t in tokens
                ):
                    break  # 불투명 타입 → 캐시에 None 저장
                result = converted
                break
    except Exception:
        pass
    _jedi_return_cache[call_chain] = result
    return result


# jedi 파라미터 추론을 건너뛸 builtin 함수 이름.
# - 타입 변환 함수 (bool, int, str …): 인자가 object/Any로 너무 넓음
# - 추상화된 다형 함수 (len, sorted …): 실제로는 Sized/Iterable 등이지만 의미 없음
_SKIP_JEDI_FUNCS: frozenset[str] = frozenset({
    # type constructors
    "bool", "int", "float", "complex",
    "str", "bytes", "bytearray",
    "list", "dict", "set", "frozenset", "tuple",
    "type", "object", "memoryview", "range", "slice",
    # broad-typed builtins
    "len", "sorted", "reversed", "enumerate", "zip",
    "map", "filter", "iter", "next",
    "min", "max", "sum", "all", "any",
    "print", "repr", "hash", "id",
    "abs", "round", "divmod", "pow",
    "hex", "oct", "bin", "chr", "ord",
    "callable", "vars", "dir",
    "getattr", "setattr", "hasattr", "delattr",
    "isinstance", "issubclass",
    "open", "format", "input",
})


def _cst_literal_repr(expr: cst.BaseExpression) -> str | None:
    """CST expression을 jedi context용 소스 문자열로 직렬화. 리터럴만 처리."""
    match expr:
        case cst.SimpleString(value=v):
            return v
        case cst.Integer(value=v) | cst.Float(value=v):
            return v
        case cst.ConcatenatedString() | cst.FormattedString():
            return '""'
        case cst.Name(value=v) if v in ("None", "True", "False"):
            return v
    return None


def _build_args_prefix(call_node: cst.Call) -> str:
    """call 앞쪽의 literal 인자들을 jedi source에 포함할 prefix 문자열로 구성.
    첫 번째 non-literal에서 중단. overload 선택에 사용."""
    parts = []
    for arg in call_node.args:
        if arg.keyword is not None:
            break
        lit = _cst_literal_repr(arg.value)
        if lit is None:
            break
        parts.append(lit)
    return (", ".join(parts) + ", ") if parts else ""



# (obj_type, method_name) → param overrides.
# jedi가 typeshed 최신 버전을 따라 Iterable로 넓혀도 실용적으로 Sequence가 더 적합한 경우.
_EXTERNAL_PARAM_OVERRIDES: dict[tuple[str, str], dict[str, str]] = {
    ("argparse.ArgumentParser", "parse_args"): {"args": "Sequence[str] | None"},
    ("argparse.ArgumentParser", "parse_known_args"): {"args": "Sequence[str] | None"},
}

# (module_name, func_name) -> param overrides for external module functions.
_EXTERNAL_MODULE_PARAM_OVERRIDES: dict[tuple[str, str], dict[str, str]] = {
    ("typing", "get_origin"): {"tp": "type"},
    ("typing", "get_args"): {"tp": "type"},
    ("typing_extensions", "get_origin"): {"tp": "type"},
    ("typing_extensions", "get_args"): {"tp": "type"},
}

# (obj_type, method_name) → return type override.
# jedi/pyrefly가 내부 타입을 반환하거나 추론이 불가한 경우 사용.
_EXTERNAL_RETURN_OVERRIDES: dict[tuple[str, str], str] = {
    ("argparse.ArgumentParser", "parse_args"): "argparse.Namespace",
    ("argparse.ArgumentParser", "parse_known_args"): "tuple[argparse.Namespace, list[str]]",
    ("argparse.ArgumentParser", "add_subparsers"): "argparse._SubParsersAction",
    ("argparse._SubParsersAction", "add_parser"): "argparse.ArgumentParser",
    ("typing.IO[str]", "read"): "str",
    ("IO[str]", "read"): "str",
    ("TextIO", "read"): "str",
    ("typing.TextIO", "read"): "str",
    ("typing.IO[bytes]", "read"): "bytes",
    ("IO[bytes]", "read"): "bytes",
    ("BinaryIO", "read"): "bytes",
    ("typing.BinaryIO", "read"): "bytes",
}


def _lookup_external_module_param_override(
    call_node: cst.Call,
    ma: "ModuleAnalysis | None" = None,
) -> dict[str, str] | None:
    candidates: list[str] = []
    chain = _cst_attr_chain(call_node.func)
    if chain:
        candidates.append(chain)
    if ma is not None:
        for qn in ma.node2qnames.get(call_node.func) or ():
            candidates.append(qn.name)

    for candidate in candidates:
        mod, sep, fn = candidate.rpartition(".")
        if not sep:
            continue
        override = _EXTERNAL_MODULE_PARAM_OVERRIDES.get((mod, fn))
        if override is not None:
            return override
    return None


def _is_argparse_parse_argv_call(call_node: cst.Call, var_types: dict[str, str]) -> bool:
    func = call_node.func
    if not (
        isinstance(func, cst.Attribute)
        and isinstance(func.attr, cst.Name)
        and func.attr.value in {"parse_args", "parse_known_args"}
    ):
        return False
    if isinstance(func.value, cst.Name):
        obj_type = var_types.get(func.value.value)
        if obj_type and obj_type.split("[", 1)[0].endswith("ArgumentParser"):
            return True
        # Heuristic fallback for factory-created parsers, e.g.
        # `prelim_parser = options.stage1_arg_parser()`.
        return "parser" in func.value.value.lower()
    return False


def _lookup_external_call_params(
    call_node: cst.Call,
    var_types: dict[str, str],
    ma: "ModuleAnalysis | None" = None,
) -> dict[str, str] | None:
    """
    외부 callee 호출 노드에서 param_name → type_str 맵을 jedi로 조회.
    - obj.method(...) : var_types에서 obj 타입 파악 → jedi로 메서드 파라미터 조회
    - module.func(...)  : dotted name을 jedi로 직접 조회
    실패 시 None.
    """
    override = _lookup_external_module_param_override(call_node, ma)
    if override is not None:
        return override

    func_expr = call_node.func
    n_args = len(call_node.args)  # 실제 호출 인자 수 → overload 선택에 사용
    args_prefix = _build_args_prefix(call_node)

    if isinstance(func_expr, cst.Attribute):
        method_name = func_expr.attr.value
        obj_expr = func_expr.value

        # obj.method(...) 패턴: obj 타입을 var_types에서 확인
        if isinstance(obj_expr, cst.Name):
            obj_type = var_types.get(obj_expr.value)
            if obj_type:
                override = _EXTERNAL_PARAM_OVERRIDES.get((obj_type, method_name))
                if override is not None:
                    return override

                parts = obj_type.split(".")
                if len(parts) >= 2:
                    src = f"import {'.'.join(parts[:-1])}\n_obj = {obj_type}()\n_obj.{method_name}({args_prefix}"
                else:
                    src = f"_obj = {obj_type}()\n_obj.{method_name}({args_prefix}"
                col = len(src.rsplit("\n", 1)[-1])
                result = _jedi_get_params(src, src.count("\n") + 1, col, n_args)
                if result is not None:
                    return result

        # module.a.b.func(...) 패턴: 체인 전체를 jedi에 넘김
        chain = _cst_attr_chain(func_expr)
        if chain:
            parts = chain.split(".")
            if len(parts) >= 2:
                src = f"import {'.'.join(parts[:-1])}\n{chain}({args_prefix}"
            else:
                src = f"{chain}({args_prefix}"
            col = len(src.rsplit("\n", 1)[-1])
            return _jedi_get_params(src, src.count("\n") + 1, col, n_args)

    elif isinstance(func_expr, cst.Name):
        func_name = func_expr.value
        if func_name in _SKIP_JEDI_FUNCS:
            return None
        if ma is not None:
            for qn in ma.node2qnames.get(func_expr) or ():
                chain = qn.name
                if not chain or "." not in chain:
                    continue
                parts = chain.split(".")
                src = f"import {'.'.join(parts[:-1])}\n{chain}({args_prefix}"
                col = len(src.rsplit("\n", 1)[-1])
                result = _jedi_get_params(src, src.count("\n") + 1, col, n_args)
                if result is not None:
                    return result
        src = f"{func_name}({args_prefix}"
        return _jedi_get_params(src, 1, len(src), n_args)

    return None


def _try_module_dict_sentinel(
    dict_node: cst.Dict,
    node2qnames: dict,
    ua: "UsageAnalysis",
) -> str | None:
    """dict 리터럴의 모든 value가 프로젝트 모듈 import이면 sentinel 반환, 아니면 None.

    예) {'conda': conda, 'python': python} → "__module_dict__:pre_commit.languages.conda|..."
    value가 하나라도 모듈이 아니면 None 반환.
    """
    modules: list[str] = []
    for elem in dict_node.elements:
        if isinstance(elem, cst.StarredDictElement):
            return None
        if not isinstance(elem.value, cst.Name):
            return None
        qnames = node2qnames.get(elem.value) or set()
        found = next((qn.name for qn in qnames if qn.name in ua.mod2analysis), None)
        if found is None:
            return None
        modules.append(found)
    if not modules:
        return None
    return _MODULE_DICT_SENTINEL + "|".join(dict.fromkeys(modules))


def _project_function_path_from_qname(
    qname: str, ua: "UsageAnalysis", context_module: str | None = None
) -> "ProjectPath | None":
    if context_module and "." not in qname:
        local_path = ProjectPath(context_module, qname)
        if isinstance(ua.path2elem.get(local_path), PythonFunction):
            return local_path
    for path, elem in ua.path2elem.items():
        if not isinstance(elem, PythonFunction):
            continue
        if f"{path.module}.{path.path}" == qname:
            return path
    return None


def _try_function_dict_sentinel(
    dict_node: cst.Dict,
    node2qnames: dict,
    ua: "UsageAnalysis",
    context_module: str | None = None,
) -> str | None:
    """dict 리터럴의 모든 value가 프로젝트 함수이면 function-dispatch sentinel 반환."""
    funcs: list[str] = []
    for elem in dict_node.elements:
        if isinstance(elem, cst.StarredDictElement):
            return None
        if not isinstance(elem.value, cst.Name):
            return None
        qnames = node2qnames.get(elem.value) or set()
        found: ProjectPath | None = None
        for qn in qnames:
            path = _project_function_path_from_qname(qn.name, ua, context_module)
            if path is not None:
                found = path
                break
        if found is None:
            return None
        funcs.append(f"{found.module}/{found.path}")
    if not funcs:
        return None
    return _FUNCTION_DICT_SENTINEL + "|".join(dict.fromkeys(funcs))


def _parse_function_dict_sentinel(sentinel: str) -> list["ProjectPath"]:
    paths: list[ProjectPath] = []
    for item in sentinel[len(_FUNCTION_DICT_SENTINEL):].split("|"):
        module, sep, path = item.partition("/")
        if sep and module and path:
            paths.append(ProjectPath(module, path))
    return paths


def _parse_module_dict_sentinel(sentinel: str) -> list[str]:
    """sentinel → 모듈 FQN 리스트."""
    return sentinel[len(_MODULE_DICT_SENTINEL):].split("|")


def _scan_module_dict_assignments(ma: "ModuleAnalysis", ua: "UsageAnalysis") -> dict[str, str]:
    """모듈 최상위 레벨의 dict 할당 중 모든 value가 모듈인 것을 수집.

    반환: {var_name: sentinel_string}
    """
    result: dict[str, str] = {}
    for stmt in ma.module.tree.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for s in stmt.body:
            if not isinstance(s, cst.Assign) or not isinstance(s.value, cst.Dict):
                continue
            sentinel = _try_module_dict_sentinel(s.value, ma.node2qnames, ua)
            if sentinel is None:
                sentinel = _try_function_dict_sentinel(s.value, ma.node2qnames, ua, ma.module.name)
            if sentinel is None:
                continue
            for tgt in s.targets:
                if isinstance(tgt.target, cst.Name):
                    result[tgt.target.value] = sentinel
    return result


_NEVER_TYPES: frozenset[str] = frozenset({"Never", "typing.Never", "NoReturn", "typing.NoReturn"})


def _container_elem_type(type_str: str, *, subscript: bool = False) -> str | None:
    """
    list[int]           → 'int'
    dict[str, int]      → 'int'  (subscript=True), 'str' (iteration)
    tuple[int, str]     → 'int | str'
    Iterable[T]         → 'T'
    list[Never]         → None  (빈 컨테이너 원소 접근 → Unknown으로 취급)
    """
    m = re.match(r"(\w+)\[(.+)\]$", type_str.strip())
    if not m:
        return None
    container, args_str = m.group(1).lower(), m.group(2)
    args = _split_type_args(args_str)
    # Never/NoReturn 원소 → 빈 컨테이너에서 접근한 것 → Unknown
    if all(a.strip() in _NEVER_TYPES for a in args if a.strip()):
        return "Unknown"
    if container in ("list", "sequence", "set", "frozenset", "iterable", "iterator",
                     "generator", "abstractset"):
        return args[0] if args else None
    if container in ("dict", "mapping", "ordereddict", "defaultdict", "counter"):
        return (args[1] if len(args) > 1 else None) if subscript else (args[0] if args else None)
    if container == "tuple":
        unique = list(dict.fromkeys(a for a in args if a.strip() not in _NEVER_TYPES))
        return " | ".join(unique) if unique else "Unknown"
    return None


# ---------------------------------------------------------------------------
# Provenance walker  (backward tracing용)
# ---------------------------------------------------------------------------


class _ProvenanceWalker:
    """
    함수 바디를 한 번 워크해 각 변수의 출처(provenance)를 기록.

    provenance tags (tuple):
        ("param", name)              - 이 함수의 파라미터
        ("assign", src_name)         - 단순 name 대입: z = x
        ("for_target", container)    - for z in container
        ("subscript", container)     - z = container[i]
        ("if_branch",)               - if/else 양 분기에서 다른 값
        ("unknown",)                 - 추적 불가
    """

    def __init__(self, func: PythonFunction) -> None:
        self._prov: dict[str, tuple] = {}
        self._call_prov: dict[int, dict[str, tuple]] = {}
        for p in func.get_signature().params:
            self._prov[p] = ("param", p)
        try:
            self._walk(func.tree.body)
        except Exception:
            pass

    def get(self, name: str) -> tuple:
        return self._prov.get(name, ("unknown",))

    def get_at_call(self, name: str, call_id: int | None = None) -> tuple:
        if call_id is None:
            return self.get(name)
        return self._call_prov.get(call_id, self._prov).get(name, ("unknown",))

    # ── body walker ──────────────────────────────────────────────────────────

    def _walk(self, block: cst.IndentedBlock) -> None:
        for stmt in block.body:
            self._walk_stmt(stmt)

    def _walk_stmt(self, stmt: BaseStatement | If) -> None:
        match stmt:
            case cst.SimpleStatementLine(body=stmts):
                for s in stmts:
                    self._walk_small(s)
            case cst.If(test=test, body=then_body, orelse=orelse):
                self._record_calls(test)
                saved = dict(self._prov)
                self._walk(then_body)
                then_prov = dict(self._prov)
                self._prov = dict(saved)
                if orelse is not None:
                    if isinstance(orelse, cst.If):
                        self._walk_stmt(orelse)
                    else:
                        self._walk(orelse.body)
                else_prov = dict(self._prov)
                merged: dict[str, tuple] = {}
                for k in set(then_prov) | set(else_prov):
                    t, e = then_prov.get(k), else_prov.get(k)
                    merged[k] = t if t == e else ("if_branch",)
                self._prov = merged
            case cst.For(target=target, iter=iter_expr, body=body):
                self._record_calls(iter_expr)
                cname = iter_expr.value if isinstance(iter_expr, cst.Name) else None
                prov = ("for_target", cname) if cname else ("unknown",)
                self._set_target(target, prov)
                self._walk(body)
            case cst.With(body=body):
                self._walk(body)
            case cst.While(body=body):
                self._walk(body)
            case cst.Try(body=body):
                self._walk(body)

    def _walk_small(self, s: BaseSmallStatement) -> None:
        match s:
            case cst.Assign(targets=targets, value=v):
                self._record_calls(v)
                prov = self._expr_prov(v)
                for t in targets:
                    if isinstance(t, cst.AssignTarget):
                        self._set_target(t.target, prov)
            case cst.AnnAssign(target=target, value=v):
                if v is not None:
                    self._record_calls(v)
                    self._set_target(target, self._expr_prov(v))
            case cst.Expr(value=v):
                self._record_calls(v)
            case cst.Return(value=v):
                if v is not None:
                    self._record_calls(v)

    def _record_calls(self, expr: cst.CSTNode) -> None:
        outer = self

        class _Recorder(cst.CSTVisitor):
            def visit_Call(self, node: cst.Call) -> None:
                outer._call_prov[id(node)] = dict(outer._prov)

        try:
            expr.visit(_Recorder())
        except Exception:
            pass

    def _set_target(self, target: BaseAssignTargetExpression | BaseElement | BaseExpression, prov: tuple) -> None:
        if isinstance(target, cst.Name):
            self._prov[target.value] = prov
        elif isinstance(target, cst.Tuple):
            for el in target.elements:
                inner = el.value if hasattr(el, "value") else el
                self._set_target(inner, ("unknown",))

    @staticmethod
    def _expr_prov(expr: BaseExpression) -> tuple:
        match expr:
            case cst.Name(value=v):
                return ("assign", v)
            case cst.Subscript(value=cst.Name(value=v)):
                return ("subscript", v)
            case cst.IfExp():
                return ("if_branch",)
            case cst.Call():
                return ("call",)
        return ("unknown",)


# ---------------------------------------------------------------------------
# Local variable type inferrer
# ---------------------------------------------------------------------------

class _LocalInferrer:
    """
    함수 본문을 스캔해 지역변수 타입 맵을 구축.

    지원하는 케이스:
      x = literal          → int / str / float / list / dict / tuple
      x = annotated_func() → 함수의 return annotation
      x = param            → caller param annotation
      x = self.attr        → 클래스 attr annotation
      x = obj.attr         → obj 타입을 알면 해당 클래스 attr
      x = lst[i]           → lst의 element 타입
      for x in lst         → lst의 iteration 타입
      if/else branch       → 양쪽 union
    """

    def __init__(
        self,
        func: PythonFunction,
        annotated_sigs: dict[ProjectPath, FunctionSignature],
        ua: UsageAnalysis,
        ma: ModuleAnalysis,
        mname: str,
        resolve_call,  # callable(func_expr, ma, mname) → ProjectPath | None
    ) -> None:
        self._sigs = annotated_sigs
        self._ua   = ua
        self._ma   = ma
        self._mname = mname
        self._resolve = resolve_call

        # argparse tracking must exist before class attr collection, because
        # class scans can evaluate expressions and hit _infer_attr().
        self._argparse_parsers: set[str] = set()
        self._argparse_attrs_by_parser: dict[str, dict[str, str]] = {}
        self._argparse_namespace_attrs: dict[str, dict[str, str]] = {}
        self._argparse_subparser_actions: dict[str, str] = {}
        self._argparse_subparser_parent: dict[str, str] = {}

        # seed: 파라미터 annotation (소스 코드 + annotated_sigs 병합)
        self._vars: dict[str, str] = {}
        sig = func.get_signature()
        for name, annot in sig.params.items():
            if annot is not None:
                self._vars[name] = _annot_to_str(annot)
        # annotated_sigs가 있으면 덮어씀 (pipeline 이전 round에서 추론된 타입 반영)
        updated_sig = annotated_sigs.get(func.path)
        if updated_sig is not None:
            for name, annot in updated_sig.params.items():
                if annot is not None:
                    self._vars[name] = _annot_to_str(annot)

        # 현재 함수 내 self.X 할당 추적 (클래스 레벨 _class_attrs보다 우선 적용)
        # _collect_class_attrs_by_path가 _assign_target을 호출하므로 먼저 초기화해야 함
        self._self_attr_locals: dict[str, str] = {}

        # seed: 클래스 멤버 annotation (self.x 해소용)
        self._class_attrs: dict[str, str] = {}
        # "self"가 return될 때 사용할 클래스명 (e.g. __enter__ → ClassName)
        self._self_type: str | None = (
            func.parent_class.path.split(".")[-1] if func.parent_class else None
        )
        self._module_bool_names = self._collect_module_bool_names()
        if func.parent_class:
            self._class_attrs = self._collect_class_attrs_by_path(func.parent_class)
            if self._is_classmethod(func):
                self._seed_classmethod_cls_type(func)
        # class_attrs 수집 후 초기화 (수집 중 self.X 할당 추적은 현재 함수에만 적용)
        self._self_attr_locals = {}


        # call-site별 vars snapshot: id(cst.Call) → 해당 call이 실행될 시점의 self._vars
        self._call_vars: dict[int, dict[str, str]] = {}
        # call-site별 self-attr snapshot: id(cst.Call) → 해당 시점의 self._self_attr_locals
        self._call_self_attrs: dict[int, dict[str, str]] = {}

        # argparse.ArgumentParser local tracking:
        # parser.add_argument(...) declarations flow into parse_args() Namespace attrs.

        # return 문에서 수집한 타입 목록 (추론 실패는 None)
        self._return_types: list[str | None] = []

        # return 문 중 _KNOWN_MODULE_CALLS 매핑에 해당하는 것만 (None이면 heuristic 아님)
        self._heuristic_return_types: list[str | None] = []

        # return 문 중 assert issubclass(cls, T)로 좁혀진 type[T] 호출에서 온 타입.
        self._constructor_return_types: list[str | None] = []
        self._constructor_return_vars: dict[str, str] = {}

        # 본문 스캔
        try:
            self._walk(func.tree.body)
        except Exception:
            pass  # 파싱 엣지케이스는 무시

    @staticmethod
    def _is_classmethod(func: PythonFunction) -> bool:
        return any(get_decorator_name(dec) == "classmethod" for dec in func.tree.decorators)

    def _seed_classmethod_cls_type(self, func: PythonFunction) -> None:
        if self._self_type is None or not func.tree.params.params:
            return
        first_param = func.tree.params.params[0].name.value
        if first_param == "cls" and first_param not in self._vars:
            self._vars[first_param] = f"type[{self._self_type}]"

    # ── public ───────────────────────────────────────────────────────────────

    def _known_module_call_type(self, expr: cst.BaseExpression) -> str | None:
        """expr이 _KNOWN_MODULE_CALLS에 등록된 모듈 함수 호출이면 그 반환 타입."""
        if not isinstance(expr, cst.Call):
            return None
        func_expr = expr.func
        if isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            t = _KNOWN_MODULE_CALLS.get((func_expr.value.value, func_expr.attr.value))
            if t:
                return t
        if isinstance(func_expr, cst.Attribute):
            chain = _cst_attr_chain(func_expr)
            if chain and "." in chain:
                mod, _, fn = chain.rpartition(".")
                return _KNOWN_MODULE_CALLS.get((mod, fn))
        return None

    @property
    def heuristic_return_type(self) -> str | None:
        """모든 return 문이 _KNOWN_MODULE_CALLS heuristic call이고 단일 타입일 때만 반환.

        일반 return type 추론은 pyrefly에 위임; ast.parse → ast.AST 같은 매핑만 처리.
        """
        if not self._heuristic_return_types:
            return None
        collected: list[str] = []
        for t in self._heuristic_return_types:
            if t is None:
                return None  # heuristic 아닌 return 포함 → 스킵
            collected.append(t)
        unique = list(dict.fromkeys(collected))
        return unique[0] if len(unique) == 1 else None

    @property
    def concrete_return_type(self) -> str | None:
        """Return a concrete type when every explicit return value is known.

        This intentionally avoids inferring ``None`` for plain ``return`` /
        ``return None`` functions; pyrefly/stub cleanup already handles those
        cases and wrong ``-> None`` annotations are costly downstream.
        """
        if not self._return_types:
            return None
        collected: list[str] = []
        for t in self._return_types:
            if t is None:
                return None
            collected.append(t)
        unique = list(dict.fromkeys(collected))
        if unique == ["None"]:
            return None
        # Keep this conservative: general scalar return inference is left to
        # pyrefly. Boolean-operation returns are explicit bool expressions;
        # structured tuple returns are kept for local/known-call shapes.
        if unique == ["bool"]:
            return "bool"
        constructor_unique = list(dict.fromkeys(
            t for t in self._constructor_return_types if t is not None
        ))
        if (
            constructor_unique
            and len(constructor_unique) == len(unique)
            and set(constructor_unique) == set(unique)
        ):
            return constructor_unique[0] if len(constructor_unique) == 1 else _simplify_union(" | ".join(constructor_unique))
        if not all(t.startswith("tuple[") for t in unique):
            return None
        if len(unique) == 1:
            return unique[0]
        return _simplify_union(" | ".join(unique))

    def expr(self, node: cst.BaseExpression) -> str | None:
        """expression 노드의 타입 추론."""
        match node:
            case cst.Integer():
                return "int"
            case cst.Float():
                return "float"
            case cst.SimpleString(value=_sv) if _sv[:2].lower() in ("b'", 'b"'):
                return "bytes"
            case cst.SimpleString() | cst.FormattedString() | cst.ConcatenatedString():
                return "str"
            case cst.List(elements=[]):
                return "list[Never]"
            case cst.List():
                return "list"
            case cst.ListComp():
                return None
            case cst.SetComp():
                return None
            case cst.DictComp() as dict_comp:
                return self._infer_dict_comp_type(dict_comp)
            case cst.Dict(elements=[]):
                return "dict[Never, Never]"
            case cst.Dict() as dict_node:
                sentinel = _try_module_dict_sentinel(dict_node, self._ma.node2qnames, self._ua)
                return sentinel if sentinel else "dict"
            case cst.Tuple(elements=[]):
                return "tuple[Never, ...]"
            case cst.Tuple(elements=elements):
                elem_types: list[str] = []
                for elem in elements:
                    if isinstance(elem, cst.StarredElement):
                        return "tuple"
                    t = self.expr(elem.value)
                    if t is None:
                        return "tuple"
                    elem_types.append(t)
                return f"tuple[{', '.join(elem_types)}]"
            case cst.Name(value="None"):
                return "None"
            case cst.Name(value="True") | cst.Name(value="False"):
                return "bool"
            case cst.Name(value="self"):
                return self._self_type
            case cst.Name(value=v):
                val = self._vars.get(v)
                if val is None:
                    val = self._ma.module_dict_map.get(v)
                if val is None and v in self._module_bool_names:
                    val = "bool"
                if val is None:
                    # 다른 모듈에서 import된 module dict 변수 처리
                    # 예) `from pre_commit.all_languages import languages`
                    for qn in (self._ma.node2qnames.get(node) or ()):
                        parts = qn.name.rsplit(".", 1)
                        if len(parts) == 2:
                            other_ma = self._ua.mod2analysis.get(parts[0])
                            if other_ma:
                                val = other_ma.module_dict_map.get(parts[1])
                                if val:
                                    break
                return None if val == _ASSIGNED_UNKNOWN else val
            case cst.Attribute(value=obj, attr=cst.Name(value=attr)):
                return self._infer_attr(obj, attr)
            case cst.Call() as call:
                cast_t = self._typing_cast_type(call)
                if cast_t is not None:
                    return cast_t
                return self._infer_call(call.func)
            case cst.BinaryOperation(left=left, operator=cst.Add(), right=right):
                return self._infer_add_type(self.expr(left), self.expr(right))
            case cst.BooleanOperation(left=left, operator=cst.Or(), right=right):
                return self._infer_value_or_type(self.expr(left), self.expr(right))
            case cst.Subscript(value=obj, slice=slices):
                t = self.expr(obj)
                if not t:
                    return None
                if t.startswith(_MODULE_DICT_SENTINEL):
                    return t  # module dict subscript: 키에 무관하게 sentinel 그대로 전달
                is_slice = any(isinstance(s.slice, cst.Slice) for s in slices)
                if is_slice:
                    return t  # list[str][1:] → list[str] 그대로
                return _container_elem_type(t, subscript=True)
            case cst.IfExp(body=b, test=test, orelse=o):
                # condition 기반 narrowing: x is None / x is not None / isinstance(x,T)
                body_ov, else_ov = self._narrow_ifexp(test)
                tb = self._with_overrides(body_ov, lambda: self.expr(b))
                to = self._with_overrides(else_ov, lambda: self.expr(o))
                # 한 브랜치라도 추론 불가면 결과도 unknown.
                # 부분 union(예: "None")만 반환하면 잘못된 타입이 전파됨.
                if tb is None or to is None:
                    return None
                parts = [x for x in (tb, to) if x]
                unique = list(dict.fromkeys(parts))
                return " | ".join(unique) if unique else None
        return None

    # ── internals ────────────────────────────────────────────────────────────

    def _collect_module_bool_names(self) -> set[str]:
        names: set[str] = set()
        for stmt in self._ma.module.tree.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if isinstance(small, cst.Assign) and isinstance(small.value, cst.Name) and small.value.value in {"True", "False"}:
                    for target in small.targets:
                        if isinstance(target.target, cst.Name):
                            names.add(target.target.value)
                elif isinstance(small, cst.AnnAssign) and isinstance(small.target, cst.Name):
                    annot = _annot_to_str(small.annotation) if small.annotation else None
                    if annot == "bool" or (isinstance(small.value, cst.Name) and small.value.value in {"True", "False"}):
                        names.add(small.target.value)
        return names

    @staticmethod
    def _strip_none_from_type(t: str) -> str:
        parts = [p.strip() for p in t.split(" | ") if p.strip() != "None"]
        return " | ".join(parts) if parts else t

    @staticmethod
    def _container_origin_and_args(t: str | None) -> tuple[str, list[str]] | None:
        if not t:
            return None
        t = t.strip()
        if " | " in t or t.startswith("Union["):
            return None
        m = re.match(r"(?:(?:typing|collections\.abc)\.)?(\w+)\[(.+)\]$", t)
        if m:
            return m.group(1).lower(), _split_type_args(m.group(2))
        bare = t.rsplit(".", 1)[-1].lower()
        if bare in {"tuple", "list"}:
            return bare, []
        return None

    def _infer_dict_comp_type(self, node: cst.DictComp) -> str | None:
        saved_vars = dict(self._vars)
        saved_self_attrs = dict(self._self_attr_locals)
        try:
            for_in = node.for_in
            while for_in is not None:
                iter_t = self.expr(for_in.iter)
                elem_t = _container_elem_type(iter_t) if iter_t else None
                if elem_t:
                    self._assign_target(for_in.target, elem_t)
                for_in = for_in.inner_for_in
            key_t = self.expr(node.key)
            value_t = self.expr(node.value)
            if key_t is None or value_t is None:
                return "dict"
            return f"dict[{key_t}, {value_t}]"
        finally:
            self._vars = saved_vars
            self._self_attr_locals = saved_self_attrs

    @staticmethod
    def _infer_value_or_type(left_t: str | None, right_t: str | None) -> str | None:
        if left_t is None or right_t is None:
            return None
        parts = []
        for t in _split_union_like(left_t) + _split_union_like(right_t):
            t = t.strip()
            if not t or t == "None":
                continue
            parts.append(t)
        if not parts:
            return None
        return _simplify_union(" | ".join(dict.fromkeys(parts)))

    @classmethod
    def _infer_add_type(cls, left_t: str | None, right_t: str | None) -> str | None:
        left = cls._container_origin_and_args(left_t)
        right = cls._container_origin_and_args(right_t)
        if left is None or right is None:
            return None
        left_origin, left_args = left
        right_origin, right_args = right
        if left_origin != right_origin:
            return None
        if left_origin == "list":
            if not left_args or not right_args:
                return "list"
            if left_args == right_args:
                return f"list[{left_args[0]}]"
            return "list"
        if left_origin != "tuple":
            return None
        if not left_args or not right_args:
            return "tuple"
        left_hom = len(left_args) == 2 and left_args[1] == "..."
        right_hom = len(right_args) == 2 and right_args[1] == "..."
        if left_hom and right_hom:
            return f"tuple[{left_args[0]}, ...]" if left_args[0] == right_args[0] else "tuple"
        if left_hom or right_hom:
            hom = left_args[0] if left_hom else right_args[0]
            exact = right_args if left_hom else left_args
            if all(arg == hom for arg in exact):
                return f"tuple[{hom}, ...]"
            return "tuple"
        return f"tuple[{', '.join(left_args + right_args)}]"

    def _is_bool_expr(self, node: cst.BaseExpression) -> bool:
        if isinstance(node, cst.Comparison):
            return True
        if isinstance(node, cst.Name):
            if node.value in {"True", "False"}:
                return True
            t = self._vars.get(node.value) or self._ma.module_dict_map.get(node.value)
            return t == "bool" or node.value in self._module_bool_names
        if isinstance(node, cst.UnaryOperation) and isinstance(node.operator, cst.Not):
            return True
        if isinstance(node, cst.BooleanOperation):
            return self._is_bool_expr(node.left) and self._is_bool_expr(node.right)
        if isinstance(node, cst.Call):
            chain = _cst_attr_chain(node.func)
            if chain and chain.endswith(".isatty"):
                return True
            return self._infer_call(node.func) == "bool"
        return False

    @staticmethod
    def _constructor_return_from_type_object(t: str) -> str | None:
        t = t.strip()
        for prefix in ("type[", "Type[", "typing.Type["):
            if t.startswith(prefix) and t.endswith("]"):
                inner = t[len(prefix):-1].strip()
                return inner or None
        return None

    def _constructor_return_expr_type(self, expr: cst.BaseExpression) -> str | None:
        """Return T only for values produced by calling a local type[T] variable."""
        if isinstance(expr, cst.Name):
            return self._constructor_return_vars.get(expr.value)
        if not isinstance(expr, cst.Call) or not isinstance(expr.func, cst.Name):
            return None
        obj_type = self._vars.get(expr.func.value)
        if not obj_type:
            return None
        constructed = self._constructor_return_from_type_object(obj_type)
        if constructed is None:
            return None
        return constructed if constructed == self.expr(expr) else None

    def _narrow_ifexp(
        self, test: cst.BaseExpression
    ) -> tuple[dict[str, str], dict[str, str]]:
        """IfExp condition에서 (body_overrides, orelse_overrides) 반환.

        x is None     → body: x→None,           orelse: x→strip(None)
        x is not None → body: x→strip(None),     orelse: x→None
        isinstance(x,T)→ body: x→T,              orelse: 변화없음
        truthy `x`    → body: x→strip(None),     orelse: 변화없음
        """
        body: dict[str, str] = {}
        orelse: dict[str, str] = {}

        def _strip(var: str) -> str | None:
            orig = self._vars.get(var)
            return self._strip_none_from_type(orig) if orig else None

        # x is None / x is not None
        if (isinstance(test, cst.Comparison)
                and len(test.comparisons) == 1
                and isinstance(test.left, cst.Name)):
            comp = test.comparisons[0]
            if (isinstance(comp.comparator, cst.Name)
                    and comp.comparator.value == "None"):
                var = test.left.value
                if isinstance(comp.operator, cst.Is):
                    body[var] = "None"
                    s = _strip(var)
                    if s:
                        orelse[var] = s
                elif isinstance(comp.operator, cst.IsNot):
                    s = _strip(var)
                    if s:
                        body[var] = s
                    orelse[var] = "None"

        # isinstance(x, T)
        elif (isinstance(test, cst.Call)
                and isinstance(test.func, cst.Name)
                and test.func.value == "isinstance"
                and len(test.args) >= 2
                and isinstance(test.args[0].value, cst.Name)):
            var = test.args[0].value.value
            t = _isinstance_type_str(test.args[1].value)
            if t:
                body[var] = t

        # truthy check `if x:` — x가 None이면 falsy이므로 body에서 non-None
        elif isinstance(test, cst.Name) and test.value in self._vars:
            s = _strip(test.value)
            if s and s != self._vars.get(test.value):
                body[test.value] = s

        return body, orelse

    def _with_overrides(self, overrides: dict[str, str], fn: Callable[[], str | None]) -> str | None:
        """_vars를 일시 overrides로 덮고 fn()을 실행한 뒤 복원."""
        if not overrides:
            return fn()
        saved = {k: self._vars.get(k) for k in overrides}
        self._vars.update(overrides)
        try:
            return fn()
        finally:
            for k, v in saved.items():
                if v is None:
                    self._vars.pop(k, None)
                else:
                    self._vars[k] = v

    def _infer_attr(self, obj: cst.BaseExpression, attr_name: str) -> str | None:
        if isinstance(obj, cst.Name) and obj.value == "self":
            # 현재 함수 내 할당이 있으면 우선 사용 (흐름 민감)
            local = self._self_attr_locals.get(attr_name)
            if local is not None:
                return local
            return self._class_attrs.get(attr_name)
        # 잘 알려진 모듈 속성 heuristic (예: sys.argv → list[str])
        if isinstance(obj, cst.Name):
            ns_attrs = self._argparse_namespace_attrs.get(obj.value)
            if ns_attrs is not None:
                attr_type = ns_attrs.get(attr_name)
                if attr_type is not None:
                    return attr_type
            known = _KNOWN_MODULE_ATTRS.get((obj.value, attr_name))
            if known is not None:
                return known
        obj_type = self.expr(obj)
        if obj_type:
            cls_path = self._find_class_path(obj_type)
            if cls_path:
                return self._collect_class_attrs_by_path(cls_path).get(attr_name)
        return None

    @staticmethod
    def _simple_string_value(node: cst.BaseExpression) -> str | None:
        if not isinstance(node, cst.SimpleString):
            return None
        try:
            import ast as _ast
            value = _ast.literal_eval(node.value)
        except Exception:
            return None
        return value if isinstance(value, str) else None

    def _typing_cast_type(self, call: cst.Call) -> str | None:
        if not call.args or call.args[0].keyword is not None:
            return None
        chain = _cst_attr_chain(call.func)
        is_cast = chain in {"cast", "typing.cast"}
        if not is_cast:
            for qn in self._ma.node2qnames.get(call.func) or ():
                if qn.name == "typing.cast":
                    is_cast = True
                    break
        if not is_cast:
            return None

        type_expr = call.args[0].value
        if isinstance(type_expr, cst.SimpleString):
            return self._simple_string_value(type_expr)
        if isinstance(type_expr, (cst.Name, cst.Attribute, cst.Subscript)):
            return _EMPTY_MODULE.code_for_node(type_expr)
        return None

    @staticmethod
    def _call_keyword(call: cst.Call, name: str) -> cst.BaseExpression | None:
        for arg in call.args:
            if arg.keyword is not None and arg.keyword.value == name:
                return arg.value
        return None

    def _is_argparse_parser_type(self, type_str: str | None) -> bool:
        if not type_str:
            return False
        return type_str.split("[", 1)[0].strip().endswith("ArgumentParser")

    def _argparse_dest_from_add_argument(self, call: cst.Call) -> str | None:
        dest_node = self._call_keyword(call, "dest")
        if dest_node is not None:
            return self._simple_string_value(dest_node)

        option_strings = [
            value for arg in call.args
            if arg.keyword is None
            for value in [self._simple_string_value(arg.value)]
            if value
        ]
        if not option_strings:
            return None
        for option in option_strings:
            if option.startswith("--"):
                return option[2:].replace("-", "_")
        first = option_strings[0]
        if first.startswith("-"):
            return first.lstrip("-").replace("-", "_") or None
        return first

    def _argparse_type_callable_return(self, call: cst.Call) -> str | None:
        type_node = self._call_keyword(call, "type")
        if type_node is None:
            return None
        if isinstance(type_node, cst.Name):
            path = self._resolve(type_node, self._ma, self._mname, local_vars=self._vars)
            if path is not None:
                sig = self._sigs.get(path)
                if sig is None:
                    elem = self._ua.path2elem.get(path)
                    if isinstance(elem, PythonFunction):
                        sig = elem.get_signature()
                if sig is not None and sig.returns is not None:
                    return _annot_to_str(sig.returns)
            # Common builtin converters. argparse stores the converted value.
            if type_node.value in {"str", "bytes", "int", "float", "bool"}:
                return type_node.value
        return None

    def _argparse_type_from_add_argument(self, call: cst.Call, parser_name: str | None = None) -> str | None:
        action_node = self._call_keyword(call, "action")
        action = self._simple_string_value(action_node) if action_node is not None else None
        if action in {"store_true", "store_false"}:
            return "bool"
        if action in {"append", "extend"}:
            elem_type = self._argparse_type_callable_return(call)
            return f"list[{elem_type}]" if elem_type is not None else None
        if action is not None:
            # store_const/count/append_const/custom actions are easy to get wrong.
            # Prefer no static hint over poisoning downstream inference.
            return None

        converted_type = self._argparse_type_callable_return(call)

        nargs_node = self._call_keyword(call, "nargs")
        nargs = self._simple_string_value(nargs_node) if nargs_node is not None else None
        if nargs is None and isinstance(nargs_node, cst.Attribute):
            chain = _cst_attr_chain(nargs_node)
            if chain in {"argparse.REMAINDER", "argparse.PARSER"}:
                return f"Sequence[{converted_type or 'str'}]"
        if nargs_node is not None and nargs is None:
            return None
        if nargs in {"*", "+"}:
            is_subparser = parser_name in self._argparse_subparser_parent if parser_name else False
            has_default = self._call_keyword(call, "default") is not None
            container = "Sequence" if has_default or is_subparser else "list"
            return f"{container}[{converted_type or 'str'}]"
        if nargs == "?":
            return f"{converted_type or 'str'} | None"
        if nargs is not None:
            return None
        if converted_type is not None:
            return converted_type
        if self._call_keyword(call, "type") is not None:
            # A custom converter controls the stored value. If its return type
            # is unknown, falling back to str poisons downstream callsites.
            return None

        # Positional arguments and plain options without a custom action/type are strings.
        has_option_string = any(
            (value := self._simple_string_value(arg.value)) is not None and value.startswith("-")
            for arg in call.args
            if arg.keyword is None
        )
        return "str" if has_option_string or call.args else None

    def _track_argparse_assign(self, target: cst.BaseExpression, value: cst.BaseExpression, inferred: str | None) -> None:
        if not isinstance(target, cst.Name):
            return
        name = target.value

        if isinstance(value, cst.Call):
            func = value.func
            if (
                isinstance(func, cst.Attribute)
                and isinstance(func.value, cst.Name)
                and isinstance(func.attr, cst.Name)
                and func.attr.value == "add_subparsers"
            ):
                parser_name = func.value.value
                if parser_name in self._argparse_parsers or self._is_argparse_parser_type(self._vars.get(parser_name)):
                    self._argparse_subparser_actions[name] = parser_name
            elif (
                isinstance(func, cst.Attribute)
                and isinstance(func.value, cst.Name)
                and isinstance(func.attr, cst.Name)
                and func.attr.value == "add_parser"
            ):
                parent = self._argparse_subparser_actions.get(func.value.value)
                if parent is not None:
                    self._argparse_subparser_parent[name] = parent
            elif isinstance(func, cst.Name) and func.value == "_add_cmd":
                # pre-commit-style helper: def _add_cmd(...): return subparsers.add_parser(...)
                if len(self._argparse_subparser_actions) == 1:
                    parent = next(iter(self._argparse_subparser_actions.values()))
                    self._vars[name] = "argparse.ArgumentParser"
                    self._argparse_parsers.add(name)
                    self._argparse_attrs_by_parser.setdefault(name, {})
                    self._argparse_subparser_parent[name] = parent

        if self._is_argparse_parser_type(inferred):
            self._argparse_parsers.add(name)
            self._argparse_attrs_by_parser.setdefault(name, {})

        if not isinstance(value, cst.Call):
            return
        func = value.func
        if not (
            isinstance(func, cst.Attribute)
            and isinstance(func.value, cst.Name)
            and isinstance(func.attr, cst.Name)
            and func.attr.value == "parse_args"
        ):
            return
        parser_name = func.value.value
        attrs = dict(self._argparse_attrs_by_parser.get(parser_name) or {})
        for subparser_name, parent_name in self._argparse_subparser_parent.items():
            if parent_name == parser_name:
                attrs.update(self._argparse_attrs_by_parser.get(subparser_name) or {})
        self._argparse_namespace_attrs[name] = attrs
        self._vars[name] = "argparse.Namespace"

    def _open_call_io_type(self, call: cst.Call) -> str | None:
        chain = _cst_attr_chain(call.func)
        if chain not in {"open", "builtins.open"}:
            return None

        mode_node = self._call_keyword(call, "mode")
        if mode_node is None and len(call.args) >= 2 and call.args[1].keyword is None:
            mode_node = call.args[1].value
        mode = self._simple_string_value(mode_node) if mode_node is not None else None
        if mode is not None and "b" in mode:
            return "typing.IO[bytes]"
        return "typing.IO[str]"

    def _with_context_as_type(self, call: cst.Call) -> str | None:
        chain = _cst_attr_chain(call.func)
        if chain in {"tempfile.TemporaryDirectory", "TemporaryDirectory"}:
            return "str"
        return self._open_call_io_type(call)

    def _track_argparse_add_argument(self, stmt: cst.BaseSmallStatement) -> None:
        if not isinstance(stmt, cst.Expr) or not isinstance(stmt.value, cst.Call):
            return
        call = stmt.value
        if self._track_known_argparse_helper_call(call):
            return
        func = call.func
        if not (
            isinstance(func, cst.Attribute)
            and isinstance(func.value, cst.Name)
            and isinstance(func.attr, cst.Name)
            and func.attr.value == "add_argument"
        ):
            return
        parser_name = func.value.value
        if parser_name not in self._argparse_parsers:
            parser_type = self._vars.get(parser_name)
            if not self._is_argparse_parser_type(parser_type):
                return
            self._argparse_parsers.add(parser_name)
        dest = self._argparse_dest_from_add_argument(call)
        arg_type = self._argparse_type_from_add_argument(call, parser_name)
        if dest and arg_type:
            self._argparse_attrs_by_parser.setdefault(parser_name, {})[dest] = arg_type

    def _track_known_argparse_helper_call(self, call: cst.Call) -> bool:
        if not isinstance(call.func, cst.Name):
            return False
        if not call.args or call.args[0].keyword is not None:
            return False
        parser_arg = call.args[0].value
        if not isinstance(parser_arg, cst.Name):
            return False
        parser_name = parser_arg.value
        parser_type = self._vars.get(parser_name)
        if parser_name not in self._argparse_parsers and not self._is_argparse_parser_type(parser_type):
            return False
        self._argparse_parsers.add(parser_name)

        helper_name = call.func.value
        attrs = self._argparse_attrs_by_parser.setdefault(parser_name, {})
        if helper_name == "_add_config_option":
            attrs["config"] = "str"
            return True
        if helper_name == "_add_hook_type_option":
            attrs["hook_types"] = "list[str] | None"
            return True
        if helper_name == "add_color_option":
            attrs["color"] = "bool"
            return True
        return False

    def _return_type_for_path(self, path: "ProjectPath") -> str | None:
        # annotated_sigs 우선, 없으면 path2elem에서 직접 조회 (원본 소스 annotation)
        sig = self._sigs.get(path)
        if sig is None:
            elem = self._ua.path2elem.get(path)
            if isinstance(elem, PythonFunction):
                sig = elem.get_signature()
        if sig is None or sig.returns is None:
            return None
        ret_s = _annot_to_str(sig.returns)
        if any(_strip_type_quotes(p).strip() in _SELF_TYPE_PARTS for p in _split_union_like(ret_s)):
            class_name = path.path.rsplit(".", 1)[0].rsplit(".", 1)[-1]
            if class_name:
                ret_s = _replace_self_type_with_class(ret_s, class_name)
        return ret_s

    def _infer_staticmethod_alias_call(self, class_name: str, attr_name: str) -> str | None:
        cls_path = self._find_class_path(class_name)
        if cls_path is None:
            return None
        ma = self._ua.mod2analysis.get(cls_path.module)
        if ma is None:
            return None

        def scan(block, parts: list[str]) -> str | None:
            target = parts[0]
            for stmt in block:
                if not isinstance(stmt, cst.ClassDef) or stmt.name.value != target:
                    continue
                if len(parts) > 1:
                    return scan(stmt.body.body, parts[1:])
                for cls_stmt in stmt.body.body:
                    if not isinstance(cls_stmt, cst.SimpleStatementLine):
                        continue
                    for small in cls_stmt.body:
                        if not isinstance(small, cst.Assign):
                            continue
                        if not any(isinstance(t.target, cst.Name) and t.target.value == attr_name for t in small.targets):
                            continue
                        value = small.value
                        if (isinstance(value, cst.Call)
                                and isinstance(value.func, cst.Name)
                                and value.func.value == "staticmethod"
                                and value.args
                                and isinstance(value.args[0].value, cst.Name)):
                            alias = value.args[0].value.value
                            return self._return_type_for_path(ProjectPath(cls_path.module, alias))
                return None
            return None

        return scan(ma.module.tree.body, cls_path.path.split("."))

    def _infer_call(self, func_expr: cst.BaseExpression) -> str | None:
        if isinstance(func_expr, cst.Name):
            obj_type = self._vars.get(func_expr.value)
            if obj_type:
                constructed = self._constructor_return_from_type_object(obj_type)
                if constructed is not None:
                    return constructed

        path = self._resolve(func_expr, self._ma, self._mname, local_vars=self._vars)
        if path:
            ret_s = self._return_type_for_path(path)
            if ret_s is not None:
                return ret_s

        if isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            ret_s = self._infer_staticmethod_alias_call(func_expr.value.value, func_expr.attr.value)
            if ret_s is not None:
                return ret_s
        for qn in self._ma.node2qnames.get(func_expr) or ():
            mod, sep, fn = qn.name.rpartition(".")
            if sep:
                known = _KNOWN_MODULE_CALLS.get((mod, fn))
                if known is not None:
                    return known
                if fn and fn[0].islower():
                    ret = _jedi_signature_call_return(qn.name) or _jedi_infer_call_return(qn.name)
                    if ret and " | " not in ret:
                        return ret
        if isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            obj_type = self._vars.get(func_expr.value.value)
            if obj_type:
                override = _EXTERNAL_RETURN_OVERRIDES.get((obj_type, func_expr.attr.value))
                if override is not None:
                    return override
        # 알려진 모듈 함수 테이블 (fast path)
        if isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            known = _KNOWN_MODULE_CALLS.get((func_expr.value.value, func_expr.attr.value))
            if known is not None:
                return known
        # os.path.join(...) 같은 2-depth 모듈 함수
        if isinstance(func_expr, cst.Attribute):
            chain = _cst_attr_chain(func_expr)
            if chain and "." in chain:
                mod, _, fn = chain.rpartition(".")
                known = _KNOWN_MODULE_CALLS.get((mod, fn))
                if known is not None:
                    return known
                # jedi fallback (main process, 소문자 함수만):
                # 생성자(대문자)는 아래 constructor pattern이 처리하므로 제외.
                # pre-compute 시점에 호출 → _jedi_return_cache에 저장,
                # worker는 CoW로 캐시를 읽기만 함.
                if fn and fn[0].islower():
                    ret = _jedi_signature_call_return(chain) or _jedi_infer_call_return(chain)
                    if ret and " | " not in ret:
                        return ret
        # constructor call: Foo() or module.Foo() → return type is the constructed type
        # (used to seed _vars so subsequent method calls can be resolved)
        chain = _cst_attr_chain(func_expr)
        if chain:
            last = chain.rsplit(".", 1)[-1]
            if last and last[0].isupper():
                for qn in self._ma.node2qnames.get(func_expr) or ():
                    if qn.name.rsplit(".", 1)[-1] == last:
                        return qn.name
                return chain
        return None

    def _find_class_path(self, type_str: str) -> "ProjectPath | None":
        """타입 이름으로 ProjectPath 찾기.

        path2elem에는 클래스 자체가 없고 멤버(Visitor.__init__ 등)만 있으므로,
        직접 멤버를 통해 클래스 경로를 역추적한다.
        """
        name = type_str.split("[")[0].split(".")[-1]
        for path in self._ua.path2elem:
            parts = path.path.split(".")
            if len(parts) == 2 and parts[0] == name:
                return ProjectPath(path.module, name)
        return None

    def _collect_class_attrs_by_path(self, cls_path: "ProjectPath") -> dict[str, str]:
        """클래스 attrs 수집: class-body AnnAssign + path2elem의 PythonVariable.

        path2elem에는 __init__ body의 self.attr: type = val 도 포함됨
        (usage_analysis.visit_AnnAssign 수정 이후).
        """
        ma = self._ua.mod2analysis.get(cls_path.module)
        if ma is None:
            return {}
        parts = cls_path.path.split(".")

        # __init__ body의 self.attr = expr 를 올바르게 평가하려면
        # __init__ 파라미터 annotation이 _vars에 있어야 한다.
        # 현재 함수의 _vars가 아닐 수 있으므로 임시 교체.
        saved_vars = self._vars
        init_path = ProjectPath(cls_path.module, cls_path.path + ".__init__")
        init_func = self._ua.path2elem.get(init_path)
        if isinstance(init_func, PythonFunction):
            sig = init_func.get_signature()
            self._vars = {
                n: _annot_to_str(a) for n, a in sig.params.items() if a is not None
            }
        attrs = self._scan_class_in_block(ma.module.tree.body, parts)
        self._vars = saved_vars

        # path2elem에서 PythonVariable 추가 수집 (e.g. __init__ body AnnAssign)
        cls_prefix = cls_path.path + "."
        for path, elem in self._ua.path2elem.items():
            if path.module != cls_path.module:
                continue
            if not path.path.startswith(cls_prefix):
                continue
            attr_part = path.path[len(cls_prefix):]
            if "." in attr_part:  # nested class/method — skip
                continue
            if not isinstance(elem, PythonVariable):
                continue
            if attr_part in attrs:  # class-body annotation takes priority
                continue
            sig = elem.get_signature()
            if sig.annot is not None:
                attrs[attr_part] = _annot_to_str(sig.annot)

        return attrs

    def _scan_class_in_block(
        self, block: Sequence[BaseCompoundStatement | SimpleStatementLine] | Sequence[BaseSmallStatement] | Sequence[BaseStatement], name_parts: list[str]
    ) -> dict[str, str]:
        """block(statement sequence) 에서 name_parts 경로의 클래스 body AnnAssign을 재귀 탐색."""
        target_name = name_parts[0]
        for stmt in block:
            if not isinstance(stmt, cst.ClassDef):
                continue
            if stmt.name.value != target_name:
                continue
            if len(name_parts) == 1:
                # 찾음 — (1) class-body AnnAssign 수집
                attrs: dict[str, str] = {}
                for cls_stmt in stmt.body.body:
                    if not isinstance(cls_stmt, cst.SimpleStatementLine):
                        continue
                    for s in cls_stmt.body:
                        if isinstance(s, cst.AnnAssign) and isinstance(s.target, cst.Name):
                            attrs[s.target.value] = _annot_to_str(s.annotation)
                # (2) 모든 메서드 body에서 self.attr 패턴 추론
                #   a) __init__: self.attr = <literal>
                #   b) 모든 메서드: self.a, self.b = func_call()  → return type tuple 언패킹
                #      (annotated function만 대상 — 리턴 타입을 알아야 언패킹 가능)
                for cls_stmt in stmt.body.body:
                    if not isinstance(cls_stmt, cst.FunctionDef):
                        continue
                    is_init = cls_stmt.name.value == "__init__"
                    for method_stmt in cls_stmt.body.body:
                        if not isinstance(method_stmt, cst.SimpleStatementLine):
                            continue
                        for s in method_stmt.body:
                            if not isinstance(s, cst.Assign):
                                continue
                            for tgt in s.targets:
                                t = tgt.target
                                # a) self.attr = expr (모든 메서드) — Union으로 누적
                                if (isinstance(t, cst.Attribute)
                                        and isinstance(t.value, cst.Name)
                                        and t.value.value == "self"
                                        and isinstance(t.attr, cst.Name)):
                                    attr_name = t.attr.value
                                    inferred = self.expr(s.value)
                                    if inferred:
                                        existing = attrs.get(attr_name)
                                        if existing is None:
                                            attrs[attr_name] = inferred
                                        elif inferred not in existing.split(" | "):
                                            attrs[attr_name] = existing + " | " + inferred
                                # b) self.a, self.b = func_call()  (모든 메서드)
                                elif (isinstance(t, cst.Tuple)
                                      and isinstance(s.value, cst.Call)):
                                    ret = self._infer_call(s.value.func)
                                    if not ret:
                                        continue
                                    m = re.match(r'^tuple\[(.+)\]$', ret, re.IGNORECASE)
                                    if not m:
                                        continue
                                    type_args = _split_type_args(m.group(1))
                                    for i, el in enumerate(t.elements):
                                        inner = el.value
                                        if (isinstance(inner, cst.Attribute)
                                                and isinstance(inner.value, cst.Name)
                                                and inner.value.value == "self"
                                                and isinstance(inner.attr, cst.Name)):
                                            aname = inner.attr.value
                                            if i < len(type_args):
                                                inferred = type_args[i].strip()
                                                existing = attrs.get(aname)
                                                if existing is None:
                                                    attrs[aname] = inferred
                                                elif inferred not in existing.split(" | "):
                                                    attrs[aname] = existing + " | " + inferred
                return attrs
            else:
                return self._scan_class_in_block(stmt.body.body, name_parts[1:])
        return {}

    def _isinstance_type_str(self, node: cst.BaseExpression) -> str | None:
        return _isinstance_type_str(node)

    @staticmethod
    def _block_always_exits(block: cst.IndentedBlock) -> bool:
        """블록의 마지막 문장이 반드시 return/raise로 끝나는지 확인.
        early-return guard 패턴 감지용: then-branch가 항상 exit하면
        post-if 상태는 else-branch만 반영해야 한다."""
        if not block.body:
            return False
        last = block.body[-1]
        if isinstance(last, cst.SimpleStatementLine):
            for s in last.body:
                if isinstance(s, (cst.Return, cst.Raise)):
                    return True
        return False

    @staticmethod
    def _parse_condition(
        test: cst.BaseExpression,
    ) -> tuple[dict[str, tuple], dict[str, tuple]]:
        """if-test를 파싱해 (then_actions, else_actions) 반환.

        Action: {var: ("set", type)} or {var: ("remove", type)}
          "set"    → self._vars[var] = type
          "remove" → union에서 type 제거

        지원 패턴:
          isinstance(x, T)  → then: set x=T,     else: remove T from x
          x is None         → then: set x=None,  else: remove None from x
          x is not None     → then: remove None from x, else: set x=None
          if x:             → then: remove None from x, else: (no change)
          if not x:         → then: (no change),  else: remove None from x
        """
        # isinstance(x, T)
        if (isinstance(test, cst.Call)
                and isinstance(test.func, cst.Name)
                and test.func.value == "isinstance"):
            args = test.args
            if len(args) >= 2 and isinstance(args[0].value, cst.Name):
                var = args[0].value.value
                t = _isinstance_type_str(args[1].value)
                if var and t:
                    return ({var: ("set", t)}, {var: ("remove", t)})

        # issubclass(cls, T) → cls is a type object constructing T
        if (isinstance(test, cst.Call)
                and isinstance(test.func, cst.Name)
                and test.func.value == "issubclass"):
            args = test.args
            if len(args) >= 2 and isinstance(args[0].value, cst.Name):
                var = args[0].value.value
                t = _isinstance_type_str(args[1].value)
                if var and t:
                    return ({var: ("set", f"type[{t}]")}, {})

        # x is None  /  x is not None
        if isinstance(test, cst.Comparison) and len(test.comparisons) == 1:
            comp = test.comparisons[0]
            if (isinstance(comp.comparator, cst.Name)
                    and comp.comparator.value == "None"
                    and isinstance(test.left, cst.Name)):
                var = test.left.value
                if isinstance(comp.operator, cst.Is):
                    return ({var: ("set", "None")}, {var: ("remove", "None")})
                if isinstance(comp.operator, cst.IsNot):
                    return ({var: ("remove", "None")}, {var: ("set", "None")})

        # if x:  (truthy → not None)
        if isinstance(test, cst.Name):
            var = test.value
            return ({var: ("remove", "None")}, {})

        # if not x:  (falsy → else is truthy → not None)
        if (isinstance(test, cst.UnaryOperation)
                and isinstance(test.operator, cst.Not)
                and isinstance(test.expression, cst.Name)):
            var = test.expression.value
            return ({}, {var: ("remove", "None")})

        # if x and y and z:  → then_actions은 모든 sub-조건의 합집합
        # else_actions는 disjunction이라 복잡하므로 빈 dict 반환
        if isinstance(test, cst.BooleanOperation) and isinstance(test.operator, cst.And):
            left_then, _ = _LocalInferrer._parse_condition(test.left)
            right_then, _ = _LocalInferrer._parse_condition(test.right)
            merged = {**left_then, **right_then}
            return merged, {}

        return {}, {}

    def _apply_actions(self, actions: dict[str, tuple]) -> None:
        """then_actions / else_actions를 self._vars에 적용."""
        for var, action in actions.items():
            op, t = action
            if op == "set":
                self._vars[var] = t
            elif op == "remove":
                if var in self._vars:
                    remaining = _remove_from_union(self._vars[var], t)
                    if remaining:
                        self._vars[var] = remaining
                    else:
                        self._vars.pop(var, None)

    def _parse_self_attr_condition(
        self, test: cst.BaseExpression
    ) -> tuple[dict[str, tuple], dict[str, tuple]]:
        """if self.attr is None / is not None narrowing actions."""
        if not (isinstance(test, cst.Comparison) and len(test.comparisons) == 1):
            return {}, {}
        if not (isinstance(test.left, cst.Attribute)
                and isinstance(test.left.value, cst.Name)
                and test.left.value.value == "self"
                and isinstance(test.left.attr, cst.Name)):
            return {}, {}
        comp = test.comparisons[0]
        if not (isinstance(comp.comparator, cst.Name) and comp.comparator.value == "None"):
            return {}, {}
        attr = test.left.attr.value
        if isinstance(comp.operator, cst.Is):
            return ({attr: ("set", "None")}, {attr: ("remove", "None")})
        if isinstance(comp.operator, cst.IsNot):
            return ({attr: ("remove", "None")}, {attr: ("set", "None")})
        return {}, {}

    def _apply_self_attr_actions(self, actions: dict[str, tuple]) -> None:
        for attr, action in actions.items():
            op, t = action
            if op == "set":
                self._self_attr_locals[attr] = t
            elif op == "remove":
                current = self._self_attr_locals.get(attr) or self._class_attrs.get(attr)
                if current:
                    remaining = _remove_from_union(current, t)
                    if remaining:
                        self._self_attr_locals[attr] = remaining
                    else:
                        self._self_attr_locals.pop(attr, None)

    def expr_at_call(self, node: cst.BaseExpression, call_id: int) -> str | None:
        """특정 Call 노드 시점의 vars snapshot으로 expr를 평가."""
        snap = self._call_vars.get(call_id)
        if snap is None:
            return self.expr(node)
        saved_vars, self._vars = self._vars, snap
        saved_sa = self._self_attr_locals
        self._self_attr_locals = self._call_self_attrs.get(call_id, saved_sa)
        result = self.expr(node)
        self._vars = saved_vars
        self._self_attr_locals = saved_sa
        return result

    # ── body walker ─────────────────────────────────────────────────────────��

    def _snap_calls(self, stmt: cst.BaseStatement) -> None:
        """stmt 내 최상위 Call 노드(복합문 바디 제외)에 현재 vars를 snapshot.
        If/For/While 등 바디 안 Call은 해당 분기를 walk할 때 따로 snapshot됨."""

        class _Snapper(cst.CSTVisitor):
            def __init__(s) -> None:
                s.calls: list[cst.Call] = []

            def visit_Call(s, node: cst.Call) -> None:
                s.calls.append(node)

            def visit_If(s, _) -> bool:          return False
            def visit_For(s, _) -> bool:         return False
            def visit_While(s, _) -> bool:       return False
            def visit_With(s, _) -> bool:        return False
            def visit_Try(s, _) -> bool:         return False
            def visit_FunctionDef(s, _) -> bool: return False

        snapper = _Snapper()
        stmt.visit(snapper)
        snap = dict(self._vars)
        snap_sa = dict(self._self_attr_locals)
        for call in snapper.calls:
            self._call_vars[id(call)] = snap
            self._call_self_attrs[id(call)] = snap_sa

    def _walk(self, block: cst.IndentedBlock) -> None:
        for stmt in block.body:
            self._snap_calls(stmt)
            self._walk_stmt(stmt)

    @staticmethod
    def _except_type_str(node: cst.BaseExpression | None) -> str | None:
        """Return the caught exception type for ``except T as e`` bindings."""
        if node is None:
            return None
        if isinstance(node, (cst.Name, cst.Attribute)):
            return _EMPTY_MODULE.code_for_node(node)
        if isinstance(node, cst.Tuple):
            parts: list[str] = []
            for elem in node.elements:
                value = elem.value
                if isinstance(value, (cst.Name, cst.Attribute)):
                    parts.append(_EMPTY_MODULE.code_for_node(value))
                else:
                    return None
            return " | ".join(dict.fromkeys(parts)) if parts else None
        return None

    @staticmethod
    def _merge_var_snapshots(
        snapshots: list[dict[str, str]],
        fallback: dict[str, str],
    ) -> dict[str, str]:
        if not snapshots:
            return dict(fallback)
        merged: dict[str, str] = {}
        for key in set(fallback) | set().union(*(set(s) for s in snapshots)):
            parts: list[str] = []
            valid = True
            for snap in snapshots:
                value = snap.get(key, fallback.get(key))
                if value is None or value == _ASSIGNED_UNKNOWN:
                    valid = False
                    break
                parts.extend(p for p in value.split(" | ") if p)
            if valid and parts:
                merged[key] = " | ".join(dict.fromkeys(parts))
        return merged

    def _walk_stmt(self, stmt: cst.BaseStatement) -> None:
        match stmt:
            case cst.SimpleStatementLine(body=stmts):
                for s in stmts:
                    self._walk_small(s)

            case cst.If(test=test, body=then_body, orelse=orelse):
                saved = dict(self._vars)
                saved_sa = dict(self._self_attr_locals)

                then_actions, else_actions = self._parse_condition(test)
                then_sa_actions, else_sa_actions = self._parse_self_attr_condition(test)
                self._apply_actions(then_actions)
                self._apply_self_attr_actions(then_sa_actions)

                # if-test 안의 call을 narrowed vars로 snapshot (예: if x and f(x):)
                class _TestCallSnapper(cst.CSTVisitor):
                    def __init__(s) -> None:
                        s.calls: list[cst.Call] = []
                    def visit_Call(s, node: cst.Call) -> None:
                        s.calls.append(node)
                    def visit_FunctionDef(s, _) -> bool:
                        return False
                _tcs = _TestCallSnapper()
                test.visit(_tcs)
                _test_snap = dict(self._vars)
                _test_sa_snap = dict(self._self_attr_locals)
                for _tc in _tcs.calls:
                    self._call_vars.setdefault(id(_tc), _test_snap)
                    self._call_self_attrs.setdefault(id(_tc), _test_sa_snap)

                self._walk(then_body)
                then_vars = dict(self._vars)
                then_sa = dict(self._self_attr_locals)
                then_exits = self._block_always_exits(then_body)

                self._vars = dict(saved)
                self._self_attr_locals = dict(saved_sa)
                self._apply_actions(else_actions)
                self._apply_self_attr_actions(else_sa_actions)
                if orelse is not None:
                    if isinstance(orelse, cst.If):
                        self._walk_stmt(orelse)
                    else:  # cst.Else
                        self._walk(orelse.body)
                else_vars = dict(self._vars)
                else_sa = dict(self._self_attr_locals)

                if then_exits:
                    # then-branch가 항상 return/raise → post-if는 else 상태만
                    self._vars = else_vars
                    self._self_attr_locals = else_sa
                else:
                    # 일반 if → then/else union
                    merged: dict[str, str] = {}
                    for k in set(then_vars) | set(else_vars):
                        tv, ev = then_vars.get(k), else_vars.get(k)
                        if tv == _ASSIGNED_UNKNOWN or ev == _ASSIGNED_UNKNOWN:
                            continue
                        # 재할당 없는 브랜치는 if 이전 값으로 보완.
                        # 여전히 None이면 그 브랜치에서 타입 불명 → skip.
                        if tv is None:
                            tv = saved.get(k)
                        if ev is None:
                            ev = saved.get(k)
                        if tv is None or ev is None:
                            continue
                        parts = []
                        for v in (tv, ev):
                            parts.extend(v.split(" | "))
                        unique = list(dict.fromkeys(p for p in parts if p))
                        if unique:
                            merged[k] = " | ".join(unique)
                    self._vars = merged

                    merged_sa: dict[str, str] = {}
                    for k in set(then_sa) | set(else_sa):
                        tv, ev = then_sa.get(k), else_sa.get(k)
                        if tv is None:
                            tv = saved_sa.get(k)
                        if ev is None:
                            ev = saved_sa.get(k)
                        if tv is None or ev is None:
                            continue
                        parts = []
                        for v in (tv, ev):
                            parts.extend(v.split(" | "))
                        unique = list(dict.fromkeys(p for p in parts if p))
                        if unique:
                            merged_sa[k] = " | ".join(unique)
                    self._self_attr_locals = merged_sa

            case cst.For(target=target, iter=iter_expr, body=body):
                iter_t = self.expr(iter_expr)
                elem_t = _container_elem_type(iter_t) if iter_t else None
                if elem_t:
                    self._assign_target(target, elem_t)
                self._walk(body)

            case cst.With(items=items, body=body):
                for item in items:
                    asname = item.asname
                    if asname and isinstance(asname.name, cst.Name):
                        if isinstance(item.item, cst.Call):
                            as_type = self._with_context_as_type(item.item)
                            if as_type is not None:
                                self._vars[asname.name.value] = as_type
                self._walk(body)

            case cst.Try(body=body, handlers=handlers, orelse=orelse, finalbody=final):
                saved_vars = dict(self._vars)
                saved_sa = dict(self._self_attr_locals)

                self._vars = dict(saved_vars)
                self._self_attr_locals = dict(saved_sa)
                self._walk(body)
                if orelse:
                    self._walk(orelse.body)
                branch_vars = [dict(self._vars)]
                branch_self_attrs = [dict(self._self_attr_locals)]

                for h in handlers:
                    self._vars = dict(saved_vars)
                    self._self_attr_locals = dict(saved_sa)
                    exc_name = (
                        h.name.name.value
                        if h.name is not None and isinstance(h.name.name, cst.Name)
                        else None
                    )
                    exc_type = self._except_type_str(h.type)
                    if exc_name and exc_type:
                        self._vars[exc_name] = exc_type
                    self._walk(h.body)
                    if exc_name and exc_type and exc_name not in saved_vars:
                        self._vars.pop(exc_name, None)
                    elif exc_name and exc_type and exc_name in saved_vars:
                        self._vars[exc_name] = saved_vars[exc_name]
                    branch_vars.append(dict(self._vars))
                    branch_self_attrs.append(dict(self._self_attr_locals))

                self._vars = self._merge_var_snapshots(branch_vars, saved_vars)
                self._self_attr_locals = self._merge_var_snapshots(branch_self_attrs, saved_sa)
                if final:
                    self._walk(final.body)

            case cst.While(body=body) | cst.FunctionDef(body=body):
                self._walk(body)

    def _walk_small(self, stmt: cst.BaseSmallStatement) -> None:
        match stmt:
            case cst.Assign(targets=targets, value=value):
                t = self.expr(value)
                constructor_t = self._constructor_return_expr_type(value)
                for target in targets:
                    if t:
                        self._assign_target(target.target, t)
                        if constructor_t and isinstance(target.target, cst.Name):
                            self._constructor_return_vars[target.target.value] = constructor_t
                    else:
                        # Mark each assigned name as "assigned but type unknown".
                        # This prevents _apply_actions-seeded values from surviving the merge.
                        self._mark_unknown(target.target)
                    self._track_argparse_assign(target.target, value, t)

            case cst.Expr():
                self._track_argparse_add_argument(stmt)

            case cst.AnnAssign(target=target, annotation=annot, value=value):
                # annotation이 있으면 우선 사용, 없으면 value에서 추론
                if isinstance(target, cst.Name):
                    t = _annot_to_str(annot) if annot else (self.expr(value) if value else None)
                    if t:
                        self._vars[target.value] = t

            case cst.Return(value=value):
                if value is None:
                    self._return_types.append("None")
                    self._heuristic_return_types.append(None)
                    self._constructor_return_types.append(None)
                else:
                    if isinstance(value, cst.BooleanOperation) and self._is_bool_expr(value):
                        self._return_types.append("bool")
                        self._constructor_return_types.append(None)
                    else:
                        self._return_types.append(self.expr(value))
                        self._constructor_return_types.append(self._constructor_return_expr_type(value))
                    self._heuristic_return_types.append(self._known_module_call_type(value))

            case cst.Assert(test=test):
                # 지역변수 narrowing (기존 메커니즘)
                then_actions, _ = self._parse_condition(test)
                self._apply_actions(then_actions)
                # self.attr is not None / self.attr is None 패턴
                self._narrow_self_attr(test)

    def _assign_target(self, target: cst.BaseExpression, t: str) -> None:
        match target:
            case cst.Name(value=name):
                self._vars[name] = t
            case cst.Attribute(value=cst.Name(value="self"), attr=cst.Name(value=attr_name)):
                self._self_attr_locals[attr_name] = t
            case cst.Tuple(elements=elems) | cst.List(elements=elems):
                # 언패킹: tuple[A, B] → A, B 각각
                elem_types = _split_type_args(
                    re.sub(r"^tuple\[(.+)\]$", r"\1", t, flags=re.IGNORECASE)
                ) if re.match(r"tuple\[", t, re.IGNORECASE) else []
                for i, el in enumerate(elems):
                    inner = el.value if hasattr(el, "value") else el
                    sub_t = elem_types[i] if i < len(elem_types) else t.split(" | ")[0]
                    self._assign_target(inner, sub_t)

    def _narrow_self_attr(self, test: cst.BaseExpression) -> None:
        """assert self.attr is not None / assert self.attr is None 처리.

        _class_attrs에서 직접 None을 제거하거나 설정한다.
        """
        if not (isinstance(test, cst.Comparison) and len(test.comparisons) == 1):
            return
        comp = test.comparisons[0]
        if not (isinstance(comp.comparator, cst.Name) and comp.comparator.value == "None"):
            return
        if not (isinstance(test.left, cst.Attribute)
                and isinstance(test.left.value, cst.Name)
                and test.left.value.value == "self"
                and isinstance(test.left.attr, cst.Name)):
            return
        attr = test.left.attr.value
        if isinstance(comp.operator, cst.IsNot):
            if attr in self._class_attrs:
                remaining = _remove_from_union(self._class_attrs[attr], "None")
                if remaining:
                    self._class_attrs[attr] = remaining
                else:
                    self._class_attrs.pop(attr, None)
        elif isinstance(comp.operator, cst.Is):
            self._class_attrs[attr] = "None"

    def _mark_unknown(self, target: cst.BaseExpression) -> None:
        """RHS 타입 미추론 시 target의 각 Name을 _ASSIGNED_UNKNOWN으로 마킹."""
        match target:
            case cst.Name(value=name):
                self._vars[name] = _ASSIGNED_UNKNOWN
            case cst.Tuple(elements=elems) | cst.List(elements=elems):
                for el in elems:
                    inner = el.value if hasattr(el, "value") else el
                    self._mark_unknown(inner)


class _NoneCheckCollector(cst.CSTVisitor):
    """
    함수 본문에서 None 관련 검사 패턴을 수집.

    explicit_none_checked: `x is None` / `x is not None` — 명시적 None 비교.
    truthy_none_checked:   `if x:` / `if not x:` — truthy 검사 (empty string check일 수 있음).
    none_checked:          두 집합의 합집합 (하위 호환).
    """

    def __init__(self) -> None:
        self.explicit_none_checked: list[str] = []  # x is None / x is not None
        self.truthy_none_checked: list[str] = []    # if x: / if not x:

    @property
    def none_checked(self) -> list[str]:
        return self.explicit_none_checked + self.truthy_none_checked

    def visit_If(self, node: cst.If) -> bool:
        explicit, truthy = self._extract_none_checked_var(node.test)
        if explicit:
            self.explicit_none_checked.append(explicit)
        if truthy:
            self.truthy_none_checked.append(truthy)
        return True

    def visit_IfExp(self, node: cst.IfExp) -> bool:
        """삼항 연산자: `x if cond else y` 의 cond도 감지."""
        explicit, truthy = self._extract_none_checked_var(node.test)
        if explicit:
            self.explicit_none_checked.append(explicit)
        if truthy:
            self.truthy_none_checked.append(truthy)
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    @staticmethod
    def _extract_none_checked_var(
        test: cst.BaseExpression,
    ) -> tuple[str | None, str | None]:
        """(explicit_var, truthy_var) 반환. 해당 없으면 None."""
        # x is None  /  x is not None — 명시적 None 비교
        if isinstance(test, cst.Comparison) and len(test.comparisons) == 1:
            comp = test.comparisons[0]
            if (isinstance(comp.operator, (cst.Is, cst.IsNot))
                    and isinstance(comp.comparator, cst.Name)
                    and comp.comparator.value == "None"
                    and isinstance(test.left, cst.Name)):
                return test.left.value, None
        # if x:
        if isinstance(test, cst.Name):
            return None, test.value
        # if not x:
        if (isinstance(test, cst.UnaryOperation)
                and isinstance(test.operator, cst.Not)
                and isinstance(test.expression, cst.Name)):
            return None, test.expression.value
        return None, None


class _IsinstanceIfCollector(cst.CSTVisitor):
    """
    else 분기가 없는 if 문의 test가 순수 isinstance(x, T)인 경우 수집.
    - 가드 패턴(body가 break/continue/return/raise 단일문)이면 hint_only로 분류.
    - compound 조건(and/or)의 isinstance는 _AllIsinstanceCollector가 처리.
    """

    def __init__(self) -> None:
        self.inferences: list[tuple[str, str]] = []       # direct
        self.hints:      list[tuple[str, str]] = []        # hint_only (가드 패턴)

    def visit_If(self, node: cst.If) -> bool:
        if node.orelse is None:
            var, t = self._extract(node.test)
            if var and t:
                if self._is_guard_body(node.body):
                    self.hints.append((var, t))
                else:
                    self.inferences.append((var, t))
        return True  # 중첩 If도 방문

    @staticmethod
    def _is_guard_body(body: cst.BaseSuite) -> bool:
        """body가 break/continue/return/raise 단일문이면 가드 패턴."""
        if not isinstance(body, cst.IndentedBlock):
            return False
        stmts = body.body
        if len(stmts) != 1:
            return False
        stmt = stmts[0]
        if isinstance(stmt, cst.SimpleStatementLine):
            smalls = stmt.body
            if len(smalls) == 1 and isinstance(smalls[0], (cst.Break, cst.Continue, cst.Return, cst.Raise)):
                return True
        return False

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    @staticmethod
    def _extract(test: cst.BaseExpression) -> tuple[str | None, str | None]:
        if not (isinstance(test, cst.Call)
                and isinstance(test.func, cst.Name)
                and test.func.value == "isinstance"):
            return None, None
        args = test.args
        if len(args) < 2 or not isinstance(args[0].value, cst.Name):
            return None, None
        return args[0].value.value, _isinstance_type_str(args[1].value)


class _ValidationGuardCollector(cst.CSTVisitor):
    """Collect input-domain validation guards.

    Positive accept guards such as ``if isinstance(x, bytes): return`` and
    negative reject guards such as ``if not isinstance(x, str): raise TypeError``
    both describe legal input types for ``x``.  Only TypeError raises are
    treated as negative reject guards to avoid over-reading arbitrary control
    flow.
    """

    def __init__(self) -> None:
        self.inferences: list[tuple[str, str]] = []

    def visit_If(self, node: cst.If) -> bool:
        var, t = _IsinstanceIfCollector._extract(node.test)
        if var and t and self._is_return_guard_body(node.body):
            self.inferences.append((var, t))

        if self._is_return_guard_body(node.body):
            self.inferences.extend(self._extract_accept_guard_types(node.test))

        var, t = self._extract_negative_isinstance(node.test)
        if var and t and self._is_type_error_raise_body(node.body):
            self.inferences.append((var, t))
        return True

    def visit_IfExp(self, node: cst.IfExp) -> bool:
        var, t = _IsinstanceIfCollector._extract(node.test)
        if var and t and isinstance(node.body, cst.Name) and node.body.value == var:
            self.inferences.append((var, t))
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    @staticmethod
    def _extract_negative_isinstance(test: cst.BaseExpression) -> tuple[str | None, str | None]:
        if not (
            isinstance(test, cst.UnaryOperation)
            and isinstance(test.operator, cst.Not)
        ):
            return None, None
        return _IsinstanceIfCollector._extract(test.expression)

    @staticmethod
    def _extract_accept_guard_types(test: cst.BaseExpression) -> list[tuple[str, str]]:
        """Extract accepted input types from ``if A or B: return`` guards."""
        if isinstance(test, cst.BooleanOperation) and isinstance(test.operator, cst.Or):
            return [
                * _ValidationGuardCollector._extract_accept_guard_types(test.left),
                * _ValidationGuardCollector._extract_accept_guard_types(test.right),
            ]

        var, type_str = _IsinstanceIfCollector._extract(test)
        if var and type_str:
            return [(var, type_str)]

        if isinstance(test, cst.Comparison) and len(test.comparisons) == 1:
            comp = test.comparisons[0]
            if (
                isinstance(comp.operator, cst.Is)
                and isinstance(test.left, cst.Name)
                and isinstance(comp.comparator, cst.Name)
                and comp.comparator.value == "None"
            ):
                return [(test.left.value, "None")]

        return []

    @staticmethod
    def _is_return_guard_body(body: cst.BaseSuite) -> bool:
        if not isinstance(body, cst.IndentedBlock) or len(body.body) != 1:
            return False
        stmt = body.body[0]
        return (
            isinstance(stmt, cst.SimpleStatementLine)
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], cst.Return)
        )

    @staticmethod
    def _is_type_error_raise_body(body: cst.BaseSuite) -> bool:
        if not isinstance(body, cst.IndentedBlock) or len(body.body) != 1:
            return False
        stmt = body.body[0]
        if not (isinstance(stmt, cst.SimpleStatementLine) and len(stmt.body) == 1):
            return False
        small = stmt.body[0]
        if not isinstance(small, cst.Raise) or small.exc is None:
            return False
        exc = small.exc
        if isinstance(exc, cst.Call):
            exc = exc.func
        if isinstance(exc, cst.Name):
            return exc.value == "TypeError"
        if isinstance(exc, cst.Attribute) and isinstance(exc.attr, cst.Name):
            return exc.attr.value == "TypeError"
        return False


class _AllIsinstanceCollector(cst.CSTVisitor):
    """함수 본문 전체에서 isinstance(x, T) 호출을 재귀적으로 수집 (compound 조건 포함).

    if isinstance(x, A) and isinstance(x, B): ... 처럼 compound 조건 안의 isinstance도 잡음.
    수집된 타입은 hint_only union으로 사용.
    """

    def __init__(self) -> None:
        self.inferences: list[tuple[str, str]] = []  # (var_name, type_str)
        self._boolean_depth = 0
        self._not_depth = 0

    def visit_BooleanOperation(self, node: cst.BooleanOperation) -> bool:
        self._boolean_depth += 1
        return True

    def leave_BooleanOperation(self, node: cst.BooleanOperation) -> None:
        self._boolean_depth -= 1

    def visit_UnaryOperation(self, node: cst.UnaryOperation) -> bool:
        if isinstance(node.operator, cst.Not):
            self._not_depth += 1
        return True

    def leave_UnaryOperation(self, node: cst.UnaryOperation) -> None:
        if isinstance(node.operator, cst.Not):
            self._not_depth -= 1

    def visit_Call(self, node: cst.Call) -> bool:
        # ``a and isinstance(x, T)`` only narrows inside that branch; it is not
        # evidence that the parameter domain is T.  Keep negative normalization
        # checks such as ``x is not None and not isinstance(x, (set, dict))``.
        if self._boolean_depth and not self._not_depth:
            return True
        var, t = _IsinstanceIfCollector._extract(node)
        if var and t:
            self.inferences.append((var, t))
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _VarReassignChecker(cst.CSTVisitor):
    """함수 본문에서 특정 변수가 Assign의 target으로 쓰이는지 검사."""

    def __init__(self, var: str) -> None:
        self.var = var
        self.found = False

    def visit_Assign(self, node: cst.Assign) -> None:
        for t in node.targets:
            if isinstance(t.target, cst.Name) and t.target.value == self.var:
                self.found = True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _IsinstanceWithElseCollector(cst.CSTVisitor):
    """isinstance(x, T) + else 분기에서 x = literal 할당이 있는 경우 수집.

    → x: T | T_else 로 직접 annotation 가능.
    """

    def __init__(self) -> None:
        self.inferences: list[tuple[str, str]] = []

    def visit_If(self, node: cst.If) -> bool:
        if node.orelse is None:
            return True  # no-else는 _IsinstanceIfCollector 담당
        var, t = _IsinstanceIfCollector._extract(node.test)
        if not var or not t:
            return True
        if not isinstance(node.orelse, cst.Else):
            return True  # elif 체인은 스킵
        for stmt in node.orelse.body.body:
            else_t = self._extract_assign_type(stmt, var)
            if else_t:
                self.inferences.append((var, f"{t} | {else_t}"))
                break
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    @staticmethod
    def _extract_assign_type(stmt: cst.BaseStatement, var: str) -> str | None:
        """stmt가 `var = literal` 형태이면 literal 타입 반환."""
        if not isinstance(stmt, cst.SimpleStatementLine):
            return None
        for s in stmt.body:
            if not isinstance(s, cst.Assign) or len(s.targets) != 1:
                continue
            if (isinstance(s.targets[0].target, cst.Name)
                    and s.targets[0].target.value == var):
                return _expr_literal_type(s.value)
        return None


class _IsinstanceElseReceiverCollector(cst.CSTVisitor):
    """Collect isinstance(x, T) plus receiver evidence in the else branch.

    Example: ``if isinstance(x, int): ... else: x.indices(...)`` means the
    parameter domain includes both ``int`` and ``slice``.
    """

    def __init__(self) -> None:
        self.inferences: list[tuple[str, str]] = []

    def visit_If(self, node: cst.If) -> bool:
        if node.orelse is None or not isinstance(node.orelse, cst.Else):
            return True
        var, t = _IsinstanceIfCollector._extract(node.test)
        if not var or not t:
            return True

        collector = _ReceiverMethodConstraintCollector()
        node.orelse.body.visit(collector)
        else_types = [typ for name, typ in collector.constraints if name == var]
        if else_types:
            members = [t, *else_types]
            self.inferences.append((var, " | ".join(dict.fromkeys(members))))
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _IsinstanceGuardedVarCollector(cst.CSTVisitor):
    """else가 있는 isinstance(x, T) if-else에서 narrowed된 변수 집합 수집.

    이런 변수는 if 분기에서 T로 좁혀지지만 else 분기에서 타입을 알 수 없으므로
    전체 파라미터 타입은 Any. callee 기반 추론에서 제외해야 함.
    """

    def __init__(self) -> None:
        self.guarded: set[str] = set()

    def visit_If(self, node: cst.If) -> bool:
        if node.orelse is not None:
            var, t = _IsinstanceIfCollector._extract(node.test)
            if var and t:
                self.guarded.add(var)
        return True

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _ReceiverMethodConstraintCollector(cst.CSTVisitor):
    """Collect simple receiver method constraints such as x.encode()/x.decode()."""

    _METHOD_TYPES: dict[str, str] = {
        "encode": "str",
        "decode": "bytes",
        "translate": "str",
        "indices": "slice",
    }

    def __init__(self) -> None:
        self.constraints: list[tuple[str, str]] = []

    def visit_Call(self, node: cst.Call) -> None:
        func = node.func
        if not (
            isinstance(func, cst.Attribute)
            and isinstance(func.value, cst.Name)
            and isinstance(func.attr, cst.Name)
        ):
            return
        receiver_type = self._METHOD_TYPES.get(func.attr.value)
        if receiver_type is not None:
            self.constraints.append((func.value.value, receiver_type))

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _SelfMappingKeyReceiverCollector(cst.CSTVisitor):
    """Collect ``self.mapping[param.lower()]`` style key constraints."""

    _KEY_PRESERVING_METHODS = {"lower", "casefold"}

    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names
        self.uses: list[tuple[str, str]] = []  # (param_name, self_attr_name)

    @staticmethod
    def _subscript_index_value(node: cst.Subscript) -> cst.BaseExpression | None:
        if not node.slice:
            return None
        first = node.slice[0]
        if not isinstance(first, cst.SubscriptElement):
            return None
        index = first.slice
        if not isinstance(index, cst.Index):
            return None
        return index.value

    def visit_Subscript(self, node: cst.Subscript) -> None:
        if not (
            isinstance(node.value, cst.Attribute)
            and isinstance(node.value.value, cst.Name)
            and node.value.value.value == "self"
            and isinstance(node.value.attr, cst.Name)
        ):
            return
        index_value = self._subscript_index_value(node)
        if not (
            isinstance(index_value, cst.Call)
            and isinstance(index_value.func, cst.Attribute)
            and isinstance(index_value.func.value, cst.Name)
            and isinstance(index_value.func.attr, cst.Name)
            and index_value.func.attr.value in self._KEY_PRESERVING_METHODS
            and index_value.func.value.value in self.param_names
        ):
            return
        self.uses.append((index_value.func.value.value, node.value.attr.value))

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


def _mapping_key_type_from_annotation(type_str: str) -> str | None:
    generic = _split_generic_type(_strip_type_quotes(type_str))
    if generic is None:
        return None
    head, args = generic
    bare_head = head.split(".")[-1]
    if bare_head not in {"dict", "Dict", "Mapping", "MutableMapping"}:
        return None
    split_args = _split_type_args(args)
    if len(split_args) < 2:
        return None
    key_type = _strip_type_quotes(split_args[0].strip())
    return key_type or None


class _SelfAttrParamAssignCollector(cst.CSTVisitor):
    """Collect `self.attr = param` assignments inside one function body."""

    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names
        self.attr_to_param: dict[str, str] = {}

    def visit_Assign(self, node: cst.Assign) -> None:
        if len(node.targets) != 1:
            return
        target = node.targets[0].target
        if not (
            isinstance(target, cst.Attribute)
            and isinstance(target.value, cst.Name)
            and target.value.value == "self"
            and isinstance(target.attr, cst.Name)
            and isinstance(node.value, cst.Name)
            and node.value.value in self.param_names
        ):
            return
        self.attr_to_param.setdefault(target.attr.value, node.value.value)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _SelfAttrNameGetattrCollector(cst.CSTVisitor):
    """Track self attrs used only inside `getattr(self.attr, "__name__", ...)`."""

    def __init__(self) -> None:
        self.name_getattr_attrs: set[str] = set()
        self.other_attrs: set[str] = set()

    def visit_Call(self, node: cst.Call) -> bool | None:
        if not (isinstance(node.func, cst.Name) and node.func.value == "getattr"):
            return None
        if len(node.args) < 2:
            return None
        first = node.args[0]
        second = node.args[1]
        if first.keyword is not None or second.keyword is not None:
            return None
        target = first.value
        attr_name = second.value
        if not (
            isinstance(target, cst.Attribute)
            and isinstance(target.value, cst.Name)
            and target.value.value == "self"
            and isinstance(target.attr, cst.Name)
            and isinstance(attr_name, cst.SimpleString)
        ):
            return None
        try:
            value = ast.literal_eval(attr_name.value)
        except Exception:
            return None
        if value in {"__name__", "__name"}:
            self.name_getattr_attrs.add(target.attr.value)
            # Treat the whole getattr(...) expression as the allowed use. This
            # also permits common fallbacks like type(self.attr).__name__.
            return False
        return None

    def visit_Attribute(self, node: cst.Attribute) -> None:
        if (
            isinstance(node.value, cst.Name)
            and node.value.value == "self"
            and isinstance(node.attr, cst.Name)
        ):
            self.other_attrs.add(node.attr.value)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _CallFinder(cst.CSTVisitor):
    """함수 본문에서 모든 Call 노드를 수집."""

    def __init__(self, include_nested: bool = False) -> None:
        self.calls: list[cst.Call] = []
        self.include_nested = include_nested

    def visit_Call(self, node: cst.Call) -> None:
        self.calls.append(node)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return self.include_nested



class _LenientIssubclassArgCollector(cst.CSTVisitor):
    """Collect variables passed as the first arg to lenient_issubclass(...)."""

    def __init__(self) -> None:
        self.vars: set[str] = set()

    def visit_Call(self, node: cst.Call) -> None:
        func_name = None
        if isinstance(node.func, cst.Name):
            func_name = node.func.value
        elif isinstance(node.func, cst.Attribute) and isinstance(node.func.attr, cst.Name):
            func_name = node.func.attr.value
        if func_name != "lenient_issubclass":
            return
        if not node.args:
            return
        first = node.args[0]
        if first.keyword is not None or first.star:
            return
        if isinstance(first.value, cst.Name):
            self.vars.add(first.value.value)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _CallableInspectionCollector(cst.CSTVisitor):
    """Collect params used in inspect callable predicates plus getattr(x, "__call__", ...)."""

    _INSPECT_CALLABLE_FUNCS: frozenset[str] = frozenset({
        "isroutine",
        "iscoroutinefunction",
        "isasyncgenfunction",
        "isgeneratorfunction",
    })

    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names
        self.inspect_callable_like: set[str] = set()
        self.dunder_call_getattr: set[str] = set()
        self.class_checks: set[str] = set()

    @staticmethod
    def _func_name(func: cst.BaseExpression) -> str | None:
        if isinstance(func, cst.Name):
            return func.value
        if isinstance(func, cst.Attribute) and isinstance(func.attr, cst.Name):
            return func.attr.value
        return None

    @staticmethod
    def _string_value(expr: cst.BaseExpression) -> str | None:
        if not isinstance(expr, cst.SimpleString):
            return None
        try:
            return ast.literal_eval(expr.value)
        except Exception:
            return None

    def visit_Call(self, node: cst.Call) -> None:
        func_name = self._func_name(node.func)
        if func_name is None or not node.args:
            return

        first = node.args[0]
        if first.keyword is not None or first.star or not isinstance(first.value, cst.Name):
            return
        var_name = first.value.value
        if var_name not in self.param_names:
            return

        if func_name in self._INSPECT_CALLABLE_FUNCS:
            self.inspect_callable_like.add(var_name)
            return
        if func_name == "isclass":
            self.class_checks.add(var_name)
            return
        if func_name != "getattr" or len(node.args) < 2:
            return
        second = node.args[1]
        if second.keyword is not None or second.star:
            return
        if self._string_value(second.value) == "__call__":
            self.dunder_call_getattr.add(var_name)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _NonNoneParamUseCollector(cst.CSTVisitor):
    """Collect params consumed by operations that would fail for None."""

    _CONSUMER_CALLS: frozenset[str] = frozenset({
        "list",
        "tuple",
        "set",
        "frozenset",
        "dict",
        "iter",
        "len",
        "sorted",
        "reversed",
    })

    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names
        self.params: set[str] = set()

    def visit_Call(self, node: cst.Call) -> None:
        if not (isinstance(node.func, cst.Name) and node.func.value in self._CONSUMER_CALLS):
            return
        if not node.args:
            return
        first = node.args[0]
        if first.keyword is not None or first.star:
            return
        if isinstance(first.value, cst.Name) and first.value.value in self.param_names:
            self.params.add(first.value.value)

    def visit_For(self, node: cst.For) -> None:
        if isinstance(node.iter, cst.Name) and node.iter.value in self.param_names:
            self.params.add(node.iter.value)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


class _LocalVarTypeTracker(cst.CSTVisitor):
    """
    함수 본문의 단순 대입문에서 변수 타입을 추적.
    `var = SomeClass()` → var_types["var"] = "SomeClass"
    `var = module_dict[key]` → var_types["var"] = sentinel (module dict인 경우)
    외부 callee 조회 시 obj.method() 패턴 해석에 사용.
    """

    def __init__(
        self,
        module_dict_map: "dict[str, str] | None" = None,
        initial_var_types: "dict[str, str] | None" = None,
    ) -> None:
        self.var_types: dict[str, str] = dict(initial_var_types or {})
        self._module_dict_map: dict[str, str] = module_dict_map or {}

    @staticmethod
    def _constructor_return_from_type_object(t: str) -> str | None:
        t = t.strip()
        for prefix in ("type[", "Type[", "typing.Type["):
            if t.startswith(prefix) and t.endswith("]"):
                inner = t[len(prefix):-1].strip()
                return inner or None
        return None

    def visit_Assign(self, node: cst.Assign) -> None:
        if len(node.targets) != 1:
            return
        target = node.targets[0].target
        if not isinstance(target, cst.Name):
            return
        # module_dict[key] subscript 패턴
        if (
            isinstance(node.value, cst.Subscript)
            and isinstance(node.value.value, cst.Name)
        ):
            sentinel = self._module_dict_map.get(node.value.value.value)
            if sentinel:
                self.var_types[target.value] = sentinel
                return
        if not isinstance(node.value, cst.Call):
            return
        if isinstance(node.value.func, cst.Name):
            obj_type = self.var_types.get(node.value.func.value)
            if obj_type:
                constructed = self._constructor_return_from_type_object(obj_type)
                if constructed is not None:
                    self.var_types[target.value] = constructed
                    return
        type_chain = _cst_attr_chain(node.value.func)
        if type_chain:
            self.var_types[target.value] = type_chain

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False


# <locals>.X.method 패턴: 로컬 변수 X를 통한 메서드 호출
# 예) main.<locals>.app.run
_LOCALS_VAR_METHOD_RE = re.compile(r'.*<locals>\.([A-Za-z_]\w*)\.([A-Za-z_]\w*)$')


class _TargetCallFinder(cst.CSTVisitor):
    """함수 본문에서 특정 target 함수를 호출하는 Call 노드만 수집."""

    def __init__(
        self,
        target_path: ProjectPath,
        ma: ModuleAnalysis,
        ua: UsageAnalysis,
        mname: str,
        local_vars: "dict[str, str] | None" = None,
        caller_class_path: str | None = None,
    ) -> None:
        self.target_path = target_path
        self.ma = ma
        self.ua = ua
        self.mname = mname
        self.local_vars = local_vars
        self.caller_class_path = caller_class_path
        self.matching_calls: list[cst.Call] = []

    def visit_Call(self, node: cst.Call) -> None:
        if self._resolves_to_target(node.func):
            self.matching_calls.append(node)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def _resolves_to_target(self, func_expr: cst.BaseExpression) -> bool:
        # For decorator-factory chains like app.command()(function), the outer
        # call's ``func`` is itself a Call.  That outer call invokes the returned
        # decorator, not the target function; only the inner app.command() call
        # should count as a callsite for Typer.command.
        if isinstance(func_expr, cst.Call):
            return False
        if func_expr not in self.ma.node2qnames:
            # libCST가 로컬 변수 속성 접근에 qname을 주지 않는 경우 직접 매칭 시도
            # 예) context.enter_style → local_vars["context"] = "MarkdownContext"
            if (self.local_vars
                    and isinstance(func_expr, cst.Attribute)
                    and isinstance(func_expr.value, cst.Name)
                    and isinstance(func_expr.attr, cst.Name)):
                var_name = func_expr.value.value
                method_name = func_expr.attr.value
                if var_name not in ("self", "cls"):
                    var_type = self.local_vars.get(var_name)
                    if var_type and not var_type.startswith(_MODULE_DICT_SENTINEL):
                        virtual_qname = f"{var_type}.{method_name}"
                        if ProjectPath(self.mname, virtual_qname) == self.target_path:
                            return True
                        for abs_p in to_abs_import_path(self.mname, virtual_qname):
                            segs = split_import_path(abs_p)
                            callee = self.ua.ns_hier.resolve_path(segs)
                            if callee == self.target_path:
                                return True
            return False
        qnames = self.ma.node2qnames[func_expr]
        if not qnames:
            return False
        for qname in qnames:
            # LOCAL 이름은 to_abs_import_path가 모듈명을 붙이지 않으므로 직접 체크
            if ProjectPath(self.mname, qname.name) == self.target_path:
                return True
            # self.method() → caller가 속한 class 기준으로만 재시도.
            # target class 기준으로 맞추면 Text.self.split(...)이 Span.split으로 오염된다.
            if "<locals>.self." in qname.name and self.caller_class_path:
                method_name = qname.name.rsplit(".", 1)[-1]
                self_candidate = ProjectPath(self.mname, f"{self.caller_class_path}.{method_name}")
                if self_candidate == self.target_path:
                    return True
            # <locals>.X.method 패턴: X가 알려진 타입의 로컬 변수인 경우
            # 예) main.<locals>.app.run → app의 타입이 Application이면 Application.run 매칭
            if self.local_vars and "<locals>." in qname.name:
                m = _LOCALS_VAR_METHOD_RE.match(qname.name)
                if m:
                    var_name, method_name = m.group(1), m.group(2)
                    if var_name not in ("self", "cls"):
                        var_type = self.local_vars.get(var_name)
                        if var_type:
                            if var_type.startswith(_MODULE_DICT_SENTINEL):
                                # module dict: 모든 모듈에 대해 target_path 매칭 확인
                                for mod_fqn in _parse_module_dict_sentinel(var_type):
                                    virtual_qname = f"{mod_fqn}.{method_name}"
                                    for abs_p in to_abs_import_path(self.mname, virtual_qname):
                                        segs = split_import_path(abs_p)
                                        callee = self.ua.ns_hier.resolve_path(segs)
                                        if callee == self.target_path:
                                            return True
                            else:
                                virtual_qname = f"{var_type}.{method_name}"
                                for abs_p in to_abs_import_path(self.mname, virtual_qname):
                                    segs = split_import_path(abs_p)
                                    callee = self.ua.ns_hier.resolve_path(segs)
                                    if callee == self.target_path:
                                        return True
                                # to_abs_import_path는 현재 모듈 내 로컬 클래스를 못 찾음
                                # (예: rich.markdown 내 MarkdownContext.enter_style)
                                if ProjectPath(self.mname, virtual_qname) == self.target_path:
                                    return True
            # IMPORT 이름은 기존 방식으로 해석
            for abs_p in to_abs_import_path(self.mname, qname.name):
                segs = split_import_path(abs_p)
                callee = self.ua.ns_hier.resolve_path(segs)
                if callee == self.target_path:
                    return True
                # 생성자 호출: Cls() → target이 Cls.__init__인 경우
                if callee and ProjectPath(callee.module, f"{callee.path}.__init__") == self.target_path:
                    return True
        return False


# ---------------------------------------------------------------------------
# Backward Inference
# ---------------------------------------------------------------------------


@dataclass
class BackwardInferenceResult:
    """backward inference로 추론된 파라미터 타입."""

    param_name: str
    inferred_type: str      # 타입 문자열 (e.g. "int", "str | None")
    is_union: bool          # 여러 call site에서 다른 타입이 왔으면 True
    call_site_count: int    # 근거가 된 call site 수
    source: str             # "from_callees" | "from_callsites"
    hint_only: bool = False # True면 직접 annotation 금지 — LLM 힌트로만 사용
    richness_weight: float = 1.0  # richness 계산 가중치 (infer()에서 설정)


def _merge_results(
    a: list[BackwardInferenceResult],
    b: list[BackwardInferenceResult],
    intersect_direct: bool = False,
) -> list[BackwardInferenceResult]:
    """같은 파라미터에 대한 결과를 Unknown-aware 방식으로 병합.

    hint_only=True 입력은 내부적으로 Unknown을 포함하는 타입으로 취급된다.
    Unknown의 교집합 의미론: Unknown ∩ T = T, Unknown ∩ Unknown = Unknown.

    intersect_direct=False (기본): 타입 union. Unknown 전파.
    intersect_direct=True: Unknown-aware intersection.
        - 양쪽 모두 Unknown 없음: 일반 교집합 (공집합 → conflict → param 제외).
        - 한쪽만 Unknown: Unknown 없는 쪽(concrete)을 사용. Unknown 쪽의 concrete도 참조.
        - 양쪽 모두 Unknown: 교집합 + Unknown 유지 → hint_only.

    출력 hint_only=True는 결과 타입에 Unknown이 포함됨을 나타냄 (annotate 불가)."""
    counts: dict[str, int] = {}
    sources: dict[str, set[str]] = {}
    a_types: dict[str, list[str]] = {}
    b_types: dict[str, list[str]] = {}

    for r, t_map in [(r, a_types) for r in a] + [(r, b_types) for r in b]:
        counts[r.param_name] = counts.get(r.param_name, 0) + r.call_site_count
        sources.setdefault(r.param_name, set())
        sources[r.param_name].add(r.source)
        t_map.setdefault(r.param_name, [])
        parts = _clean_type_parts(r.inferred_type.split(" | ") if r.inferred_type else [])
        t_map[r.param_name].extend(parts)
        if r.hint_only:
            t_map[r.param_name].append("Unknown")  # hint → Unknown 포함으로 처리

    all_params = set(a_types) | set(b_types)
    results = []
    for param in all_params:
        a_ts = list(dict.fromkeys(a_types.get(param, [])))
        b_ts = list(dict.fromkeys(b_types.get(param, [])))

        if not a_ts:
            types = b_ts
        elif not b_ts:
            types = a_ts
        elif intersect_direct:
            a_has_unknown = "Unknown" in a_ts
            b_has_unknown = "Unknown" in b_ts
            a_concrete = [t for t in a_ts if t != "Unknown"]
            b_concrete = [t for t in b_ts if t != "Unknown"]
            a_set = set(a_concrete)

            result_set: set[str] = set()
            # concrete 교집합 (서브타이핑 포함)
            result_set.update(
                t for t in b_concrete
                if t in a_set or any(_is_subtype(t, at) for at in a_set)
            )
            # Unknown ∩ T = T: Unknown이 있는 쪽은 상대방 concrete를 모두 허용
            if b_has_unknown:
                result_set.update(a_concrete)
            if a_has_unknown:
                result_set.update(b_concrete)
            # Unknown ∩ Unknown = Unknown
            if a_has_unknown and b_has_unknown:
                result_set.add("Unknown")

            if not result_set:
                continue  # conflict (양쪽 모두 concrete이고 교집합 공집합) → param 제외

            # 원래 순서 유지
            seen: set[str] = set()
            types = []
            for t in a_ts + b_ts:
                if t in result_set and t not in seen:
                    seen.add(t)
                    types.append(t)
        else:
            # union 모드: 모두 합치고 Unknown 전파
            types = list(dict.fromkeys(a_ts + b_ts))

        has_unknown = "Unknown" in types
        concrete = [t for t in types if t != "Unknown"]
        if not concrete and not has_unknown:
            continue
        all_types = concrete + (["Unknown"] if has_unknown else [])
        results.append(
            BackwardInferenceResult(
                param_name=param,
                inferred_type=" | ".join(all_types),
                is_union=len(all_types) > 1,
                call_site_count=counts[param],
                source="+".join(sorted(sources[param])),
                hint_only=has_unknown,
            )
        )
    return results


def _parse_union_parts(type_str: str) -> list[str]:
    """'A | B | C' 또는 'Union[A, B, C]' → ['A', 'B', 'C']."""
    m = re.match(r'^Union\[(.+)\]$', type_str.strip())
    if m:
        return [p.strip() for p in _split_type_args(m.group(1))]
    return [p.strip() for p in type_str.split(" | ")]


def _strip_type_quotes(type_str: str) -> str:
    s = type_str.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1]
    return s


def _split_union_like(type_str: str) -> list[str]:
    """PEP 604/typing Union/Optional을 top-level union parts로 분해."""
    s = _strip_type_quotes(type_str.strip())
    if not s:
        return []
    if s.startswith("Optional[") and s.endswith("]"):
        return _split_union_like(s[len("Optional["):-1]) + ["None"]
    if s.startswith("typing.Optional[") and s.endswith("]"):
        return _split_union_like(s[len("typing.Optional["):-1]) + ["None"]
    if s.startswith("Union[") and s.endswith("]"):
        return [p for arg in _split_type_args(s[len("Union["):-1]) for p in _split_union_like(arg)]
    if s.startswith("typing.Union[") and s.endswith("]"):
        return [p for arg in _split_type_args(s[len("typing.Union["):-1]) for p in _split_union_like(arg)]
    if " | " in s:
        parts = _split_union(s)
        if len(parts) > 1:
            return [p for arg in parts for p in _split_union_like(arg)]
    return [s]


def _is_bool_default_callee_union(type_str: str) -> bool:
    """True/False default param에서 callee 유래 int/None/bool 혼합을 bool로 접을 수 있는지 판단."""
    normalized: set[str] = set()
    for part in _split_union_like(type_str):
        atom = _strip_type_quotes(part).strip()
        if not atom:
            continue
        atom = atom.removeprefix("typing.").removeprefix("builtins.")
        if atom in {"NoneType", "types.NoneType"}:
            atom = "None"
        normalized.add(atom)
    if not normalized or not normalized <= {"None", "bool", "int"}:
        return False
    return "int" in normalized and ("None" in normalized or "bool" in normalized)


_CONTAINER_TYPE_BASES: dict[str, str] = {
    "dict": "dict",
    "Dict": "dict",
    "list": "list",
    "List": "list",
    "set": "set",
    "Set": "set",
    "frozenset": "frozenset",
    "FrozenSet": "frozenset",
    "tuple": "tuple",
    "Tuple": "tuple",
}


def _type_base_name(type_part: str) -> str:
    base = _strip_type_quotes(type_part).strip().split("[", 1)[0].strip()
    base = base.rsplit(".", 1)[-1]
    return _CONTAINER_TYPE_BASES.get(base, base)


def _container_union_bases(type_str: str, *, require_generic: bool) -> set[str] | None:
    bases: set[str] = set()
    for part in _split_union_like(type_str):
        part = _strip_type_quotes(part).strip()
        if not part or part in {"None", "Unknown", "Any"}:
            continue
        if require_generic and "[" not in part:
            return None
        base = _type_base_name(part)
        if base not in set(_CONTAINER_TYPE_BASES.values()):
            return None
        bases.add(base)
    return bases or None


def _annotation_to_str(annotation: cst.Annotation | None) -> str | None:
    if annotation is None:
        return None
    return _annot_to_str(annotation)


def _import_aliases_for_module(ma: ModuleAnalysis) -> dict[str, list[str]]:
    """local imported name -> absolute qualified names."""
    result: dict[str, list[str]] = {}
    empty = cst.Module([])

    def _name_code(node: cst.CSTNode | None) -> str:
        return empty.code_for_node(node) if node is not None else ""

    for stmt in ma.module.tree.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if isinstance(small, cst.ImportFrom):
                if not isinstance(small.names, (list, tuple)):
                    continue
                rel = "." * len(small.relative)
                mod = _name_code(small.module)
                prefix = rel + mod
                for alias in small.names:
                    if not isinstance(alias, cst.ImportAlias):
                        continue
                    imported = _name_code(alias.name)
                    local = alias.asname.name.value if alias.asname else imported.rsplit(".", 1)[-1]
                    if mod:
                        qname = f"{prefix}.{imported}"
                    elif rel:
                        qname = f"{rel}{imported}"
                    else:
                        qname = imported
                    result.setdefault(local, [])
                    try:
                        abs_names = list(to_abs_import_path(ma.module.name, qname))
                    except AssertionError:
                        # Package __init__ modules are represented as the package name
                        # itself (for example, flask/__init__.py -> flask).  Resolve
                        # `from . import x` as if the current module had an __init__
                        # leaf so we stay inside the package instead of climbing above it.
                        abs_names = list(to_abs_import_path(f"{ma.module.name}.__init__", qname))
                    for abs_name in abs_names:
                        if abs_name not in result[local]:
                            result[local].append(abs_name)
            elif isinstance(small, cst.Import):
                for alias in small.names:
                    imported = _name_code(alias.name)
                    local = alias.asname.name.value if alias.asname else imported.split(".", 1)[0]
                    result.setdefault(local, [])
                    if imported not in result[local]:
                        result[local].append(imported)
    return result


def _apply_lca_to_results(
    results: list[BackwardInferenceResult],
) -> list[BackwardInferenceResult]:
    """각 결과의 union type을 LCA로 축약 시도.

    예) inferred_type='ast.Constant | ast.Delete | ast.TypeIgnore' → 'ast.AST'
    Union[A, B] 형식도 처리. LCA를 찾지 못하거나 object에 닿으면 원본 유지.
    """
    out = []
    for r in results:
        parts = _parse_union_parts(r.inferred_type)
        lca = _collapse_to_lca(parts) if len(parts) >= 2 else None
        if lca:
            r = BackwardInferenceResult(
                param_name=r.param_name,
                inferred_type=lca,
                is_union=False,
                call_site_count=r.call_site_count,
                source=r.source,
                hint_only=r.hint_only,
            )
        out.append(r)
    return out


def _contains_unknown_or_never(type_str: str) -> bool:
    return bool(re.search(r'\b(?:Unknown|Never)\b', type_str))


def _is_empty_container_bottom_type(type_str: str) -> bool:
    s = _strip_type_quotes(type_str).strip()
    return bool(re.match(r'^(?:list|dict|set|tuple)\[.*\bNever\b.*\]$', s))


def _empty_container_bottom_to_bare(type_str: str) -> str | None:
    s = _strip_type_quotes(type_str).strip()
    m = re.match(r'^(list|dict|set|tuple)\[.*\bNever\b.*\]$', s)
    return m.group(1) if m else None


def _is_useless_tuple_return(type_str: str) -> bool:
    """Return True for tuple shapes that only encode unknown None elements."""
    s = type_str.strip()
    m = re.match(r'^tuple\[(.+)\]$', s, re.DOTALL)
    if not m:
        return False
    elems = _split_type_args(m.group(1))
    if not elems or "..." in elems:
        return False
    none_like = {"None", "NoneType", "type(None)", "types.NoneType"}
    return len(elems) >= 3 and all(e.strip() in none_like for e in elems)


def _is_complex_tuple_return(type_str: str) -> bool:
    """Return True for tuple shapes too structural/noisy to annotate safely."""
    s = type_str.strip()
    if "*tuple[" in s:
        return True

    def _top_level_union_parts(value: str) -> list[str]:
        m = re.match(r'^(?:Union|typing\.Union)\[(.+)\]$', value, re.DOTALL)
        if m:
            return _split_type_args(m.group(1))
        parts: list[str] = []
        cur: list[str] = []
        depth = 0
        for ch in value:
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
        return parts

    tuple_union_count = sum(
        1 for part in _top_level_union_parts(s)
        if part == "tuple" or part.startswith("tuple[")
    )
    if tuple_union_count >= 2:
        return True

    m = re.match(r'^tuple\[(.+)\]$', s, re.DOTALL)
    if not m:
        return False
    elems = _split_type_args(m.group(1))
    if any(e == "tuple" or e.startswith("tuple[") for e in elems):
        return True
    count_elems = [
        e for e in elems
        if e.strip() not in {"None", "NoneType", "type(None)", "types.NoneType"}
    ]
    if len(count_elems) >= 3 and "..." not in elems:
        return True
    return False


class BackwardInferenceEngine:
    """
    두 방향의 backward type inference.

    (1) infer_from_callees — func 안에서 annotated callee를 호출할 때:
        def foo(x: int): ...
        def goo(y):          ← 추론 대상
            foo(y)           → y: int

    (2) infer_from_callsites — func의 모든 call site를 역으로 수집 (cross-file):
        def goo(y: int):
            zoo(y)           → zoo의 z: int  ← 추론 대상 (test2.py에 있어도 OK)

    처리 안 하는 케이스 (LLM으로 넘어감):
        foo(y + 1)  / foo(*args)  등 expression 변환
    """

    def __init__(
        self,
        ua: UsageAnalysis,
        annotated_sigs: dict[ProjectPath, FunctionSignature],
    ) -> None:
        self.ua = ua
        self.annotated_sigs = annotated_sigs
        self._local_cache: dict[ProjectPath, _LocalInferrer] = {}
        self._member_type_cache: dict[str, dict[str, set[str]]] = {}
        self._import_alias_cache: dict[str, dict[str, list[str]]] = {}
        self._alias_expand_cache: dict[tuple[str, str], set[str]] = {}
        self._alias_collapse_cache: dict[tuple[str, str], str | None] = {}
        self._literal_alias_cache: dict[tuple[str, str, str], str | None] = {}
        self._external_callee_cache: dict[ProjectPath, list[BackwardInferenceResult]] = {}
        self._project_class_names: set[str] = {
            path.path.rsplit(".", 1)[-1] for path in ua.path2class
        }
        # 각 모듈의 최상위 module dict 할당 수집 (예: languages = {'conda': conda, ...})
        for ma in ua.mod2analysis.values():
            if not ma.module_dict_map:
                ma.module_dict_map = _scan_module_dict_assignments(ma, ua)
        # 각 모듈의 effective dict map: 직접 정의 + 다른 모듈에서 import한 module dict 포함
        # 예) repository.py: `from all_languages import languages` → effective에 포함
        self._effective_dict_maps: dict[str, dict[str, str]] = {}
        for mname, ma in ua.mod2analysis.items():
            effective = dict(ma.module_dict_map)
            # import 문에서 module dict 변수 가져오기
            for node, qnames in ma.node2qnames.items():
                if not isinstance(node, cst.Name):
                    continue
                for qn in qnames:
                    parts = qn.name.rsplit(".", 1)
                    if len(parts) != 2:
                        continue
                    other_ma = ua.mod2analysis.get(parts[0])
                    if other_ma and parts[1] in other_ma.module_dict_map:
                        effective[node.value] = other_ma.module_dict_map[parts[1]]
            if effective:
                self._effective_dict_maps[mname] = effective

        # 역방향 인덱스: module_fqn → caller_mname 목록
        # module dict를 통해 호출되는 함수의 call site를 찾을 때 사용
        self._module_dict_reverse: dict[str, list[str]] = {}
        self._function_dict_reverse: dict[ProjectPath, list[str]] = {}
        for mname, eff in self._effective_dict_maps.items():
            for sentinel in eff.values():
                if sentinel.startswith(_MODULE_DICT_SENTINEL):
                    for mod_fqn in _parse_module_dict_sentinel(sentinel):
                        self._module_dict_reverse.setdefault(mod_fqn, []).append(mname)
                elif sentinel.startswith(_FUNCTION_DICT_SENTINEL):
                    for func_path in _parse_function_dict_sentinel(sentinel):
                        self._function_dict_reverse.setdefault(func_path, []).append(mname)

    def _resolve_project_class_type(self, type_part: str, context_module: str) -> PythonClass | None:
        bare = _strip_type_quotes(type_part).split("[", 1)[0].strip()
        if not bare or bare in {"None", "Any", "object", "Self"}:
            return None
        candidates: list[ProjectPath] = []
        if "." in bare:
            mod, _, name = bare.rpartition(".")
            if mod and name:
                candidates.append(ProjectPath(mod, name))
        candidates.append(ProjectPath(context_module, bare.rsplit(".", 1)[-1]))
        for cand in candidates:
            cls = self.ua.path2class.get(cand)
            if cls is not None:
                return cls
        by_name = [cls for cls in self.ua.path2class.values() if cls.name == bare.rsplit(".", 1)[-1]]
        unique = {cls.path: cls for cls in by_name}
        return next(iter(unique.values())) if len(unique) == 1 else None

    def _is_project_subtype(self, child_type: str, parent_type: str, context_module: str) -> bool:
        child = self._resolve_project_class_type(child_type, context_module)
        parent = self._resolve_project_class_type(parent_type, context_module)
        if child is None or parent is None:
            return False
        if child.path == parent.path:
            return True
        seen: set[ProjectPath] = set()

        def visit(cls: PythonClass) -> bool:
            if cls.path in seen:
                return False
            seen.add(cls.path)
            for qname in cls.superclasses or []:
                base = self.ua.find_class(cls.path.module, qname)
                if base is None:
                    base_name = qname.name.rsplit(".", 1)[-1]
                    matches = [c for c in self.ua.path2class.values() if c.name == base_name]
                    unique = {c.path: c for c in matches}
                    base = next(iter(unique.values())) if len(unique) == 1 else None
                if base is None:
                    continue
                if base.path == parent.path or visit(base):
                    return True
            return False

        return visit(child)

    def _first_assert_isinstance_param(self, func: PythonFunction) -> tuple[str, str] | None:
        body = list(func.tree.body.body) if isinstance(func.tree.body, cst.IndentedBlock) else []
        while body:
            stmt = body[0]
            if (
                isinstance(stmt, cst.SimpleStatementLine)
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], cst.Expr)
                and isinstance(stmt.body[0].value, cst.SimpleString)
            ):
                body = body[1:]
                continue
            break
        if not body:
            return None
        stmt = body[0]
        if not (
            isinstance(stmt, cst.SimpleStatementLine)
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], cst.Assert)
        ):
            return None
        test = stmt.body[0].test
        if not (
            isinstance(test, cst.Call)
            and isinstance(test.func, cst.Name)
            and test.func.value == "isinstance"
            and len(test.args) >= 2
            and isinstance(test.args[0].value, cst.Name)
        ):
            return None
        param_name = test.args[0].value.value
        if param_name not in func.get_signature().params:
            return None
        type_str = _isinstance_type_str(test.args[1].value)
        if not type_str:
            return None
        return param_name, type_str

    def _parent_method_param_annotation_for_override(
        self, func: PythonFunction, param_name: str
    ) -> str | None:
        if func.parent_class is None:
            return None
        override_cls = self.ua.path2class.get(func.parent_class)
        if override_cls is None:
            return None
        seen: set[ProjectPath] = set()

        def visit(cls: PythonClass) -> str | None:
            if cls.path in seen:
                return None
            seen.add(cls.path)
            for qname in cls.superclasses or []:
                base_cls = self.ua.find_class(cls.path.module, qname)
                if base_cls is None:
                    base_name = qname.name.rsplit(".", 1)[-1]
                    matches = [c for c in self.ua.path2class.values() if c.name == base_name]
                    unique = {c.path: c for c in matches}
                    base_cls = next(iter(unique.values())) if len(unique) == 1 else None
                if base_cls is None:
                    continue
                base_path = ProjectPath(base_cls.path.module, f"{base_cls.path.path}.{func.name}")
                base_func = self.ua.path2elem.get(base_path)
                if isinstance(base_func, PythonFunction):
                    sig = self.annotated_sigs.get(base_path, base_func.get_signature())
                    annot = sig.params.get(param_name)
                    if annot is not None:
                        return _annot_to_str(annot)
                inherited = visit(base_cls)
                if inherited is not None:
                    return inherited
            return None

        return visit(override_cls)

    def infer_from_override_assert_parent_param(
        self, func: PythonFunction
    ) -> list[BackwardInferenceResult]:
        narrowed = self._first_assert_isinstance_param(func)
        if narrowed is None:
            return []
        param_name, assert_type = narrowed
        sig = func.get_signature()
        if sig.params.get(param_name) is not None:
            return []
        parent_type = self._parent_method_param_annotation_for_override(func, param_name)
        if parent_type is None:
            return []
        parent_parts = [_strip_type_quotes(p).strip() for p in _split_union_like(parent_type)]
        if any(p in {"Any", "object", "Unknown"} for p in parent_parts):
            return []
        assert_parts = [_strip_type_quotes(p).strip() for p in _split_union_like(assert_type)]
        if not assert_parts:
            return []
        if not all(
            any(
                ap == pp or self._is_project_subtype(ap, pp, func.path.module)
                for pp in parent_parts
            )
            for ap in assert_parts
        ):
            return []
        return [BackwardInferenceResult(
            param_name=param_name,
            inferred_type=parent_type,
            is_union=len(_split_union_like(parent_type)) > 1,
            call_site_count=1,
            source="from_override_assert_parent",
            hint_only=False,
        )]

    def _simplify_project_subtype_union(self, type_str: str, context_module: str) -> str:
        parts = _split_union_like(type_str)
        if len(parts) <= 1:
            return type_str
        to_remove: set[int] = set()
        for i, child in enumerate(parts):
            for j, parent in enumerate(parts):
                if i == j or i in to_remove:
                    continue
                if self._is_project_subtype(child, parent, context_module):
                    to_remove.add(i)
                    break
        if not to_remove:
            return type_str
        return " | ".join(p for i, p in enumerate(parts) if i not in to_remove)

    def _is_project_constructor_call(
        self,
        func_expr: cst.BaseExpression,
        ma: ModuleAnalysis,
        mname: str,
    ) -> bool:
        chain = _cst_attr_chain(func_expr)
        if not chain:
            return False
        tail = chain.rsplit(".", 1)[-1]
        if not tail or not tail[0].isupper() or tail not in self._project_class_names:
            return False

        qnames = ma.node2qnames.get(func_expr) or []
        for qname in qnames:
            candidate = ProjectPath(mname, qname.name)
            if candidate in self.ua.path2class:
                return True
            for abs_p in to_abs_import_path(mname, qname.name):
                segs = split_import_path(abs_p)
                resolved = self.ua.ns_hier.resolve_path(segs)
                if resolved in self.ua.path2class:
                    return True
                if ProjectPath(abs_p.rsplit(".", 1)[0], abs_p.rsplit(".", 1)[-1]) in self.ua.path2class:
                    return True

        # Fallback for local/project class names whose qname metadata is absent.
        return isinstance(func_expr, cst.Name) and tail in self._project_class_names

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def infer(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """두 방향 모두 실행하고 병합.

        병합 전략: callees(a+c)와 callsites(b) 모두 결과가 있으면 교집합, 한쪽만 있으면 그 결과.
        교집합이 공집합이면 callsites로 폴백. isinstance(d)는 union.
        None-widening: 위 소스로 타입이 결정된 파라미터 중 default=None이면 T | None으로 widening.
        Default-only annotation은 하지 않음 (잘못된 너무 좁은 타입 방지).

        차단 정책 (public vs private):
        - public: 외부 호출자가 있을 수 있으므로 callees가 모두 known일 때만 annotation.
                  callsites만으로는 불완전 → unknown callee 있으면 모든 소스 차단.
        - private (_로 시작): 코드베이스 내부에서만 호출되므로 callsites도 신뢰.
                  callsites 결과가 있는 파라미터는 unknown callee가 있어도 annotation.
        """
        if _DEBUG_INFER:
            import time as _t
            _t0 = _t.time()
            a = self.infer_from_callees(func)
            print(f"  [dbg] {func.path} callees={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            b = self.infer_from_callsites(func)
            print(f"  [dbg] {func.path} callsites={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            c = self.infer_from_external_callees(func)
            print(f"  [dbg] {func.path} ext_callees={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            d = self.infer_from_isinstance(func)
            print(f"  [dbg] {func.path} isinstance={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            h = self.infer_from_self_attr_name_getattr(func)
            print(f"  [dbg] {func.path} self_attr_name_getattr={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            i = self.infer_from_callable_inspection(func)
            print(f"  [dbg] {func.path} callable_inspection={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            j = self.infer_from_click_option_callbacks(func)
            print(f"  [dbg] {func.path} click_option_callback={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            k = self.infer_from_class_default_values(func)
            print(f"  [dbg] {func.path} class_default={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            m = self.infer_from_default_callable_values(func)
            print(f"  [dbg] {func.path} default_callable={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            n = self.infer_from_self_mapping_key_receivers(func)
            print(f"  [dbg] {func.path} self_mapping_key={_t.time()-_t0:.2f}s", flush=True)
            _t0 = _t.time()
            l = self.infer_from_override_assert_parent_param(func)
            print(f"  [dbg] {func.path} override_assert={_t.time()-_t0:.2f}s", flush=True)
        else:
            a = self.infer_from_callees(func)
            b = self.infer_from_callsites(func)
            c = self.infer_from_external_callees(func)
            d = self.infer_from_isinstance(func)
            h = self.infer_from_self_attr_name_getattr(func)
            i = self.infer_from_callable_inspection(func)
            j = self.infer_from_click_option_callbacks(func)
            k = self.infer_from_class_default_values(func)
            m = self.infer_from_default_callable_values(func)
            n = self.infer_from_self_mapping_key_receivers(func)
            l = self.infer_from_override_assert_parent_param(func)
        validation_params = {
            r.param_name for r in d
            if not r.hint_only and "from_validation_guard" in r.source
        }
        override_assert_direct_params = {r.param_name for r in l if not r.hint_only}
        if override_assert_direct_params:
            d = [r for r in d if r.param_name not in override_assert_direct_params]
        open_return_guard_types = self._open_return_guard_param_types(func)
        # richness 가중치 계산용: a/b/c 원본에서 per-param quality 추출
        # (merge 전에 계산해야 callsite/callee 각각의 완전성을 알 수 있음)
        _callsite_full = {r.param_name for r in b if not r.hint_only}
        _callsite_partial = {r.param_name for r in b if r.hint_only} - _callsite_full
        _callee_full = {r.param_name for r in (*a, *c, *h, *i, *j, *k, *l, *m, *n) if not r.hint_only}
        _callee_partial = {r.param_name for r in (*a, *c, *h, *i, *j, *k, *l, *m, *n) if r.hint_only} - _callee_full

        def _richness_weight(pname: str) -> float:
            cf = pname in _callsite_full   # callsite concrete (hint_only=False)
            cp = pname in _callsite_partial  # callsite partial (hint_only=True)
            df = pname in _callee_full     # callee concrete (hint_only=False)
            dp = pname in _callee_partial  # callee partial (hint_only=True)
            if cf and df:    return 0.8    # 양쪽 모두 concrete
            if cf or df:     return 0.6    # 한쪽만 concrete
            if cp and dp:    return 0.4    # 양쪽 모두 partial (concrete+Unknown 혼합)
            if cp:           return 0.2    # callsite partial만 있어도 후보 선택에 반영
            return 0.0                    # callee partial only 또는 근거 없음

        def _callee_covers_callsite(callee_type: str, callsite_type: str) -> bool:
            callee_parts = {
                _strip_type_quotes(p).strip()
                for p in self._expand_type_parts(callee_type, func.path.module)
                if p not in {"Unknown", "Any", "object"}
            }
            callsite_parts = {
                _strip_type_quotes(p).strip()
                for p in _split_union_like(callsite_type)
                if p not in {"Unknown", "Any", "object"}
            }
            if not callee_parts or not callsite_parts:
                return False
            return all(
                cp in callee_parts
                or any(self._is_project_subtype(cp, callee_part, func.path.module)
                       for callee_part in callee_parts)
                or any(_is_subtype(cp, callee_part) for callee_part in callee_parts)
                for cp in callsite_parts
            )

        def _drop_classmethod_callsite_when_callee_is_wider(
            callee_results: list[BackwardInferenceResult],
            callsite_results: list[BackwardInferenceResult],
        ) -> list[BackwardInferenceResult]:
            if not any(get_decorator_name(dec) == "classmethod" for dec in func.tree.decorators):
                return callsite_results
            callee_by_param = {
                r.param_name: r for r in callee_results
                if not r.hint_only and r.inferred_type
            }
            filtered: list[BackwardInferenceResult] = []
            for r in callsite_results:
                callee_r = callee_by_param.get(r.param_name)
                if (
                    callee_r is not None
                    and not r.hint_only
                    and _callee_covers_callsite(callee_r.inferred_type, r.inferred_type)
                    and callee_r.inferred_type != r.inferred_type
                ):
                    continue
                filtered.append(r)
            return filtered

        # name-concordant 승격: callsite 일부만 추론됐어도
        # single type이고 타입명 == 파라미터명(대소문자 무시)이면 direct로 승격.
        # 예) param=prefix, type=Prefix → 강한 signal이므로 unknown callsite 무시.
        b = [
            BackwardInferenceResult(
                param_name=r.param_name,
                inferred_type=r.inferred_type,
                is_union=False,
                call_site_count=r.call_site_count,
                source=r.source,
                hint_only=False,
            )
            if (r.hint_only
                and " | " not in r.inferred_type
                and r.inferred_type.split(".")[-1].lower() == r.param_name.lower())
            else r
            for r in b
        ]

        none_defaults = self._none_default_params(func)
        bool_literal_defaults = {
            param.name.value
            for param in (
                *func.tree.params.posonly_params,
                *func.tree.params.params,
                *func.tree.params.kwonly_params,
            )
            if isinstance(param.default, cst.Name) and param.default.value in {"True", "False"}
        }
        none_guarded, explicit_none_guarded = self._none_guarded_params(func)
        non_none_usage = self._non_none_usage_params(func)
        strip_callsite_none = non_none_usage - none_defaults - none_guarded
        b = self._strip_none_from_results(
            b, strip_callsite_none, "from_non_none_usage"
        )
        callsite_none = {
            r.param_name for r in b
            if "None" in r.inferred_type.split(" | ")
        }
        direct_evidence_types: dict[str, list[str]] = {}
        for evidence in (*a, *b, *c, *h, *i, *j, *k, *l, *m, *n):
            if evidence.hint_only:
                continue
            parts = [
                _strip_type_quotes(p).strip()
                for p in _split_union_like(evidence.inferred_type)
                if _strip_type_quotes(p).strip() not in {"Unknown", "Any", "object"}
            ]
            if parts:
                direct_evidence_types.setdefault(evidence.param_name, []).extend(parts)
        direct_evidence_types = {
            param: list(dict.fromkeys(parts))
            for param, parts in direct_evidence_types.items()
        }
        # A callsite passing only None is not enough to annotate a parameter as
        # None, but it is strong widening evidence when another source provides
        # the concrete type. Keep it out of intersection merging to avoid
        # treating ``T`` vs ``None`` as a conflict.
        b_for_merge = self._strip_none_from_results(
            b, callsite_none, "from_callsite_none_widening"
        )

        f = self.infer_from_literal_default_aliases(func)
        init_alias_blocked = {
            r.param_name for r in (*a, *c, *d, *h, *i, *j, *k, *l, *m, *n)
            if not r.hint_only
        }
        f2 = self.infer_from_init_default_type_aliases(
            func, blocked_params=init_alias_blocked, callsite_results=b,
        )
        g = self.infer_from_init_none_normalization(func)
        # dataclass attribute 유래 결과는 callsite 교집합을 우회해 직접 사용
        a_dataclass = [r for r in a if r.source == "from_dataclass"]
        a_regular   = [r for r in a if r.source != "from_dataclass"]
        dataclass_params = {r.param_name for r in a_dataclass}

        # callee 기반(a, c)과 callsite 기반(b) 교집합 (widening 방지).
        # 일반 isinstance(d_regular)는 intersect_direct=True: hint_only=True이므로
        # Unknown-aware 교집합에서 이미 concrete 타입이 살아남고 힌트는 흡수됨.
        # validation guard는 함수가 허용하는 입력 도메인을 설명하므로 callsite와
        # 교집합하지 않고 union으로 보존한다. 예: str callsite + bytes accept guard.
        d_validation = [r for r in d if "from_validation_guard" in r.source]
        d_regular = [r for r in d if "from_validation_guard" not in r.source]
        callee_merged = _merge_results(a_regular, c)
        b_for_merge = _drop_classmethod_callsite_when_callee_is_wider(
            callee_merged, b_for_merge
        )
        merged = _merge_results(callee_merged, b_for_merge, intersect_direct=True)
        merged = _merge_results(merged, d_regular, intersect_direct=True)
        merged = _merge_results(merged, d_validation)
        merged = _merge_results(merged, h)
        merged = _merge_results(merged, i)
        # Click callback declarations constrain the actual callback call shape,
        # so merge them like callsite evidence instead of widening with union.
        merged = _merge_results(merged, j, intersect_direct=True)
        merged = _merge_results(merged, f)
        merged = _merge_results(merged, f2)
        merged = _merge_results(merged, g)
        merged = _merge_results(merged, k, intersect_direct=True)
        merged = _merge_results(merged, m, intersect_direct=True)
        merged = _merge_results(merged, n, intersect_direct=True)
        merged = _merge_results(merged, l)
        # name pattern fallback: 다른 추론이 direct result를 찾지 못한 param에만 적용
        e = self.infer_from_name_patterns(func)
        if e:
            covered = {r.param_name for r in merged if not r.hint_only}
            e_new = [r for r in e if r.param_name not in covered]
            if e_new:
                merged = _merge_results(merged, e_new)
        # callee(a, c)가 Unknown 없이 concrete type을 추론한 파라미터
        callee_direct = {r.param_name for r in (*a, *c, *h, *i, *j, *k, *l, *m, *n) if not r.hint_only}
        merged_direct = {r.param_name for r in merged if not r.hint_only}
        widening_targets = (
            none_defaults
            | (none_guarded & callsite_none)
            | (callsite_none & (callee_direct | merged_direct))
            # x is None / x is not None 명시적 guard + callee 추론 → widen
            # (if x: 는 empty string check일 수 있어 이 규칙 제외)
            | (explicit_none_guarded & (callee_direct | merged_direct))
        )
        merged = self._apply_none_widening(merged, widening_targets)
        merged = self._apply_receiver_method_narrowing(func, merged)

        import dataclasses as _dc
        if open_return_guard_types:
            adjusted: list[BackwardInferenceResult] = []
            for r in merged:
                guard_parts = open_return_guard_types.get(r.param_name)
                if not guard_parts:
                    adjusted.append(r)
                    continue
                has_direct_evidence = bool(direct_evidence_types.get(r.param_name))
                if has_direct_evidence:
                    merged_parts = [
                        _strip_type_quotes(p).strip()
                        for p in _split_union_like(r.inferred_type)
                        if _strip_type_quotes(p).strip() not in {"Unknown", "Any", "object"}
                    ]
                    parts = list(dict.fromkeys([*merged_parts, *guard_parts]))
                    new_type = _simplify_union(" | ".join(parts))
                    source = r.source
                    if "from_open_return_guard" not in source:
                        source = f"{source}+from_open_return_guard"
                    r = _dc.replace(
                        r,
                        inferred_type=new_type,
                        is_union=" | " in new_type,
                        source=source,
                        hint_only=False,
                    )
                else:
                    r = _dc.replace(r, hint_only=True)
                adjusted.append(r)
            merged = adjusted

        # Heuristic: callsite가 전혀 없거나 전부 Unknown인 경우 callee union → hint_only.
        # callsite 확인 없이 callee union만으로는 실제 타입 불명이기 때문.
        # 예외: union에서 default 타입(None 등)을 제거하면 단일 타입이 되는 경우.
        #   ex) str | None 추론 + default=None → str로 확정 → annotate 허용.
        b_any_params: set[str] = {r.param_name for r in b}
        default_types: dict[str, str] = {
            param.name.value: t
            for param in func.tree.params.params
            if param.default is not None and param.annotation is None
            for t in (self._infer_default_type(param.default),)
            if t is not None
        }
        import dataclasses as _dc
        demoted: list[BackwardInferenceResult] = []
        for r in merged:
            if (not r.hint_only
                    and r.param_name not in b_any_params
                    and r.param_name not in widening_targets
                    and " | " in r.inferred_type
                    and r.source != "from_name_pattern"
                    and "from_validation_guard" not in r.source
                    and "from_callees" not in r.source
                    and "from_click_option_callback" not in r.source
                    and "from_default_callable" not in r.source):
                default_t = default_types.get(r.param_name)
                if default_t:
                    non_default = [p for p in r.inferred_type.split(" | ")
                                   if p.lower() != default_t.lower()]
                    keep = len(non_default) == 1
                else:
                    keep = False
                if not keep:
                    r = _dc.replace(r, hint_only=True)
            demoted.append(r)
        merged = demoted
        # dataclass attribute 유래 결과를 직접 주입 (callsite 교집합·demotion 우회)
        if a_dataclass:
            merged = [r for r in merged if r.param_name not in dataclass_params] + a_dataclass

        # Same-file member type heuristic:
        # param 이름과 같은 class member annotation이 현재 callsite/callee evidence를
        # 포괄하면, 좁은 callsite 타입 대신 member annotation으로 widen한다.
        merged = self._apply_member_type_heuristic(func, merged, [*a, *b, *c, *d, *g, *h, *i, *k, *l, *m, *n])
        member_type_params = {
            r.param_name for r in merged if "from_member_attr" in r.source
        }
        callable_name_params = {
            r.param_name for r in merged
            if "from_self_attr_name_getattr" in r.source
            or "from_callable_inspection" in r.source
        }
        override_assert_params = {
            r.param_name for r in merged if "from_override_assert_parent" in r.source
        }
        class_default_params = {
            r.param_name for r in merged if "from_class_default" in r.source
        }
        default_callable_params = {
            r.param_name for r in merged if "from_default_callable" in r.source
        }
        self_mapping_key_params = {
            r.param_name for r in merged if "from_self_mapping_key" in r.source
        }

        blocked = self._compute_blocked_params(func)

        def _finalize(rs: list[BackwardInferenceResult]) -> list[BackwardInferenceResult]:
            import dataclasses as _dc
            simplified_rs: list[BackwardInferenceResult] = []
            for r in rs:
                simplified = self._simplify_project_subtype_union(r.inferred_type, func.path.module)
                if simplified != r.inferred_type:
                    r = _dc.replace(
                        r,
                        inferred_type=simplified,
                        is_union=" | " in simplified,
                    )
                simplified_rs.append(r)
            rs = self._apply_user_alias_heuristic(func, simplified_rs)
            rs = self._strip_default_placeholder_from_results(func, rs)
            rs = self._strip_name_based_spurious_none(func, rs, callsite_none)
            narrowed_bool_defaults: list[BackwardInferenceResult] = []
            for r in rs:
                if (
                    r.param_name in bool_literal_defaults
                    and ("from_callees" in r.source or "from_external_callees" in r.source)
                    and _is_bool_default_callee_union(r.inferred_type)
                ):
                    r = _dc.replace(
                        r,
                        inferred_type="bool",
                        is_union=False,
                        source=f"{r.source}+from_bool_default",
                        hint_only=False,
                    )
                narrowed_bool_defaults.append(r)
            rs = narrowed_bool_defaults
            rs = self._apply_type_heuristics(rs)
            rs = self._demote_bare_containers(rs)
            # assert_ 함수: None이 callsite나 default에서 비롯된 게 아니면 제거.
            # assert_ 의미론상 None 입력은 caller가 걸러야 할 책임이고,
            # 파라미터에 None이 붙으면 annotation 품질이 낮아짐.
            if func.path.path.split(".")[-1].startswith("assert_"):
                stripped = []
                for r in rs:
                    if ("None" in r.inferred_type.split(" | ")
                            and r.param_name not in none_defaults
                            and r.param_name not in callsite_none):
                        new_type = _remove_from_union(r.inferred_type, "None")
                        if new_type and new_type != r.inferred_type:
                            r = BackwardInferenceResult(
                                param_name=r.param_name,
                                inferred_type=new_type,
                                is_union=" | " in new_type,
                                call_site_count=r.call_site_count,
                                source=r.source,
                                hint_only=r.hint_only,
                            )
                    stripped.append(r)
                rs = stripped
            if USE_LCA_COLLAPSE:
                rs = _apply_lca_to_results(rs)
            rs = [r for r in rs if not _is_static_excluded_param_name(r.param_name)]
            # richness_weight 태깅
            import dataclasses as _dc
            rs = [_dc.replace(r, richness_weight=_richness_weight(r.param_name)) for r in rs]
            return rs

        if not blocked:
            return _finalize(merged)

        # blocked이어도 callsite가 단일 타입으로 수렴하면 그대로 annotation.
        # callee가 미annotated여도 callsite가 확정적이면 타입을 알 수 있음.
        callsite_single = {
            r.param_name for r in b
            if not r.hint_only and " | " not in r.inferred_type
        }
        return _finalize(
            [r for r in merged
             if r.param_name not in blocked
             or r.param_name in callsite_single
             or r.param_name in dataclass_params
             or r.param_name in member_type_params
             or r.param_name in callable_name_params
             or r.param_name in class_default_params
             or r.param_name in default_callable_params
             or r.param_name in self_mapping_key_params
             or r.param_name in override_assert_params
             or r.param_name in validation_params
             or r.hint_only]
        )

    def _open_return_guard_param_types(self, func: PythonFunction) -> dict[str, list[str]]:
        """Return guard types for params whose non-guard path remains open."""
        param_names = set(func.get_signature().params.keys())
        if not param_names:
            return {}

        class _Collector(cst.CSTVisitor):
            def __init__(self) -> None:
                self.guards: dict[str, list[str]] = {}

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return False

            def visit_If(self, node: cst.If) -> bool:
                if node.orelse is not None or not _ValidationGuardCollector._is_return_guard_body(node.body):
                    return True
                for var_name, type_str in _ValidationGuardCollector._extract_accept_guard_types(node.test):
                    if var_name in param_names:
                        self.guards.setdefault(var_name, []).append(type_str)
                return True

        collector = _Collector()
        func.tree.body.visit(collector)
        return {
            name: list(dict.fromkeys(types))
            for name, types in collector.guards.items()
            if types
        }

    def _non_none_usage_params(self, func: PythonFunction) -> set[str]:
        param_names = set(func.get_signature().params.keys())
        if not param_names:
            return set()
        collector = _NonNoneParamUseCollector(param_names)
        func.tree.body.visit(collector)
        return collector.params

    @staticmethod
    def _strip_none_from_results(
        results: list[BackwardInferenceResult],
        params: set[str],
        source_suffix: str,
    ) -> list[BackwardInferenceResult]:
        if not params:
            return results
        import dataclasses as _dc
        stripped: list[BackwardInferenceResult] = []
        for r in results:
            if r.param_name not in params:
                stripped.append(r)
                continue
            parts = [p for p in _split_union_like(r.inferred_type) if p != "None"]
            if len(parts) == len(_split_union_like(r.inferred_type)) or not parts:
                stripped.append(r)
                continue
            new_type = " | ".join(parts)
            stripped.append(_dc.replace(
                r,
                inferred_type=new_type,
                is_union=len(parts) > 1,
                source=f"{r.source}+{source_suffix}",
            ))
        return stripped


    def _same_module_member_types(self, module_name: str) -> dict[str, set[str]]:
        """같은 파일 내 class attribute/NamedTuple field annotation을 이름별로 수집."""
        if module_name in self._member_type_cache:
            return self._member_type_cache[module_name]
        ma = self.ua.mod2analysis.get(module_name)
        result: dict[str, set[str]] = {}
        if ma is None:
            self._member_type_cache[module_name] = result
            return result
        for var in ma.module.all_vars():
            if not isinstance(var, PythonVariable) or not var.in_class:
                continue
            # Only attributes declared directly in the class body, e.g. `x: int`.
            # Instance attributes such as `self.y = y` use cst.Attribute here.
            if not isinstance(var.tree, cst.Name):
                continue
            annot = _annotation_to_str(var.get_signature().annot)
            if not annot:
                continue
            result.setdefault(var.name, set()).add(annot)
        self._member_type_cache[module_name] = result
        return result

    def _class_member_types(self, class_path: ProjectPath) -> dict[str, set[str]]:
        """Collect class attributes declared directly on one class."""
        ma = self.ua.mod2analysis.get(class_path.module)
        result: dict[str, set[str]] = {}
        if ma is None:
            return result
        for var in ma.module.all_vars():
            if (
                not isinstance(var, PythonVariable)
                or var.parent_class != class_path
                or not isinstance(var.tree, cst.Name)
            ):
                continue
            annot = _annotation_to_str(var.get_signature().annot)
            if annot:
                result.setdefault(var.name, set()).add(annot)
        return result

    def _import_aliases(self, module_name: str) -> dict[str, list[str]]:
        if module_name not in self._import_alias_cache:
            ma = self.ua.mod2analysis.get(module_name)
            self._import_alias_cache[module_name] = _import_aliases_for_module(ma) if ma else {}
        return self._import_alias_cache[module_name]

    def _type_expr_name_candidates(self, name: str, context_module: str) -> list[ProjectPath]:
        candidates: list[ProjectPath] = [ProjectPath(context_module, name)]
        if "." in name:
            mod, _, bare = name.rpartition(".")
            if mod and bare:
                candidates.append(ProjectPath(mod, bare))
        for abs_name in self._import_aliases(context_module).get(name, []):
            mod, _, bare = abs_name.rpartition(".")
            if mod and bare:
                candidates.append(ProjectPath(mod, bare))
        return candidates

    def _is_type_alias_assignment(
        self,
        assign: cst.Assign | cst.AnnAssign,
        context_module: str,
        seen: set[tuple[str, str]],
    ) -> bool:
        value = getattr(assign, "value", None)
        if value is None:
            return False
        if isinstance(assign, cst.AnnAssign):
            ann = _EMPTY_MODULE.code_for_node(assign.annotation.annotation)
            if "Final" in ann:
                return False
            if "TypeAlias" in ann:
                return True
        return self._is_type_expr(value, context_module, seen)

    def _is_type_expr(
        self,
        expr: cst.BaseExpression,
        context_module: str,
        seen: set[tuple[str, str]] | None = None,
    ) -> bool:
        seen = seen or set()
        if isinstance(expr, cst.Name):
            name = expr.value
            if name in {
                "Any", "Callable", "ClassVar", "Dict", "Final", "FrozenSet",
                "Iterable", "Iterator", "List", "Literal", "Mapping",
                "MutableMapping", "MutableSequence", "MutableSet", "Never",
                "NoReturn", "None", "Optional", "Protocol", "Sequence", "Self",
                "Set", "Tuple", "Type", "TypeAlias", "Union", "bool",
                "bytearray", "bytes", "complex", "dict", "float", "frozenset",
                "int", "list", "object", "set", "str", "tuple", "type",
            }:
                return True
            saw_candidate = False
            for path in self._type_expr_name_candidates(name, context_module):
                key = (path.module, path.path)
                if key in seen:
                    continue
                elem = self.ua.path2elem.get(path)
                if elem is None:
                    continue
                saw_candidate = True
                if isinstance(elem, PythonClass):
                    return True
                if isinstance(elem, PythonVariable) and not elem.in_class:
                    next_seen = set(seen)
                    next_seen.add(key)
                    if any(
                        self._is_type_alias_assignment(a, elem.path.module, next_seen)
                        for a in elem.assignments
                    ):
                        return True
            if saw_candidate:
                return False
            bare = name.lstrip("_")
            return bool(bare and bare[0].isupper() and not bare.isupper())

        if isinstance(expr, cst.Attribute):
            code = _EMPTY_MODULE.code_for_node(expr)
            if code.startswith(("typing.", "typing_extensions.", "collections.abc.")):
                return True
            for path in self._type_expr_name_candidates(code, context_module):
                key = (path.module, path.path)
                if key in seen:
                    continue
                elem = self.ua.path2elem.get(path)
                if isinstance(elem, PythonClass):
                    return True
                if isinstance(elem, PythonVariable) and not elem.in_class:
                    next_seen = set(seen)
                    next_seen.add(key)
                    if any(
                        self._is_type_alias_assignment(a, elem.path.module, next_seen)
                        for a in elem.assignments
                    ):
                        return True
            return False

        if isinstance(expr, cst.BinaryOperation) and isinstance(expr.operator, cst.BitOr):
            return (
                self._is_type_expr(expr.left, context_module, seen)
                and self._is_type_expr(expr.right, context_module, seen)
            )

        if isinstance(expr, cst.Subscript):
            if not self._is_type_expr(expr.value, context_module, seen):
                return False
            head = _EMPTY_MODULE.code_for_node(expr.value).strip()
            is_literal = head in {"Literal", "typing.Literal", "typing_extensions.Literal"}
            for elem in expr.slice:
                if not isinstance(elem, cst.SubscriptElement):
                    continue
                value = elem.slice
                if isinstance(value, cst.Index):
                    inner = value.value
                    if isinstance(inner, cst.Ellipsis):
                        continue
                    if is_literal:
                        continue
                    if not self._is_type_expr(inner, context_module, seen):
                        return False
                elif isinstance(value, cst.Slice):
                    return False
            return True

        if isinstance(expr, cst.SimpleString):
            try:
                inner = ast.literal_eval(expr.value)
            except Exception:
                return False
            if not isinstance(inner, str) or not inner.strip():
                return False
            try:
                parsed = cst.parse_expression(inner)
            except Exception:
                return False
            if self._is_type_expr(parsed, context_module, seen):
                return True
            if isinstance(parsed, cst.Name):
                bare = parsed.value.lstrip("_")
                return bool(bare and bare[0].isupper() and not bare.isupper())
            return False

        return False

    def _resolve_type_alias_value(self, type_name: str, context_module: str) -> tuple[str, str] | None:
        """type alias name을 (alias module, RHS type expression)으로 해석."""
        bare = _strip_type_quotes(type_name).strip()
        if not bare or "[" in bare or bare in {"None", "Any", "Unknown"}:
            return None

        for path in self._type_expr_name_candidates(bare, context_module):
            elem = self.ua.path2elem.get(path)
            if not isinstance(elem, PythonVariable) or elem.in_class:
                continue
            for assign in elem.assignments:
                value = getattr(assign, "value", None)
                if value is not None and self._is_type_alias_assignment(assign, elem.path.module, set()):
                    return elem.path.module, _EMPTY_MODULE.code_for_node(value)
        return None

    def _expand_type_parts(self, type_str: str, context_module: str, depth: int = 0) -> set[str]:
        """Union과 type alias를 확장한 atomic type set 반환."""
        if depth > 6:
            return {_strip_type_quotes(type_str).strip()}
        key = (context_module, type_str)
        if depth == 0 and key in self._alias_expand_cache:
            return self._alias_expand_cache[key]

        result: set[str] = set()
        for part in _split_union_like(type_str):
            part = _strip_type_quotes(part).strip()
            if not part:
                continue
            alias_value = self._resolve_type_alias_value(part, context_module)
            if alias_value is not None:
                alias_module, rhs = alias_value
                result.update(self._expand_type_parts(rhs, alias_module, depth + 1))
            else:
                result.add(part)

        if depth == 0:
            self._alias_expand_cache[key] = result
        return result

    def _available_type_alias_values(
        self, context_module: str, *,
        include_literal: bool = False,
        include_structural: bool = False,
    ) -> list[tuple[str, str, str]]:
        """Return usable alias names with their defining module and RHS expression."""
        candidates: list[str] = []
        seen: set[str] = set()

        for path, elem in self.ua.path2elem.items():
            if path.module != context_module or not isinstance(elem, PythonVariable) or elem.in_class:
                continue
            if elem.name not in seen:
                candidates.append(elem.name)
                seen.add(elem.name)

        for local in self._import_aliases(context_module):
            if local not in seen:
                candidates.append(local)
                seen.add(local)

        aliases: list[tuple[str, str, str]] = []
        for name in candidates:
            if not name or name.startswith("_"):
                continue
            resolved = self._resolve_type_alias_value(name, context_module)
            if resolved is None:
                continue
            alias_module, rhs = resolved
            if (
                _container_union_bases(rhs, require_generic=True) is None
                and not (include_literal and self._literal_values_from_alias_rhs(rhs) is not None)
                and not (
                    include_structural
                    and (
                        self._is_structural_alias_rhs(rhs)
                        or len(_split_union_like(rhs)) > 1
                    )
                )
            ):
                continue
            aliases.append((name, alias_module, rhs))
        return aliases

    @staticmethod
    def _literal_values_from_alias_rhs(rhs: str) -> set[object] | None:
        s = _strip_type_quotes(rhs).strip()
        for prefix in ("Literal[", "typing.Literal[", "typing_extensions.Literal["):
            if not (s.startswith(prefix) and s.endswith("]")):
                continue
            inner = s[len(prefix):-1]
            values: set[object] = set()
            for part in _split_type_args(inner):
                try:
                    import ast as _ast
                    value = _ast.literal_eval(part.strip())
                except Exception:
                    continue
                if isinstance(value, (str, int, bool)):
                    values.add(value)
            return values or None
        return None

    @staticmethod
    def _literal_default_value(node: cst.BaseExpression) -> object | None:
        if isinstance(node, cst.SimpleString):
            try:
                import ast as _ast
                value = _ast.literal_eval(node.value)
            except Exception:
                return None
            return value if isinstance(value, str) else None
        if isinstance(node, cst.Integer):
            try:
                return int(node.value.replace("_", ""), 0)
            except Exception:
                return None
        if isinstance(node, cst.Name):
            if node.value == "True":
                return True
            if node.value == "False":
                return False
        return None

    @staticmethod
    def _literal_alias_matches_param(alias_name: str, param_name: str) -> bool:
        alias = alias_name.rsplit(".", 1)[-1].lower()
        param = param_name.lower()
        for suffix in ("method", "type", "kind", "mode"):
            if alias.endswith(suffix):
                alias = alias[: -len(suffix)]
                break
        return alias == param or alias.endswith(param) or param in alias.split("_")

    def _literal_alias_for_default(
        self,
        default_value: object,
        context_module: str,
        param_name: str | None = None,
    ) -> str | None:
        key = (context_module, repr(default_value), param_name or "")
        if key in self._literal_alias_cache:
            return self._literal_alias_cache[key]

        matches: list[str] = []
        for alias_name, _alias_module, rhs in self._available_type_alias_values(
            context_module, include_literal=True,
        ):
            values = self._literal_values_from_alias_rhs(rhs)
            if values is not None and default_value in values:
                matches.append(alias_name)

        unique = list(dict.fromkeys(matches))
        if len(unique) > 1 and param_name:
            named = [
                alias for alias in unique
                if self._literal_alias_matches_param(alias, param_name)
            ]
            unique = named if len(named) == 1 else unique
        result = unique[0] if len(unique) == 1 else None
        self._literal_alias_cache[key] = result
        return result

    @staticmethod
    def _literal_default_type_name(value: object) -> str | None:
        if isinstance(value, str):
            return "str"
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        return None

    def _init_alias_for_default_type(
        self,
        default_value: object,
        context_module: str,
        param_name: str,
    ) -> str | None:
        """Find a param-name-matching alias whose RHS accepts the default type.

        This is intentionally limited to ``__init__`` callsite-free fallback use:
        e.g. ``style=""`` can use imported ``StyleType = Union[str, Style]``.
        """
        default_type = self._literal_default_type_name(default_value)
        if default_type is None:
            return None

        matches: list[str] = []
        for alias_name, alias_module, rhs in self._available_type_alias_values(
            context_module, include_structural=True,
        ):
            if not self._literal_alias_matches_param(alias_name, param_name):
                continue
            parts = self._expand_type_parts(rhs, alias_module)
            if default_type not in {_strip_type_quotes(p).strip() for p in parts}:
                continue
            # Avoid rewriting to aliases that are just spelling the same type.
            if len(parts) <= 1:
                continue
            matches.append(alias_name)

        unique = list(dict.fromkeys(matches))
        return unique[0] if len(unique) == 1 else None

    def infer_from_literal_default_aliases(
        self, func: PythonFunction
    ) -> list[BackwardInferenceResult]:
        collected: dict[str, list[str]] = {}
        for param in func.tree.params.params:
            if param.annotation is not None or param.default is None:
                continue
            value = self._literal_default_value(param.default)
            if value is None:
                continue
            alias = self._literal_alias_for_default(
                value, func.path.module, param.name.value,
            )
            if alias is not None:
                collected.setdefault(param.name.value, []).append(alias)
        return self._build_results(collected, source="from_user_alias", context_module=func.path.module)

    def infer_from_init_default_type_aliases(
        self,
        func: PythonFunction,
        blocked_params: set[str] | None = None,
        callsite_results: list[BackwardInferenceResult] | None = None,
    ) -> list[BackwardInferenceResult]:
        if func.name != "__init__":
            return []
        blocked_params = blocked_params or set()
        callsite_types: dict[str, set[str]] = {}
        for r in callsite_results or []:
            if r.hint_only:
                continue
            parts = {
                _strip_type_quotes(p).strip()
                for p in _split_union_like(r.inferred_type)
                if _strip_type_quotes(p).strip() not in {"None", "Unknown", "Any"}
            }
            if parts:
                callsite_types.setdefault(r.param_name, set()).update(parts)
        collected: dict[str, list[str]] = {}
        params = [
            *func.tree.params.posonly_params,
            *func.tree.params.params,
            *func.tree.params.kwonly_params,
        ]
        for param in params:
            if (
                param.annotation is not None
                or param.default is None
                or param.name.value in blocked_params
                or param.name.value in ("self", "cls")
            ):
                continue
            value = self._literal_default_value(param.default)
            if value is None:
                continue
            alias = self._init_alias_for_default_type(
                value, func.path.module, param.name.value,
            )
            if alias is not None:
                resolved = self._resolve_type_alias_value(alias, func.path.module)
                if resolved is not None:
                    alias_module, rhs = resolved
                    alias_parts = {
                        _strip_type_quotes(p).strip()
                        for p in self._expand_type_parts(rhs, alias_module)
                    }
                    observed = callsite_types.get(param.name.value, set())
                    if observed and not observed <= alias_parts:
                        continue
                collected.setdefault(param.name.value, []).append(alias)
        return self._build_results(collected, source="from_init_default_alias", context_module=func.path.module)


    def _resolve_project_class_default_annotation(
        self, expr: cst.BaseExpression, ma: ModuleAnalysis, mname: str
    ) -> str | None:
        """Return annotation text for a class object used as a default value.

        ``model_config = BaseConfig`` means the runtime value is the class object,
        so the parameter type is ``type[BaseConfig]`` rather than ``BaseConfig``.
        """
        if not self._is_project_constructor_call(expr, ma, mname):
            return None
        chain = _cst_attr_chain(expr)
        if not chain:
            return None
        return f"type[{chain}]"

    def infer_from_class_default_values(
        self, func: PythonFunction
    ) -> list[BackwardInferenceResult]:
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []
        collected: dict[str, list[str]] = {}
        params = [
            *func.tree.params.posonly_params,
            *func.tree.params.params,
            *func.tree.params.kwonly_params,
        ]
        for param in params:
            if param.annotation is not None or param.default is None:
                continue
            ann = self._resolve_project_class_default_annotation(
                param.default, ma, func.path.module,
            )
            if ann is not None:
                collected.setdefault(param.name.value, []).append(ann)
        return self._build_results(collected, source="from_class_default", context_module=func.path.module)


    def _resolve_default_callable_annotation(
        self, expr: cst.BaseExpression, ma: ModuleAnalysis, mname: str
    ) -> str | None:
        """Return Callable annotation for Default(project_function) defaults."""
        if not isinstance(expr, cst.Call):
            return None
        callee_name = _cst_attr_chain(expr.func)
        if callee_name is None or callee_name.rsplit(".", 1)[-1] != "Default":
            return None
        if len(expr.args) != 1 or expr.args[0].star:
            return None
        default_value = expr.args[0].value
        target = self._resolve_call_expr(default_value, ma, mname)
        if target is None:
            return None
        target_elem = self.ua.path2elem.get(target)
        if not isinstance(target_elem, PythonFunction):
            return None
        target_func = target_elem
        sig = self.annotated_sigs.get(target, target_func.get_signature())
        arg_types: list[str] = []
        for pname, annot in sig.params.items():
            if pname in {"self", "cls"}:
                continue
            if annot is None:
                return None
            arg_types.append(_annot_to_str(annot))
        ret = sig.returns
        if ret is None:
            return None
        return f"Callable[[{', '.join(arg_types)}], {_annot_to_str(ret)}] | DefaultPlaceholder"

    def infer_from_default_callable_values(
        self, func: PythonFunction
    ) -> list[BackwardInferenceResult]:
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []
        collected: dict[str, list[str]] = {}
        params = [
            *func.tree.params.posonly_params,
            *func.tree.params.params,
            *func.tree.params.kwonly_params,
        ]
        for param in params:
            if param.annotation is not None or param.default is None:
                continue
            ann = self._resolve_default_callable_annotation(
                param.default, ma, func.path.module,
            )
            if ann is not None:
                collected.setdefault(param.name.value, []).append(ann)
        return self._build_results(collected, source="from_default_callable", context_module=func.path.module)


    @staticmethod
    def _is_name_is_none(test: cst.BaseExpression, name: str) -> bool:
        return (
            isinstance(test, cst.Comparison)
            and isinstance(test.left, cst.Name)
            and test.left.value == name
            and len(test.comparisons) == 1
            and isinstance(test.comparisons[0].operator, cst.Is)
            and isinstance(test.comparisons[0].comparator, cst.Name)
            and test.comparisons[0].comparator.value == "None"
        )

    @staticmethod
    def _assigned_expr_in_block(block: cst.IndentedBlock, name: str) -> cst.BaseExpression | None:
        for stmt in block.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if not isinstance(small, cst.Assign) or len(small.targets) != 1:
                    continue
                target = small.targets[0].target
                if isinstance(target, cst.Name) and target.value == name:
                    return small.value
        return None

    @staticmethod
    def _param_stored_on_self_after_guard(func: PythonFunction, name: str) -> bool:
        seen_guard = False
        for stmt in func.tree.body.body:
            if isinstance(stmt, cst.If) and BackwardInferenceEngine._is_name_is_none(stmt.test, name):
                seen_guard = True
                continue
            if not seen_guard or not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if not isinstance(small, cst.Assign):
                    continue
                if not isinstance(small.value, cst.Name) or small.value.value != name:
                    continue
                for target in small.targets:
                    t = target.target
                    if (
                            isinstance(t, cst.Attribute)
                            and isinstance(t.value, cst.Name)
                            and t.value.value == "self"
                    ):
                        return True
        return False

    def infer_from_init_none_normalization(
        self, func: PythonFunction
    ) -> list[BackwardInferenceResult]:
        if not func.path.path.endswith(".__init__"):
            return []
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []
        inferrer = self._get_local_inferrer(func, ma, func.path.module)
        collected: dict[str, list[str]] = {}

        for param in func.tree.params.params:
            name = param.name.value
            if name in {"self", "cls"}:
                continue
            if not (isinstance(param.default, cst.Name) and param.default.value == "None"):
                continue
            assigned_expr: cst.BaseExpression | None = None
            for stmt in func.tree.body.body:
                if isinstance(stmt, cst.If) and self._is_name_is_none(stmt.test, name):
                    assigned_expr = self._assigned_expr_in_block(stmt.body, name)
                    break
            if assigned_expr is None:
                continue
            assigned_type = inferrer.expr(assigned_expr)
            if not assigned_type or _contains_unknown_or_never(assigned_type):
                continue
            if " | " in assigned_type or assigned_type == "None":
                continue
            if not self._param_stored_on_self_after_guard(func, name):
                continue
            collected.setdefault(name, []).append(f"{assigned_type} | None")

        return self._build_results(collected, source="from_init_none_normalization", context_module=func.path.module)


    @staticmethod
    def _type_head_and_args(type_str: str) -> tuple[str, list[str] | None]:
        s = _strip_type_quotes(type_str).strip()
        if "[" not in s or not s.endswith("]"):
            return _type_base_name(s), None
        head, rest = s.split("[", 1)
        return _type_base_name(head), _split_type_args(rest[:-1])

    @staticmethod
    def _same_type_atom(left: str, right: str) -> bool:
        l = _strip_type_quotes(left).strip()
        r = _strip_type_quotes(right).strip()
        if l == r:
            return True
        return l.rsplit(".", 1)[-1] == r.rsplit(".", 1)[-1]

    @staticmethod
    def _is_structural_alias_rhs(rhs: str) -> bool:
        head, args = BackwardInferenceEngine._type_head_and_args(rhs)
        return head in {"tuple", "list", "dict", "set", "frozenset"} and bool(args)

    def _alias_covers_type(
        self,
        alias_type: str,
        alias_module: str,
        candidate_type: str,
        candidate_module: str,
        depth: int = 0,
    ) -> bool:
        if depth > 8:
            return False
        alias_type = _strip_type_quotes(alias_type).strip()
        candidate_type = _strip_type_quotes(candidate_type).strip()
        if not alias_type or not candidate_type:
            return False
        if alias_type in {"Any", "object"}:
            return True
        if candidate_type in {"Unknown", "Never"}:
            return False

        alias_value = self._resolve_type_alias_value(alias_type, alias_module)
        if alias_value is not None:
            next_module, rhs = alias_value
            return self._alias_covers_type(rhs, next_module, candidate_type, candidate_module, depth + 1)

        candidate_alias_value = self._resolve_type_alias_value(candidate_type, candidate_module)
        if candidate_alias_value is not None:
            next_module, rhs = candidate_alias_value
            return self._alias_covers_type(alias_type, alias_module, rhs, next_module, depth + 1)

        alias_parts = _split_union_like(alias_type)
        candidate_parts = _split_union_like(candidate_type)
        if len(candidate_parts) > 1:
            return all(
                self._alias_covers_type(alias_type, alias_module, part, candidate_module, depth + 1)
                for part in candidate_parts
            )
        if len(alias_parts) > 1:
            return any(
                self._alias_covers_type(part, alias_module, candidate_type, candidate_module, depth + 1)
                for part in alias_parts
            )

        if self._same_type_atom(alias_type, candidate_type):
            return True

        alias_head, alias_args = self._type_head_and_args(alias_type)
        candidate_head, candidate_args = self._type_head_and_args(candidate_type)
        if alias_head != candidate_head or alias_args is None or candidate_args is None:
            return False

        if alias_head == "tuple":
            alias_variadic = len(alias_args) == 2 and alias_args[1].strip() == "..."
            candidate_variadic = len(candidate_args) == 2 and candidate_args[1].strip() == "..."
            if alias_variadic:
                elem_alias = alias_args[0]
                elems = [candidate_args[0]] if candidate_variadic else candidate_args
                return all(
                    self._alias_covers_type(elem_alias, alias_module, elem, candidate_module, depth + 1)
                    for elem in elems
                )
            if candidate_variadic or len(alias_args) != len(candidate_args):
                return False
            return all(
                self._alias_covers_type(a, alias_module, c, candidate_module, depth + 1)
                for a, c in zip(alias_args, candidate_args)
            )

        if len(alias_args) != len(candidate_args):
            return False
        return all(
            self._alias_covers_type(a, alias_module, c, candidate_module, depth + 1)
            for a, c in zip(alias_args, candidate_args)
        )

    def _alias_shape_matches_type(
        self,
        alias_type: str,
        alias_module: str,
        candidate_type: str,
        candidate_module: str,
        depth: int = 0,
    ) -> bool:
        if depth > 8:
            return False
        alias_type = _strip_type_quotes(alias_type).strip()
        candidate_type = _strip_type_quotes(candidate_type).strip()
        if not alias_type or not candidate_type:
            return False

        # Nested user aliases are intentionally treated as named slots.
        # Example: PatchesT = tuple[tuple[str, ValueT], ...] should accept
        # tuple[tuple[str, object], ...] because ValueT is the semantic leaf.
        if self._resolve_type_alias_value(alias_type, alias_module) is not None:
            return True

        alias_parts = _split_union_like(alias_type)
        candidate_parts = _split_union_like(candidate_type)
        if len(candidate_parts) > 1:
            return all(
                self._alias_shape_matches_type(alias_type, alias_module, part, candidate_module, depth + 1)
                for part in candidate_parts
            )
        if len(alias_parts) > 1:
            return any(
                self._alias_shape_matches_type(part, alias_module, candidate_type, candidate_module, depth + 1)
                for part in alias_parts
            )

        if self._same_type_atom(alias_type, candidate_type):
            return True

        alias_head, alias_args = self._type_head_and_args(alias_type)
        candidate_head, candidate_args = self._type_head_and_args(candidate_type)
        if alias_head != candidate_head or alias_args is None or candidate_args is None:
            return False

        if alias_head == "tuple":
            alias_variadic = len(alias_args) == 2 and alias_args[1].strip() == "..."
            candidate_variadic = len(candidate_args) == 2 and candidate_args[1].strip() == "..."
            if alias_variadic:
                elems = [candidate_args[0]] if candidate_variadic else candidate_args
                return all(
                    self._alias_shape_matches_type(alias_args[0], alias_module, elem, candidate_module, depth + 1)
                    for elem in elems
                )
            if candidate_variadic or len(alias_args) != len(candidate_args):
                return False
            return all(
                self._alias_shape_matches_type(a, alias_module, c, candidate_module, depth + 1)
                for a, c in zip(alias_args, candidate_args)
            )

        if len(alias_args) != len(candidate_args):
            return False
        return all(
            self._alias_shape_matches_type(a, alias_module, c, candidate_module, depth + 1)
            for a, c in zip(alias_args, candidate_args)
        )

    def _collapse_structural_type_to_alias(self, type_str: str, context_module: str) -> str | None:
        key = (context_module, f"struct:{type_str}")
        if key in self._alias_collapse_cache:
            return self._alias_collapse_cache[key]

        matches: list[str] = []
        for alias_name, alias_module, rhs in self._available_type_alias_values(
            context_module, include_structural=True,
        ):
            if alias_name == type_str:
                continue
            if (
                    self._alias_covers_type(rhs, alias_module, type_str, context_module)
                    or self._alias_shape_matches_type(rhs, alias_module, type_str, context_module)
            ):
                matches.append(alias_name)

        unique = list(dict.fromkeys(matches))
        result = unique[0] if len(unique) == 1 else None
        self._alias_collapse_cache[key] = result
        return result

    def _collapse_type_to_user_alias(self, type_str: str, context_module: str) -> str | None:
        direct = (
            self._collapse_container_union_to_alias(type_str, context_module)
            or self._collapse_structural_type_to_alias(type_str, context_module)
        )
        if direct is not None:
            return direct
        nested = self._collapse_nested_user_aliases(type_str, context_module)
        if nested is None or nested == type_str:
            return None
        return (
            self._collapse_container_union_to_alias(nested, context_module)
            or self._collapse_structural_type_to_alias(nested, context_module)
            or nested
        )

    def _rerender_type_for_context(self, type_str: str, context_module: str) -> str:
        """Rewrite propagated type names so they are valid in the target module.

        Callsite types are inferred in the caller's namespace. If that namespace
        used a module alias (for example ``connection._TYPE_SOCKET_OPTIONS``),
        copying the string directly into ``urllib3.util.connection`` is invalid:
        the target module should use its local ``_TYPE_SOCKET_OPTIONS`` alias.
        Keep this conservative and only shorten dotted atoms when the bare name
        resolves to a type alias in the target module.
        """
        s = _strip_type_quotes(type_str).strip()
        if not s:
            return type_str

        parts = _split_union_like(s)
        if len(parts) > 1:
            return " | ".join(self._rerender_type_for_context(p, context_module) for p in parts)

        if "[" in s and s.endswith("]"):
            head, rest = s.split("[", 1)
            head = head.strip()
            inner = rest[:-1]
            if head:
                rendered_head = self._rerender_type_atom_for_context(head, context_module)
                rendered_args = [
                    self._rerender_type_for_context(arg, context_module)
                    if not arg.strip().startswith("[")
                    else arg.strip()
                    for arg in _split_type_args(inner)
                ]
                return f"{rendered_head}[{', '.join(rendered_args)}]"

        return self._rerender_type_atom_for_context(s, context_module)

    def _rerender_type_atom_for_context(self, atom: str, context_module: str) -> str:
        atom = _strip_type_quotes(atom).strip()
        if "." not in atom:
            return atom
        bare = atom.rsplit(".", 1)[-1]
        if self._resolve_type_alias_value(bare, context_module) is not None:
            return bare
        return atom

    def _collapse_nested_user_aliases(self, type_str: str, context_module: str) -> str | None:
        s = _strip_type_quotes(type_str).strip()
        if not s:
            return None
        if s.startswith("Union[") and s.endswith("]"):
            inner = s[len("Union["):-1]
            parts = _split_type_args(inner)
            collapsed_parts = [self._collapse_type_to_user_alias(p, context_module) or p for p in parts]
            collapsed = " | ".join(collapsed_parts)
            return self._collapse_type_to_user_alias(collapsed, context_module) or collapsed
        if s.startswith("typing.Union[") and s.endswith("]"):
            inner = s[len("typing.Union["):-1]
            parts = _split_type_args(inner)
            collapsed_parts = [self._collapse_type_to_user_alias(p, context_module) or p for p in parts]
            collapsed = " | ".join(collapsed_parts)
            return self._collapse_type_to_user_alias(collapsed, context_module) or collapsed
        if "[" not in s or not s.endswith("]"):
            return None
        head, rest = s.split("[", 1)
        args = _split_type_args(rest[:-1])
        collapsed_args = [self._collapse_type_to_user_alias(arg, context_module) or arg for arg in args]
        if collapsed_args == args:
            return None
        return f"{head}[{', '.join(collapsed_args)}]"


    def _collapse_container_union_to_alias(self, type_str: str, context_module: str) -> str | None:
        key = (context_module, type_str)
        if key in self._alias_collapse_cache:
            return self._alias_collapse_cache[key]

        parts = _split_union_like(type_str)
        has_none = any(_strip_type_quotes(p).strip() == "None" for p in parts)
        non_none = " | ".join(
            _strip_type_quotes(p).strip() for p in parts
            if _strip_type_quotes(p).strip() not in {"None", "Unknown", "Any"}
        )
        evidence_bases = _container_union_bases(non_none, require_generic=False)
        if evidence_bases is None or len(evidence_bases) < 2:
            self._alias_collapse_cache[key] = None
            return None

        matches: list[str] = []
        for alias_name, _alias_module, rhs in self._available_type_alias_values(context_module):
            alias_bases = _container_union_bases(rhs, require_generic=True)
            if alias_bases == evidence_bases:
                matches.append(alias_name)

        if len(set(matches)) != 1:
            self._alias_collapse_cache[key] = None
            return None
        alias = matches[0]
        collapsed = f"{alias} | None" if has_none else alias
        self._alias_collapse_cache[key] = collapsed
        return collapsed

    def _apply_user_alias_heuristic(
        self, func: PythonFunction, results: list[BackwardInferenceResult]
    ) -> list[BackwardInferenceResult]:
        import dataclasses as _dc

        rewritten: list[BackwardInferenceResult] = []
        for r in results:
            collapsed = self._collapse_type_to_user_alias(r.inferred_type, func.path.module)
            if collapsed is not None and collapsed != r.inferred_type:
                r = _dc.replace(
                    r,
                    inferred_type=collapsed,
                    is_union=len(_split_union_like(collapsed)) > 1,
                    source=f"{r.source}+from_user_alias",
                )
            rewritten.append(r)
        return rewritten

    def _member_type_covers_evidence(
        self, member_type: str, evidence_types: list[str], context_module: str
    ) -> bool:
        member_parts = self._expand_type_parts(member_type, context_module)
        if not member_parts:
            return False
        # Any/object field로 widen하는 건 정보량이 거의 없어 피한다.
        if member_parts <= {"Any", "object", "Unknown"}:
            return False

        concrete_evidence: list[str] = []
        for evidence in evidence_types:
            for part in self._expand_type_parts(evidence, context_module):
                if part not in {"Unknown", "Any"}:
                    concrete_evidence.append(part)
        if not concrete_evidence:
            return False

        for evidence in dict.fromkeys(concrete_evidence):
            if evidence in member_parts:
                continue
            if any(_is_subtype(evidence, member) for member in member_parts):
                continue
            return False
        return True

    def _apply_member_type_heuristic(
        self,
        func: PythonFunction,
        results: list[BackwardInferenceResult],
        evidence_results: list[BackwardInferenceResult],
    ) -> list[BackwardInferenceResult]:
        """동명 클래스 멤버 타입이 현재 evidence를 포괄하면 그 타입으로 widen."""
        if not func.in_class:
            return results
        if any(get_decorator_name(dec) in {"classmethod", "staticmethod"} for dec in func.tree.decorators):
            return results

        member_types_by_name = self._same_module_member_types(func.path.module)
        if not member_types_by_name:
            return results

        evidence_by_param: dict[str, list[str]] = {}
        single_callee_evidence_params: set[str] = set()
        for r in [*evidence_results, *results]:
            if r.inferred_type:
                evidence_by_param.setdefault(r.param_name, []).append(r.inferred_type)
                if r.hint_only:
                    evidence_by_param[r.param_name].append("Unknown")
                parts = [
                    p for p in _split_union_like(r.inferred_type)
                    if p not in {"Any", "object", "Unknown"}
                ]
                if (
                    not r.hint_only
                    and len(parts) == 1
                    and (
                        "from_callees" in r.source
                        or "from_external_callees" in r.source
                    )
                ):
                    single_callee_evidence_params.add(r.param_name)

        import dataclasses as _dc
        widened: list[BackwardInferenceResult] = []
        for r in results:
            candidates = member_types_by_name.get(r.param_name)
            if not candidates:
                widened.append(r)
                continue
            if r.param_name in single_callee_evidence_params:
                widened.append(r)
                continue
            evidence = evidence_by_param.get(r.param_name, [r.inferred_type])
            passing = sorted(
                cand for cand in candidates
                if cand != r.inferred_type
                and self._member_type_covers_evidence(cand, evidence, func.path.module)
            )
            if len(passing) == 1:
                member_type = passing[0]
                widened.append(_dc.replace(
                    r,
                    inferred_type=member_type,
                    is_union=len(_split_union_like(member_type)) > 1,
                    source=f"{r.source}+from_member_attr",
                    hint_only=False,
                ))
            else:
                widened.append(r)
        return widened

    def infer_from_name_patterns(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """함수명·파라미터명 패턴 기반 휴리스틱 추론 (_FUNC_PARAM_HEURISTICS).

        다른 추론 방법이 실패했을 때 fallback으로만 사용된다.
        """
        func_name = func.path.path.split(".")[-1]
        results = []
        for param_name, annot in func.get_signature().params.items():
            if annot is not None or param_name in ("self", "cls"):
                continue
            inferred = _FUNC_PARAM_HEURISTICS.get((func_name, param_name))
            if inferred:
                results.append(BackwardInferenceResult(
                    param_name=param_name,
                    inferred_type=inferred,
                    is_union=" | " in inferred,
                    call_site_count=0,
                    source="from_name_pattern",
                    hint_only=False,
                ))
        return results

    def _compute_blocked_params(
        self, func: PythonFunction
    ) -> set[str]:
        """annotation 없는 callee에 넘어가는 파라미터 집합을 반환."""
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return set()

        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        blocked: set[str] = set()

        call_finder = _CallFinder(include_nested=True)
        func.tree.body.visit(call_finder)

        for call_node in call_finder.calls:
            callee_path = self._resolve_call_expr(call_node.func, ma, func.path.module, class_path=func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None)
            if callee_path is None:
                continue
            callee_elem = self.ua.path2elem.get(callee_path)
            if not isinstance(callee_elem, PythonFunction):
                from usage_analysis import PythonClass
                if isinstance(callee_elem, PythonClass):
                    init_path = ProjectPath(callee_path.module, f"{callee_path.path}.__init__")
                    callee_elem = self.ua.path2elem.get(init_path)
                if not isinstance(callee_elem, PythonFunction):
                    continue
            callee_sig = self.annotated_sigs.get(callee_path, callee_elem.get_signature())
            if any(v is not None for v in callee_sig.params.values()):
                continue  # annotation 있는 callee는 차단 대상 아님
            for arg in call_node.args:
                if not isinstance(arg.value, cst.Name):
                    continue
                r_param, _, _ = self._trace_to_param(
                    arg.value.value, "", prov_walker, param_names
                )
                if r_param is not None:
                    blocked.add(r_param)

        return blocked

    def _dataclass_attr_types(self, cls_path: "ProjectPath") -> dict[str, str]:
        """cls_path가 @dataclass이면 annotated class-body 멤버 타입 반환, 아니면 빈 dict.

        모듈 AST에서 직접 ClassDef를 찾아 @dataclass 여부와 멤버를 수집하므로
        path2elem에 PythonClass가 없어도 동작한다.
        """
        ma = self.ua.mod2analysis.get(cls_path.module)
        if ma is None:
            return {}
        # 모듈 AST에서 ClassDef 탐색
        parts = cls_path.path.split(".")
        block = list(ma.module.tree.body)
        classdef: cst.ClassDef | None = None
        for part in parts:
            for stmt in block:
                if isinstance(stmt, cst.ClassDef) and stmt.name.value == part:
                    classdef = stmt
                    block = list(stmt.body.body)  # type: ignore[assignment]
                    break
            else:
                return {}
        if classdef is None or not _classdef_is_dataclass(classdef):
            return {}
        # class body AnnAssign 수집
        result: dict[str, str] = {}
        for stmt in classdef.body.body:
            if isinstance(stmt, cst.SimpleStatementLine):
                for small in stmt.body:
                    if isinstance(small, cst.AnnAssign) and isinstance(small.target, cst.Name):
                        t = _annot_to_str(small.annotation)
                        if t:
                            result[small.target.value] = t
        # path2elem의 PythonVariable 보완
        cls_prefix = cls_path.path + "."
        for path, elem in self.ua.path2elem.items():
            if path.module != cls_path.module:
                continue
            if not path.path.startswith(cls_prefix):
                continue
            attr = path.path[len(cls_prefix):]
            if "." in attr or attr in result:
                continue
            if not isinstance(elem, PythonVariable):
                continue
            sig = elem.get_signature()
            if sig.annot is not None:
                result[attr] = _annot_to_str(sig.annot)
        return result

    def _class_attr_types(self, cls_path: "ProjectPath") -> dict[str, str]:
        """하위 호환: _dataclass_attr_types 위임."""
        return self._dataclass_attr_types(cls_path)

    @staticmethod
    def _assigned_names_in_simple_block(block: cst.IndentedBlock) -> set[str] | None:
        names: set[str] = set()
        for stmt in block.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                return None
            for small in stmt.body:
                targets: list[cst.BaseExpression] = []
                if isinstance(small, cst.Assign):
                    targets.extend(t.target for t in small.targets)
                elif isinstance(small, cst.AnnAssign):
                    targets.append(small.target)
                elif isinstance(small, cst.AugAssign):
                    targets.append(small.target)
                for target in targets:
                    if isinstance(target, cst.Name):
                        names.add(target.value)
                    elif isinstance(target, (cst.Tuple, cst.List)):
                        for el in target.elements:
                            inner = el.value if hasattr(el, "value") else el
                            if isinstance(inner, cst.Name):
                                names.add(inner.value)
        return names

    def _bool_param_names(self, func: PythonFunction) -> set[str]:
        sig = func.get_signature()
        updated = self.annotated_sigs.get(func.path)
        out: set[str] = set()
        for name in sig.params:
            annot = (updated.params.get(name) if updated is not None else None) or sig.params.get(name)
            if annot is not None and _annot_to_str(annot) == "bool":
                out.add(name)
        return out

    def _simple_bool_if_unassigned_branch_param(
        self, func: PythonFunction, var_name: str, required_type: str, param_names: set[str]
    ) -> str | None:
        # Only use this as a narrowing signal for a single concrete callee type.
        parts = _split_union_like(required_type)
        if len(parts) != 1 or parts[0] in {"None", "Any", "object", "Unknown"}:
            return None
        if var_name not in param_names:
            return None

        bool_params = self._bool_param_names(func)
        for stmt in func.tree.body.body:
            if not isinstance(stmt, cst.If):
                continue
            if not isinstance(stmt.test, cst.Name) or stmt.test.value not in bool_params:
                continue
            if stmt.test.value == var_name:
                continue
            if not isinstance(stmt.orelse, cst.Else):
                continue
            then_assigned = self._assigned_names_in_simple_block(stmt.body)
            else_assigned = self._assigned_names_in_simple_block(stmt.orelse.body)
            if then_assigned is None or else_assigned is None:
                continue
            then_has = var_name in then_assigned
            else_has = var_name in else_assigned
            if then_has ^ else_has:
                return var_name
        return None

    def infer_from_callees(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """
        func 본문에서 annotated callee를 호출하는 것을 보고 func 자신의 파라미터 타입을 추론.
        assign chain을 역추적해 파라미터까지 도달하면 직접 annotation.
        for-loop container처럼 컨테이너 타입이 불확실하면 LLM hint_only.

        파라미터가 annotation 없는 callee에도 전달되면 해당 파라미터는 추론 불가로 처리.
        (일부 callee만 알고 있을 때 잘못된 타입을 annotation하는 것을 방지)

        예)
            def foo(x_list):
                for x in x_list:
                    z = x
                    goo(z)          # goo(y: int) → z:int → x:int → x_list: hint Iterable[int]
        """
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []

        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        collected_direct: dict[str, list[str]] = {p: [] for p in param_names}
        collected_hint: dict[str, list[str]] = {p: [] for p in param_names}
        collected_dataclass: dict[str, list[str]] = {p: [] for p in param_names}
        blocked_params = self._compute_blocked_params(func) | self._call_default_params(func)
        isinstance_guarded = self._isinstance_guarded_params(func)

        initial_var_types: dict[str, str] = {}
        if (
            func.parent_class is not None
            and any(get_decorator_name(dec) == "classmethod" for dec in func.tree.decorators)
            and func.tree.params.params
            and func.tree.params.params[0].name.value == "cls"
        ):
            class_name = func.parent_class.path.split(".")[-1]
            initial_var_types["cls"] = f"type[{class_name}]"
        var_tracker = _LocalVarTypeTracker(initial_var_types=initial_var_types)
        func.tree.body.visit(var_tracker)

        call_finder = _CallFinder(include_nested=True)
        func.tree.body.visit(call_finder)

        for call_node in call_finder.calls:
            callee_path = self._resolve_call_expr(
                call_node.func, ma, func.path.module,
                class_path=func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None,
                local_vars=var_tracker.var_types,
            )
            if callee_path is None:
                continue

            # annotated_sigs(pipeline이 실시간 갱신) 우선, 없으면 path2elem에서 직접 조회
            callee_elem = self.ua.path2elem.get(callee_path)
            # ClassName(...) 생성자 호출: PythonClass면 __init__으로 fallthrough
            cls_attr_fallback: dict[str, str] = {}
            if not isinstance(callee_elem, PythonFunction):
                from usage_analysis import PythonClass
                init_path = ProjectPath(callee_path.module, f"{callee_path.path}.__init__")
                init_elem = self.ua.path2elem.get(init_path)
                if isinstance(init_elem, PythonFunction):
                    callee_elem = init_elem
                    callee_path = init_path
                else:
                    # path2elem에 PythonClass가 없는 경우도 포함 — AST에서 @dataclass 확인
                    cls_attr_fallback = self._dataclass_attr_types(callee_path)
                    if not cls_attr_fallback:
                        continue
                if not isinstance(callee_elem, PythonFunction) and not cls_attr_fallback:
                    continue
            callee_sig = (
                self.annotated_sigs.get(callee_path, callee_elem.get_signature())
                if isinstance(callee_elem, PythonFunction)
                else None
            )

            if callee_sig is not None and not any(v is not None for v in callee_sig.params.values()):
                if not cls_attr_fallback:
                    continue

            # __init__ 시그니처는 self를 첫 번째 파라미터로 가짐 → 호출 인자와 offset 맞춤
            param_list_full = list(callee_sig.params.keys()) if callee_sig else []
            param_list = [p for p in param_list_full if p not in ("self", "cls")]
            callee_none_defaults = (
                self._none_default_params(callee_elem)
                if isinstance(callee_elem, PythonFunction) else set()
            )

            for i, arg in enumerate(call_node.args):
                if arg.star:  # *args / **kwargs 전개는 위치 추론 불가 → skip
                    continue
                if not isinstance(arg.value, cst.Name):
                    continue
                arg_var = arg.value.value

                from_dc = False
                callee_param_name: str | None = None
                if arg.keyword is not None:
                    kw = arg.keyword.value
                    callee_param_name = kw
                    if callee_sig is not None:
                        annot = callee_sig.params.get(kw)
                    else:
                        annot = None
                    # __init__ 없는 경우 class attribute 타입으로 폴백
                    if annot is None and kw in cls_attr_fallback:
                        required_type = cls_attr_fallback[kw]
                        from_dc = True
                    elif annot is not None:
                        required_type = _annot_to_str(annot)
                    else:
                        continue
                elif i < len(param_list) and callee_sig is not None:
                    callee_param_name = param_list[i]
                    annot = callee_sig.params.get(callee_param_name)
                    if annot is None:
                        continue
                    required_type = _annot_to_str(annot)
                else:
                    continue

                if not required_type:
                    continue
                r_param, r_type, is_hint = self._trace_to_param(
                    arg_var, required_type, prov_walker, param_names
                )
                if r_param is None:
                    r_param = self._simple_bool_if_unassigned_branch_param(
                        func, arg_var, required_type, param_names,
                    )
                    if r_param is not None:
                        r_type = required_type
                        is_hint = False
                if r_param is None or r_param in isinstance_guarded:
                    continue
                caller_none_defaults = self._none_default_params(func)
                if (
                    callee_param_name in callee_none_defaults
                    and "None" in {p.strip() for p in _split_union_like(r_type)}
                    and r_param in param_names
                    and r_param not in caller_none_defaults
                ):
                    # Ambiguous Optional propagated only from callee default=None.
                    # If the caller parameter is also default=None, keep the
                    # Optional because the caller explicitly accepts omission.
                    continue
                if is_hint:
                    collected_hint[r_param].append(r_type)
                else:
                    collected_direct[r_param].append(r_type)
                    if from_dc:
                        collected_dataclass[r_param].append(r_type)

        # multiprocessing.Pool(processes, init_fn, initargs=(arg,...)) 패턴:
        # initargs 원소를 init_fn의 파라미터 타입과 매핑해 현재 함수의 param 타입 추론.
        for call_node in call_finder.calls:
            if isinstance(call_node.func, cst.Attribute):
                fname = call_node.func.attr.value
            elif isinstance(call_node.func, cst.Name):
                fname = call_node.func.value
            else:
                continue
            if fname != "Pool":
                continue
            initializer_expr: cst.BaseExpression | None = None
            initargs_expr: cst.BaseExpression | None = None
            pos = 0
            for arg in call_node.args:
                if arg.keyword is not None:
                    kw = arg.keyword.value
                    if kw == "initializer":
                        initializer_expr = arg.value
                    elif kw == "initargs":
                        initargs_expr = arg.value
                else:
                    pos += 1
                    if pos == 2:
                        initializer_expr = arg.value
                    elif pos == 3:
                        initargs_expr = arg.value
            if initializer_expr is None or initargs_expr is None:
                continue
            if not isinstance(initargs_expr, cst.Tuple):
                continue
            if not isinstance(initializer_expr, cst.Name):
                continue
            init_path = ProjectPath(func.path.module, initializer_expr.value)
            init_elem = self.ua.path2elem.get(init_path)
            if not isinstance(init_elem, PythonFunction):
                continue
            init_sig = self.annotated_sigs.get(init_path, init_elem.get_signature())
            init_params = [p for p in init_sig.params if p not in ("self", "cls")]
            for i, element in enumerate(initargs_expr.elements):
                if i >= len(init_params):
                    break
                if not isinstance(element.value, cst.Name):
                    continue
                annot = init_sig.params.get(init_params[i])
                if annot is None:
                    continue
                r_param, r_type, is_hint = self._trace_to_param(
                    element.value.value, _annot_to_str(annot), prov_walker, param_names
                )
                if r_param is None:
                    continue
                if is_hint:
                    collected_hint[r_param].append(r_type)
                else:
                    collected_direct[r_param].append(r_type)

        # annotation 없는 callee에 넘어간 파라미터:
        # direct annotation 불가, 알려진 타입 + Unknown을 hint_only로 보존.
        # 예) goo(x: int), hoo(x: float), ioo(x) → hint: int | float | Unknown
        for p in blocked_params:
            known = list(dict.fromkeys(
                collected_direct.pop(p, []) + collected_hint.pop(p, [])
            ))
            if known:
                collected_hint[p] = list(dict.fromkeys(known + ["Unknown"]))

        # 여러 callee가 같은 파라미터를 제약할 때 union 대신 intersection 사용.
        # 파라미터는 모든 callee를 동시에 만족해야 하므로.
        # 교집합이 공집합이면 conflict → 해당 파라미터 제외 (LLM 담당).
        intersected_direct: dict[str, list[str]] = {}
        for param, type_strs in collected_direct.items():
            if not type_strs:
                continue
            constraint_sets = [set(t.split(" | ")) for t in type_strs]
            result = _intersect_callee_constraints(constraint_sets)
            if result:
                intersected_direct[param] = list(result)

        direct = self._build_results(intersected_direct, source="from_callees", context_module=func.path.module)
        hints  = self._build_results(collected_hint,     source="from_callees", hint_only=True, context_module=func.path.module)
        # dataclass attribute로부터 온 타입: callsite 교집합 없이 직접 사용
        intersected_dataclass: dict[str, list[str]] = {}
        for param, type_strs in collected_dataclass.items():
            if not type_strs:
                continue
            constraint_sets = [set(t.split(" | ")) for t in type_strs]
            result = _intersect_callee_constraints(constraint_sets)
            if result:
                intersected_dataclass[param] = list(result)
        dataclass_direct = self._build_results(intersected_dataclass, source="from_dataclass", context_module=func.path.module)
        return direct + hints + dataclass_direct

    def _trace_to_param(
        self,
        var_name: str,
        required_type: str,
        walker: _ProvenanceWalker,
        param_names: set[str],
        call_id: int | None = None,
        depth: int = 0,
    ) -> tuple[str | None, str | None, bool]:
        """
        변수를 역추적해 파라미터에 도달하면 (param_name, type, hint_only) 반환.
        도달 불가면 (None, None, False).
        - hint_only=False: 직접 annotation 가능 (assign chain만 거친 경우)
        - hint_only=True: for-loop container 등 컨테이너 타입 불확실
        """
        if depth > 10:
            return None, None, False
        prov = walker.get_at_call(var_name, call_id)
        match prov:
            case ("param", p):
                return p, required_type, False
            case ("assign", src):
                return self._trace_to_param(src, required_type, walker, param_names, call_id=call_id, depth=depth + 1)
            case ("for_target", container) if container is not None:
                # container를 역추적하되, 컨테이너 타입은 불확실 → hint_only
                r_param, _, _ = self._trace_to_param(
                    container, f"Iterable[{required_type}]", walker, param_names,
                    call_id=call_id, depth=depth + 1
                )
                if r_param is not None:
                    return r_param, f"Iterable[{required_type}]", True
                return None, None, False
            case _:
                return None, None, False

    def warm_callsite_arg_type_cache(self, func: PythonFunction) -> None:
        """Evaluate direct callsite argument expressions in the parent process.

        Multiprocessing workers may read Jedi caches but must not populate them.
        This warm-up keeps external return aliases such as canonicalize_name() ->
        NormalizedName available when workers later run infer_from_callsites().
        """
        param_list = list(func.get_signature().params.keys())
        if not param_list:
            return

        vararg_idx: int | None = None
        star_arg = func.tree.params.star_arg
        if isinstance(star_arg, cst.Param):
            vararg_name = star_arg.name.value
            if vararg_name in param_list:
                vararg_idx = param_list.index(vararg_name)

        def _map_positional(i: int) -> str | None:
            if vararg_idx is not None and i >= vararg_idx:
                return param_list[vararg_idx]
            return param_list[i] if i < len(param_list) else None

        def _unbound_offset(call_node: cst.Call) -> int:
            if not isinstance(call_node.func, cst.Attribute) or not call_node.args:
                return 0
            first = call_node.args[0]
            if first.keyword is not None or first.star:
                return 0
            if isinstance(first.value, cst.Name) and first.value.value in ("self", "cls"):
                return 1
            return 0

        for usage in self.ua.used2user.get(func.path, []):
            caller_func = self.ua.path2elem.get(usage.user)
            if not isinstance(caller_func, PythonFunction):
                continue
            ma = self.ua.mod2analysis.get(usage.user.module)
            if ma is None:
                continue

            caller_local_vars: dict[str, str] | None = None
            if not usage.is_certain:
                vt = _LocalVarTypeTracker(ma.module_dict_map)
                caller_func.tree.body.visit(vt)
                caller_local_vars = vt.var_types

            caller_class_path = (
                caller_func.parent_class.path if caller_func.parent_class is not None else None
            )
            finder = _TargetCallFinder(
                func.path, ma, self.ua, usage.user.module,
                local_vars=caller_local_vars,
                caller_class_path=caller_class_path,
            )
            caller_func.tree.body.visit(finder)
            if not usage.is_certain and not finder.matching_calls:
                continue

            for call_node in finder.matching_calls:
                cid = id(call_node)
                offset = _unbound_offset(call_node)
                for i, arg in enumerate(call_node.args):
                    if arg.star:
                        continue
                    if arg.keyword is not None:
                        if arg.keyword.value in param_list:
                            self._infer_arg_type(arg.value, caller_func, ma, usage.user.module, call_id=cid)
                    else:
                        if i < offset:
                            continue
                        if _map_positional(i - offset) is not None:
                            self._infer_arg_type(arg.value, caller_func, ma, usage.user.module, call_id=cid)

    def infer_from_callsites(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """
        func를 호출하는 모든 call site를 역으로 탐색해
        func의 파라미터 타입을 추론. cross-file 포함.

        타입을 알 수 없는 callsite가 하나라도 있으면 해당 파라미터는 추론 차단.
        (일부 callsite만 알고 있을 때 잘못된 타입을 annotation하는 것을 방지)

        예) goo(y: int)에서 zoo(y) 호출 → zoo의 z: int
        """
        param_list = list(func.get_signature().params.keys())
        if not param_list:
            return []

        collected: dict[str, list[str]] = {p: [] for p in param_list}
        blocked_params: set[str] = set()

        # *args 위치 찾기: 이 인덱스 이후의 positional arg는 모두 vararg에 해당
        vararg_idx: int | None = None
        star_arg = func.tree.params.star_arg
        if isinstance(star_arg, cst.Param):
            vararg_name = star_arg.name.value
            if vararg_name in param_list:
                vararg_idx = param_list.index(vararg_name)

        def _map_positional(i: int) -> str | None:
            """positional arg 인덱스 → param 이름. vararg 넘어가면 vararg로 고정."""
            if vararg_idx is not None and i >= vararg_idx:
                return param_list[vararg_idx]
            return param_list[i] if i < len(param_list) else None

        def _unbound_offset(call_node: cst.Call) -> int:
            """ClassName.method(self, ...) 형태의 unbound call이면 1, 아니면 0.
            self/cls가 제외된 param_list에서 positional 매핑이 1 밀리는 것을 보정."""
            if not isinstance(call_node.func, cst.Attribute):
                return 0
            if not call_node.args:
                return 0
            first = call_node.args[0]
            if first.keyword is not None or first.star:
                return 0
            if isinstance(first.value, cst.Name) and first.value.value in ("self", "cls"):
                return 1
            return 0

        def _is_recursive_same_param(
            caller_func: PythonFunction,
            target_param: str,
            arg_expr: cst.BaseExpression,
        ) -> bool:
            """Ignore f(x)->f(x) as callsite evidence for x.

            Recursive pass-through gives no new type information and should not
            turn an otherwise useful parameter into an Unknown-blocked one.
            """
            return (
                caller_func.path == func.path
                and isinstance(arg_expr, cst.Name)
                and arg_expr.value == target_param
            )

        for usage in self.ua.used2user.get(func.path, []):
            caller_func = self.ua.path2elem.get(usage.user)
            if not isinstance(caller_func, PythonFunction):
                continue

            ma = self.ua.mod2analysis.get(usage.user.module)
            if ma is None:
                continue

            # caller 본문에서 func를 호출하는 Call 노드만 수집.
            # uncertain usage는 local_vars로 재검증 — app.run처럼 instance method call이
            # usage analysis에서 uncertain으로 분류되는 케이스를 복구.
            caller_local_vars: dict[str, str] | None = None
            if not usage.is_certain:
                vt = _LocalVarTypeTracker(ma.module_dict_map)
                caller_func.tree.body.visit(vt)
                caller_local_vars = vt.var_types

            caller_class_path = (
                caller_func.parent_class.path if caller_func.parent_class is not None else None
            )
            finder = _TargetCallFinder(
                func.path, ma, self.ua, usage.user.module,
                local_vars=caller_local_vars,
                caller_class_path=caller_class_path,
            )
            caller_func.tree.body.visit(finder)
            # uncertain usage인데 local_vars로도 matching call을 못 찾으면 skip
            if not usage.is_certain and not finder.matching_calls:
                continue

            for call_node in finder.matching_calls:
                cid = id(call_node)
                offset = _unbound_offset(call_node)
                for i, arg in enumerate(call_node.args):
                    if arg.star:  # *args / **kwargs 전개는 위치 추론 불가 → skip
                        continue
                    if arg.keyword is not None:
                        kw = arg.keyword.value
                        if kw not in collected:
                            continue
                        if _is_recursive_same_param(caller_func, kw, arg.value):
                            continue
                        t = self._infer_arg_type(arg.value, caller_func, ma, usage.user.module, call_id=cid)
                        if t:
                            collected[kw].append(t)
                        else:
                            blocked_params.add(kw)
                    else:
                        if i < offset:  # unbound call의 self/cls 인수는 매핑 skip
                            continue
                        p = _map_positional(i - offset)
                        if p is None:
                            continue
                        if _is_recursive_same_param(caller_func, p, arg.value):
                            continue
                        t = self._infer_arg_type(arg.value, caller_func, ma, usage.user.module, call_id=cid)
                        if t:
                            collected[p].append(t)
                        else:
                            blocked_params.add(p)

        # Module-level 호출 스캔 (used2user에 잡히지 않는 모듈 최상위 call site)
        for mname, ma in self.ua.mod2analysis.items():
            finder = _TargetCallFinder(func.path, ma, self.ua, mname, local_vars=None)
            ma.module.tree.visit(finder)
            for call_node in finder.matching_calls:
                offset = _unbound_offset(call_node)
                for i, arg in enumerate(call_node.args):
                    if arg.star:
                        continue
                    if arg.keyword is not None:
                        kw = arg.keyword.value
                        if kw not in collected:
                            continue
                        t = self._infer_arg_type(arg.value, None)
                        if t:
                            collected[kw].append(t)
                        else:
                            blocked_params.add(kw)
                    else:
                        if i < offset:
                            continue
                        p = _map_positional(i - offset)
                        if p is None:
                            continue
                        t = self._infer_arg_type(arg.value, None)
                        if t:
                            collected[p].append(t)
                        else:
                            blocked_params.add(p)

        # Module dict 경유 호출 스캔
        # used2user에 잡히지 않는 `lang = languages[x]; lang.method(args)` 패턴 처리
        for caller_mname in self._module_dict_reverse.get(func.path.module, []):
            caller_ma = self.ua.mod2analysis.get(caller_mname)
            if caller_ma is None:
                continue
            dict_map = self._effective_dict_maps.get(caller_mname, {})
            for caller_path, caller_elem in self.ua.path2elem.items():
                if caller_path.module != caller_mname:
                    continue
                if not isinstance(caller_elem, PythonFunction):
                    continue
                vt = _LocalVarTypeTracker(dict_map)
                caller_elem.tree.body.visit(vt)
                if not any(v.startswith(_MODULE_DICT_SENTINEL) for v in vt.var_types.values()):
                    continue
                caller_class_path = (
                    caller_elem.parent_class.path if caller_elem.parent_class is not None else None
                )
                finder = _TargetCallFinder(
                    func.path, caller_ma, self.ua, caller_mname,
                    local_vars=vt.var_types,
                    caller_class_path=caller_class_path,
                )
                caller_elem.tree.body.visit(finder)
                for call_node in finder.matching_calls:
                    cid = id(call_node)
                    offset = _unbound_offset(call_node)
                    for i, arg in enumerate(call_node.args):
                        if arg.star:
                            continue
                        if arg.keyword is not None:
                            kw = arg.keyword.value
                            if kw not in collected:
                                continue
                            if _is_recursive_same_param(caller_elem, kw, arg.value):
                                continue
                            t = self._infer_arg_type(arg.value, caller_elem, caller_ma, caller_mname, call_id=cid)
                            if t:
                                collected[kw].append(t)
                            else:
                                blocked_params.add(kw)
                        else:
                            if i < offset:
                                continue
                            p = _map_positional(i - offset)
                            if p is None:
                                continue
                            if _is_recursive_same_param(caller_elem, p, arg.value):
                                continue
                            t = self._infer_arg_type(arg.value, caller_elem, caller_ma, caller_mname, call_id=cid)
                            if t:
                                collected[p].append(t)
                            else:
                                blocked_params.add(p)

        # Function dict 경유 직접 호출 스캔
        # 예: process_fn = FNS[key]; process_fn(pattern, filename) 에서
        # FNS value 후보 함수들 각각으로 callsite 타입을 전파한다.
        for caller_mname in self._function_dict_reverse.get(func.path, []):
            caller_ma = self.ua.mod2analysis.get(caller_mname)
            if caller_ma is None:
                continue
            dict_map = self._effective_dict_maps.get(caller_mname, {})
            for caller_path, caller_elem in self.ua.path2elem.items():
                if caller_path.module != caller_mname:
                    continue
                if not isinstance(caller_elem, PythonFunction):
                    continue
                vt = _LocalVarTypeTracker(dict_map)
                caller_elem.tree.body.visit(vt)
                target_names = {
                    name for name, value in vt.var_types.items()
                    if value.startswith(_FUNCTION_DICT_SENTINEL)
                    and func.path in _parse_function_dict_sentinel(value)
                }
                if not target_names:
                    continue
                call_finder = _CallFinder()
                caller_elem.tree.body.visit(call_finder)
                for call_node in call_finder.calls:
                    if not isinstance(call_node.func, cst.Name):
                        continue
                    if call_node.func.value not in target_names:
                        continue
                    cid = id(call_node)
                    for i, arg in enumerate(call_node.args):
                        if arg.star:
                            continue
                        if arg.keyword is not None:
                            kw = arg.keyword.value
                            if kw not in collected:
                                continue
                            if _is_recursive_same_param(caller_elem, kw, arg.value):
                                continue
                            t = self._infer_arg_type(arg.value, caller_elem, caller_ma, caller_mname, call_id=cid)
                            if t:
                                collected[kw].append(t)
                            else:
                                blocked_params.add(kw)
                        else:
                            p = _map_positional(i)
                            if p is None:
                                continue
                            if _is_recursive_same_param(caller_elem, p, arg.value):
                                continue
                            t = self._infer_arg_type(arg.value, caller_elem, caller_ma, caller_mname, call_id=cid)
                            if t:
                                collected[p].append(t)
                            else:
                                blocked_params.add(p)

        # Pool 역방향 패턴: func가 multiprocessing.Pool의 initializer로 쓰이는 경우
        # Pool(n, func, initargs=(arg,...)) → func.param_i ← arg_i 타입
        for usage in self.ua.used2user.get(func.path, []):
            caller_func = self.ua.path2elem.get(usage.user)
            if not isinstance(caller_func, PythonFunction):
                continue
            ma = self.ua.mod2analysis.get(usage.user.module)
            if ma is None:
                continue
            call_finder_pool = _CallFinder()
            caller_func.tree.body.visit(call_finder_pool)
            for call_node in call_finder_pool.calls:
                if isinstance(call_node.func, cst.Attribute):
                    fname = call_node.func.attr.value
                elif isinstance(call_node.func, cst.Name):
                    fname = call_node.func.value
                else:
                    continue
                if fname != "Pool":
                    continue
                # initializer가 func인지 확인
                initializer_expr: cst.BaseExpression | None = None
                initargs_expr: cst.BaseExpression | None = None
                pos = 0
                for arg in call_node.args:
                    if arg.keyword is not None:
                        kw = arg.keyword.value
                        if kw == "initializer":
                            initializer_expr = arg.value
                        elif kw == "initargs":
                            initargs_expr = arg.value
                    else:
                        pos += 1
                        if pos == 2:
                            initializer_expr = arg.value
                        elif pos == 3:
                            initargs_expr = arg.value
                if not isinstance(initializer_expr, cst.Name):
                    continue
                if initializer_expr.value != func.path.path.split(".")[-1]:
                    continue
                if initargs_expr is None or not isinstance(initargs_expr, cst.Tuple):
                    continue
                for i, element in enumerate(initargs_expr.elements):
                    if i >= len(param_list):
                        break
                    if not isinstance(element.value, cst.Name):
                        continue
                    t = self._infer_arg_type(element.value, caller_func, ma, usage.user.module)
                    if t:
                        collected[param_list[i]].append(t)
                    else:
                        blocked_params.add(param_list[i])

        # 인스턴스 메서드 callsite 보완 스캔:
        # app = Cls(); app.method(x) 패턴은 libcst가 Cls.method로 resolve 못해
        # used2user에 잡히지 않는다. _LocalInferrer._vars 기반으로 보완 탐색.
        if "." in func.path.path:
            target_class_bare = func.path.path.rsplit(".", 1)[0].split(".")[-1]
            seen_callers: set[ProjectPath] = {
                usage.user
                for usage in self.ua.used2user.get(func.path, [])
                if usage.is_certain
            }
            for mname, ma in self.ua.mod2analysis.items():
                for elem in ma.module.all_elements():
                    if not isinstance(elem, PythonFunction):
                        continue
                    if elem.path in seen_callers:
                        continue
                    inferrer = self._get_local_inferrer(elem, ma, mname)
                    # 빠른 필터: _vars에 target class 타입이 없으면 skip
                    if not any(
                        v.split(".")[-1] == target_class_bare
                        for v in inferrer._vars.values()
                    ):
                        continue
                    finder = _TargetCallFinder(
                        func.path, ma, self.ua, mname, local_vars=inferrer._vars
                    )
                    elem.tree.body.visit(finder)
                    for call_node in finder.matching_calls:
                        cid = id(call_node)
                        offset = _unbound_offset(call_node)
                        for i, arg in enumerate(call_node.args):
                            if arg.star:
                                continue
                            if arg.keyword is not None:
                                kw = arg.keyword.value
                                if kw not in collected:
                                    continue
                                if _is_recursive_same_param(elem, kw, arg.value):
                                    continue
                                t = self._infer_arg_type(arg.value, elem, ma, mname, call_id=cid)
                                if t:
                                    collected[kw].append(t)
                                else:
                                    blocked_params.add(kw)
                            else:
                                if i < offset:
                                    continue
                                p = _map_positional(i - offset)
                                if p is None:
                                    continue
                                if _is_recursive_same_param(elem, p, arg.value):
                                    continue
                                t = self._infer_arg_type(arg.value, elem, ma, mname, call_id=cid)
                                if t:
                                    collected[p].append(t)
                                else:
                                    blocked_params.add(p)

        # Empty container literals such as `{}` are not precise enough to annotate
        # as `dict`. If mixed with concrete callsites, they must block direct
        # annotation instead of being filtered away and leaving the concrete type.
        for p, values in list(collected.items()):
            normalized_values: list[str] = []
            saw_empty_container = False
            for t in values:
                bare = _empty_container_bottom_to_bare(t)
                if bare is not None:
                    saw_empty_container = True
                    normalized_values.append(bare)
                else:
                    normalized_values.append(t)
            if saw_empty_container:
                blocked_params.add(p)
                collected[p] = normalized_values

        # Unknown callsite가 있는 파라미터: 알려진 타입은 hint_only로 보존.
        # 완전히 버리면 callee 결과와 충돌 감지 불가 (conflict → discard 정책).
        direct_collected = {p: v for p, v in collected.items() if p not in blocked_params}
        hint_collected   = {p: v for p, v in collected.items()
                            if p in blocked_params and v}

        direct = self._build_results(direct_collected, source="from_callsites", context_module=func.path.module)
        hints  = self._build_results(hint_collected,   source="from_callsites", hint_only=True, context_module=func.path.module)
        return direct + hints

    def _none_guarded_params(
        self, func: PythonFunction
    ) -> tuple[set[str], set[str]]:
        """함수 본문에서 None 검사 패턴을 감지한 파라미터 집합 반환.

        반환: (none_guarded, explicit_none_guarded)
          - none_guarded:          x is None / x is not None / if x: / if not x:
          - explicit_none_guarded: x is None / x is not None 만 (명시적 None 비교)

        widening 정책:
          - none_guarded:          callsite None 또는 default=None이 있을 때만 widen
          - explicit_none_guarded: callee direct 추론이 있을 때도 widen 허용
            (if x: 는 empty string check일 수 있어 단독 widen 금지)
        """
        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        all_guarded: set[str] = set()
        explicit_guarded: set[str] = set()

        collector = _NoneCheckCollector()
        func.tree.body.visit(collector)

        def _resolve(var_name: str) -> str | None:
            if var_name in param_names:
                return var_name
            r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
            return r_param

        for var_name in collector.explicit_none_checked:
            p = _resolve(var_name)
            if p:
                all_guarded.add(p)
                explicit_guarded.add(p)
        for var_name in collector.truthy_none_checked:
            p = _resolve(var_name)
            if p:
                all_guarded.add(p)

        return all_guarded, explicit_guarded

    def _isinstance_guarded_params(self, func: PythonFunction) -> set[str]:
        """else가 있는 isinstance guard에서 narrowed된 파라미터 집합.

        이 파라미터들은 if 분기 내 callee 호출에서 타입이 좁혀진 상태로 전달되므로
        전체 파라미터 타입은 알 수 없음(Any). callee 기반 추론에서 제외.
        """
        collector = _IsinstanceGuardedVarCollector()
        func.tree.body.visit(collector)
        if not collector.guarded:
            return set()
        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        result: set[str] = set()
        for var_name in collector.guarded:
            if var_name in param_names:
                result.add(var_name)
            else:
                r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
                if r_param is not None:
                    result.add(r_param)
        return result

    @staticmethod
    def _is_default_placeholder_type(type_part: str) -> bool:
        base = _strip_type_quotes(type_part).strip()
        if "[" in base:
            base = base.split("[", 1)[0].strip()
        return base == "DefaultPlaceholder" or base.endswith(".DefaultPlaceholder")

    def _default_placeholder_guarded_params(self, func: PythonFunction) -> set[str]:
        class _Collector(cst.CSTVisitor):
            def __init__(self) -> None:
                self.vars: set[str] = set()

            def visit_Call(self, node: cst.Call) -> None:
                if not (isinstance(node.func, cst.Name) and node.func.value == "isinstance"):
                    return
                if len(node.args) < 2:
                    return
                value = node.args[0].value
                type_expr = node.args[1].value
                if not isinstance(value, cst.Name):
                    return
                type_str = _isinstance_type_str(type_expr)
                if type_str is None:
                    return
                parts = [_strip_type_quotes(p).strip() for p in _split_union_like(type_str)]
                if any(BackwardInferenceEngine._is_default_placeholder_type(p) for p in parts):
                    self.vars.add(value.value)

        collector = _Collector()
        func.tree.body.visit(collector)
        if not collector.vars:
            return set()
        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        result: set[str] = set()
        for var_name in collector.vars:
            if var_name in param_names:
                result.add(var_name)
            else:
                r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
                if r_param is not None:
                    result.add(r_param)
        return result

    def _strip_default_placeholder_from_results(
        self, func: PythonFunction, results: list[BackwardInferenceResult]
    ) -> list[BackwardInferenceResult]:
        guarded = self._default_placeholder_guarded_params(func)
        out: list[BackwardInferenceResult] = []
        import dataclasses as _dc
        for r in results:
            if r.param_name in guarded:
                out.append(r)
                continue
            parts = _split_union_like(r.inferred_type)
            kept = [p for p in parts if not self._is_default_placeholder_type(p)]
            if len(kept) == len(parts):
                out.append(r)
            elif kept:
                new_type = " | ".join(kept)
                out.append(_dc.replace(
                    r,
                    inferred_type=new_type,
                    is_union=" | " in new_type,
                ))
        return out

    def _strip_name_based_spurious_none(
        self,
        func: PythonFunction,
        results: list[BackwardInferenceResult],
        callsite_none: set[str],
    ) -> list[BackwardInferenceResult]:
        """Drop weak None from parse_* target params and simple decompress inputs.

        Guards like ``if not url`` are common empty-string/empty-bytes checks and
        should not by themselves widen parser/decompress input types to Optional.
        Keep None only when there is explicit evidence: default None, an
        is-None/is-not-None check, isinstance(x, None), or an actual None callsite.
        """
        target_params = self._spurious_none_target_params(func)
        if not target_params:
            return results
        explicit_none = (
            self._none_default_params(func)
            | self._explicit_none_checked_params(func)
            | callsite_none
        )
        out: list[BackwardInferenceResult] = []
        import dataclasses as _dc
        for r in results:
            if r.param_name not in target_params or r.param_name in explicit_none:
                out.append(r)
                continue
            parts = _split_union_like(r.inferred_type)
            if "None" not in parts:
                out.append(r)
                continue
            kept = [p for p in parts if p != "None"]
            if not kept:
                out.append(r)
                continue
            new_type = " | ".join(kept)
            out.append(_dc.replace(
                r,
                inferred_type=new_type,
                is_union=" | " in new_type,
            ))
        return out

    @staticmethod
    def _spurious_none_target_params(func: PythonFunction) -> set[str]:
        func_name = func.path.path.split(".")[-1]
        params = [
            p.name.value
            for p in (*func.tree.params.params, *func.tree.params.kwonly_params)
            if p.name.value not in {"self", "cls"}
        ]
        if func_name.startswith("parse_"):
            suffix = func_name[len("parse_"):]
            return {suffix} if suffix in params else set()
        if func_name == "decompress" and len(params) == 1:
            return {params[0]}
        return set()

    def _explicit_none_checked_params(self, func: PythonFunction) -> set[str]:
        param_names = set(func.get_signature().params.keys())
        if not param_names:
            return set()

        class _Collector(cst.CSTVisitor):
            def __init__(self) -> None:
                self.vars: set[str] = set()

            def _record_name(self, node: cst.BaseExpression) -> None:
                if isinstance(node, cst.Name):
                    self.vars.add(node.value)

            def visit_Comparison(self, node: cst.Comparison) -> None:
                left = node.left
                for target in node.comparisons:
                    op = target.operator
                    comp = target.comparator
                    if isinstance(op, (cst.Is, cst.IsNot)):
                        if isinstance(comp, cst.Name) and comp.value == "None":
                            self._record_name(left)
                        if isinstance(left, cst.Name) and left.value == "None":
                            self._record_name(comp)
                    left = comp

            def visit_Call(self, node: cst.Call) -> None:
                if not (
                    isinstance(node.func, cst.Name)
                    and node.func.value == "isinstance"
                    and len(node.args) >= 2
                ):
                    return
                type_expr = node.args[1].value
                if isinstance(type_expr, cst.Name) and type_expr.value == "None":
                    self._record_name(node.args[0].value)

        collector = _Collector()
        func.tree.body.visit(collector)
        if not collector.vars:
            return set()
        prov_walker = _ProvenanceWalker(func)
        result: set[str] = set()
        for var_name in collector.vars:
            if var_name in param_names:
                result.add(var_name)
            else:
                r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
                if r_param is not None:
                    result.add(r_param)
        return result

    def _none_default_params(self, func: PythonFunction) -> set[str]:
        """default value가 None인 파라미터 이름 집합.

        이미 annotation이 있어도 포함한다: backward inference가 str을 추론했을 때
        _apply_none_widening이 str | None으로 widening해야 하기 때문.
        (annotation이 있다고 제외하면, 이전 라운드에서 str을 썼던 경우
        widening이 생략돼 _ensure_none_for_none_defaults와 무한루프 발생)
        """
        result: set[str] = set()
        for param in (*func.tree.params.params, *func.tree.params.kwonly_params):
            if param.default is None:
                continue
            if isinstance(param.default, cst.Name) and param.default.value == "None":
                result.add(param.name.value)
        return result

    def _call_default_params(self, func: PythonFunction) -> set[str]:
        """default value가 Call인 파라미터 이름 집합 — 정적 추론 대상에서 제외."""
        result: set[str] = set()
        for param in (*func.tree.params.params, *func.tree.params.kwonly_params):
            if param.default is None or param.annotation is not None:
                continue
            if not isinstance(param.default, cst.Call):
                continue
            result.add(param.name.value)
        return result

    def _apply_none_widening(
        self,
        results: list[BackwardInferenceResult],
        none_defaults: set[str],
    ) -> list[BackwardInferenceResult]:
        """
        callsites/callees/isinstance로 타입 T가 결정됐는데
        default=None인 파라미터면 T | None으로 widening.
        """
        if not none_defaults:
            return results
        widened = []
        for r in results:
            if r.param_name in none_defaults:
                t = r.inferred_type.strip()
                if "None" not in t:
                    r = BackwardInferenceResult(
                        param_name=r.param_name,
                        inferred_type=f"{t} | None",
                        is_union=True,
                        call_site_count=r.call_site_count,
                        source=r.source,
                        hint_only=r.hint_only,
                    )
            widened.append(r)
        return widened

    def infer_from_self_mapping_key_receivers(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """Infer a parameter from ``self.mapping[param.lower()]`` key type.

        ``lower``/``casefold`` alone is ambiguous because both ``str`` and
        ``bytes`` expose it.  The mapping key annotation disambiguates the
        receiver: if ``self._container`` is ``Mapping[str, ...]``, then
        ``self._container[key.lower()]`` implies ``key`` should be ``str``.
        """
        if "." not in func.path.path:
            return []

        sig = func.get_signature()
        param_names = {
            name for name, annot in sig.params.items()
            if name not in {"self", "cls"} and annot is None
        }
        if not param_names:
            return []

        collector = _SelfMappingKeyReceiverCollector(param_names)
        func.tree.body.visit(collector)
        if not collector.uses:
            return []

        class_path = ProjectPath(func.path.module, func.path.path.rsplit(".", 1)[0])
        member_types = self._class_member_types(class_path)
        collected: dict[str, list[str]] = {}
        for param_name, attr_name in collector.uses:
            for attr_type in member_types.get(attr_name, set()):
                key_type = _mapping_key_type_from_annotation(attr_type)
                if key_type is not None:
                    collected.setdefault(param_name, []).append(key_type)

        return self._build_results(
            collected,
            source="from_self_mapping_key",
            context_module=func.path.module,
        )


    def infer_from_callable_inspection(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """Infer Callable[..., Any] from inspect callable predicates.

        The signal is intentionally narrow: the parameter must be passed
        directly both to an inspect-style callable predicate such as
        inspect.iscoroutinefunction(x), inspect.isgeneratorfunction(x), or
        inspect.isroutine(x), and to getattr(x, "__call__", ...).
        Either signal alone is treated as insufficient. inspect.isclass(x)
        does not infer Callable by itself.
        """
        sig = func.get_signature()
        param_names = {
            name for name, annot in sig.params.items()
            if name not in {"self", "cls"} and annot is None
        }
        if not param_names:
            return []

        collector = _CallableInspectionCollector(param_names)
        func.tree.body.visit(collector)
        callable_params = collector.inspect_callable_like & collector.dunder_call_getattr
        if not callable_params:
            return []

        return [
            BackwardInferenceResult(
                param_name=param_name,
                inferred_type="Callable[..., Any]",
                is_union=False,
                call_site_count=1,
                source="from_callable_inspection",
                hint_only=False,
            )
            for param_name in sorted(callable_params)
        ]


    def infer_from_self_attr_name_getattr(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """Infer callable params from `self.attr = param` plus `getattr(self.attr, "__name__", ...)`.

        This intentionally targets the FastAPI-style pattern where an __init__
        parameter is stored on the instance and later rendered by name in
        __repr__. The `__name__` access is a strong signal that the value is
        callable-like, while the narrow `self.attr = param` requirement avoids
        applying it to arbitrary attributes.
        """
        if func.path.path.split(".")[-1] != "__init__":
            return []
        if "." not in func.path.path:
            return []

        sig = func.get_signature()
        param_names = {
            name for name, annot in sig.params.items()
            if name not in {"self", "cls"} and annot is None
        }
        if not param_names:
            return []

        assign_collector = _SelfAttrParamAssignCollector(param_names)
        func.tree.body.visit(assign_collector)
        if not assign_collector.attr_to_param:
            return []

        class_path = func.path.path.rsplit(".", 1)[0]
        name_attrs: set[str] = set()
        other_attrs: set[str] = set()
        prefix = f"{class_path}."
        for path, elem in self.ua.path2elem.items():
            if path.module != func.path.module:
                continue
            if not isinstance(elem, PythonFunction):
                continue
            if not elem.path.path.startswith(prefix):
                continue
            if elem.path.path == func.path.path:
                continue
            collector = _SelfAttrNameGetattrCollector()
            elem.tree.body.visit(collector)
            name_attrs.update(collector.name_getattr_attrs)
            other_attrs.update(collector.other_attrs)

        name_attrs -= other_attrs
        if not name_attrs:
            return []

        results: list[BackwardInferenceResult] = []
        seen_params: set[str] = set()
        for attr in sorted(name_attrs):
            param_name = assign_collector.attr_to_param.get(attr)
            if param_name is None or param_name in seen_params:
                continue
            seen_params.add(param_name)
            results.append(BackwardInferenceResult(
                param_name=param_name,
                inferred_type="Callable[..., Any]",
                is_union=False,
                call_site_count=1,
                source="from_self_attr_name_getattr",
                hint_only=False,
            ))
        return results


    def _receiver_method_constraints(self, func: PythonFunction) -> dict[str, set[str]]:
        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        collector = _ReceiverMethodConstraintCollector()
        func.tree.body.visit(collector)
        constraints: dict[str, set[str]] = {}
        for var_name, type_str in collector.constraints:
            r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
            if r_param is not None:
                constraints.setdefault(r_param, set()).add(type_str)
        return constraints

    def _apply_receiver_method_narrowing(
        self,
        func: PythonFunction,
        results: list[BackwardInferenceResult],
    ) -> list[BackwardInferenceResult]:
        """Use x.encode()/x.decode() only to narrow existing str|bytes evidence.

        A receiver method alone is not proof: user classes can also implement
        encode/decode.  This pass therefore only removes the opposite scalar
        when another inference source already produced a union made solely of
        str/bytes, optionally with None.
        """
        constraints = self._receiver_method_constraints(func)
        if not constraints:
            return results

        narrowed_results: list[BackwardInferenceResult] = []
        for r in results:
            expected = constraints.get(r.param_name)
            if expected is None or len(expected) != 1:
                narrowed_results.append(r)
                continue
            if "from_validation_guard" in r.source:
                narrowed_results.append(r)
                continue

            if not any(
                    source in r.source
                    for source in (
                        "from_callees",
                        "from_callsites",
                        "from_external_callees",
                    )
            ):
                narrowed_results.append(r)
                continue

            desired = next(iter(expected))
            parts = list(dict.fromkeys(_split_union_like(r.inferred_type)))
            concrete = [p for p in parts if p != "None"]
            if desired == "str" and "Unknown" in concrete and desired in concrete:
                narrowed_parts = [p for p in parts if p in {desired, "None"}]
            elif (
                    desired not in {"str", "bytes"}
                    or desired not in concrete
                    or len(concrete) < 2
                    or any(p not in {"str", "bytes"} for p in concrete)
            ):
                narrowed_results.append(r)
                continue
            else:
                narrowed_parts = [p for p in parts if p == desired or p == "None"]
            if narrowed_parts == parts:
                narrowed_results.append(r)
                continue

            narrowed_type = " | ".join(narrowed_parts)
            source = r.source
            if "from_receiver_method" not in source:
                source = f"{source}+from_receiver_method"
            narrowed_results.append(BackwardInferenceResult(
                param_name=r.param_name,
                inferred_type=narrowed_type,
                is_union=len(narrowed_parts) > 1,
                call_site_count=r.call_site_count,
                source=source,
                hint_only=r.hint_only and "Unknown" in narrowed_parts,
            ))
        return narrowed_results

    @staticmethod
    def _demote_bare_containers(
        results: list[BackwardInferenceResult],
    ) -> list[BackwardInferenceResult]:
        """원소 타입 없는 bare 컨테이너(list, tuple, set, dict, ...)는 hint_only로 강등.

        list[int]처럼 subscript가 붙어 있으면 그대로 둠.
        """
        _BARE = frozenset({"list", "tuple", "set", "dict", "frozenset", "Sequence",
                           "Iterable", "Iterator", "Collection", "MutableSequence",
                           "MutableSet", "MutableMapping", "Mapping"})
        out = []
        for r in results:
            if r.hint_only:
                out.append(r)
                continue
            parts = [p.strip() for p in r.inferred_type.split(" | ")]
            # None 단독은 콜사이트에서 None을 넘긴 것 — 실제 타입 불명, 완전히 제외
            if parts == ["None"]:
                continue
            if any(p in _BARE for p in parts):
                out.append(BackwardInferenceResult(
                    param_name=r.param_name,
                    inferred_type=r.inferred_type,
                    is_union=r.is_union,
                    call_site_count=r.call_site_count,
                    source=r.source,
                    hint_only=True,
                ))
            else:
                out.append(r)
        return out

    @staticmethod
    def _apply_type_heuristics(
        results: list[BackwardInferenceResult],
    ) -> list[BackwardInferenceResult]:
        """_TYPE_HEURISTICS 매핑을 inferred_type의 각 토큰에 적용."""
        if not _TYPE_HEURISTICS:
            return results
        out = []
        for r in results:
            parts = [p.strip() for p in r.inferred_type.split(" | ")]
            mapped = [_TYPE_HEURISTICS.get(p, p) for p in parts]
            new_type = " | ".join(dict.fromkeys(mapped))  # dedup while preserving order
            if new_type == r.inferred_type:
                out.append(r)
            else:
                out.append(BackwardInferenceResult(
                    param_name=r.param_name,
                    inferred_type=new_type,
                    is_union=(" | " in new_type),
                    call_site_count=r.call_site_count,
                    source=r.source,
                    hint_only=r.hint_only,
                ))
        return out

    def infer_from_isinstance(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """
        함수 본문의 isinstance(x, T) 체크에서 파라미터 타입을 추론.

        - no-else isinstance + var 재할당 없음 → direct T
          (함수 내에서 var가 다른 값으로 재할당되지 않으면 T가 유일한 타입)
        - no-else isinstance + var 재할당 있음 → hint_only T
          (offset = 0 처럼 다른 타입도 가능하므로 T만으로는 불완전)
        - with-else isinstance + else에 `var = literal` → direct T | T_else
          (양 분기를 모두 파악할 수 있으므로 정확한 union 추론 가능)
        """
        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        collected_direct: dict[str, list[str]] = {p: [] for p in param_names}
        collected_hint:   dict[str, list[str]] = {p: [] for p in param_names}

        def _resolve(var_name: str) -> str | None:
            # 직접 파라미터면 바로 반환 — _ProvenanceWalker가 재할당으로 ("unknown",)이나
            # ("if_branch",)를 반환해도 올바르게 파라미터로 연결.
            if var_name in param_names:
                return var_name
            r_param, _, _ = self._trace_to_param(var_name, "", prov_walker, param_names)
            return r_param

        # no-else isinstance (순수 isinstance(x, T))
        no_else = _IsinstanceIfCollector()
        func.tree.body.visit(no_else)
        for var_name, type_str in no_else.inferences:
            r_param = _resolve(var_name)
            if r_param is None:
                continue
            reassign = _VarReassignChecker(var_name)
            func.tree.body.visit(reassign)
            if reassign.found:
                collected_hint[r_param].append(type_str)
            else:
                collected_direct[r_param].append(type_str)
        # 가드 패턴(break/continue/return/raise)은 hint_only
        for var_name, type_str in no_else.hints:
            r_param = _resolve(var_name)
            if r_param is not None:
                collected_hint[r_param].append(type_str)

        # compound 조건 / 모든 isinstance(x, T) → hint_only union
        all_isinstance = _AllIsinstanceCollector()
        func.tree.body.visit(all_isinstance)
        for var_name, type_str in all_isinstance.inferences:
            r_param = _resolve(var_name)
            if r_param is not None:
                collected_hint[r_param].append(type_str)

        # with-else isinstance + else assignment
        with_else = _IsinstanceWithElseCollector()
        func.tree.body.visit(with_else)
        for var_name, type_str in with_else.inferences:
            r_param = _resolve(var_name)
            if r_param is not None:
                collected_direct[r_param].append(type_str)

        # with-else isinstance + else receiver method, e.g. slice.indices()
        with_else_receiver = _IsinstanceElseReceiverCollector()
        func.tree.body.visit(with_else_receiver)
        for var_name, type_str in with_else_receiver.inferences:
            r_param = _resolve(var_name)
            if r_param is not None:
                collected_direct[r_param].append(type_str)

        collected_validation: dict[str, list[str]] = {p: [] for p in param_names}
        validation = _ValidationGuardCollector()
        func.tree.body.visit(validation)
        for var_name, type_str in validation.inferences:
            r_param = _resolve(var_name)
            if r_param is not None:
                collected_validation[r_param].append(type_str)

        validation_direct = self._build_results(
            collected_validation, source="from_validation_guard", context_module=func.path.module,
        )
        validation_params = {r.param_name for r in validation_direct}
        direct = self._build_results(collected_direct, source="from_isinstance", context_module=func.path.module)
        hints  = self._build_results(collected_hint,   source="from_isinstance", hint_only=True, context_module=func.path.module)
        if validation_params:
            hints = [r for r in hints if r.param_name not in validation_params]
        return validation_direct + direct + hints

    def _lenient_issubclass_guarded_params(self, func: PythonFunction) -> set[str]:
        collector = _LenientIssubclassArgCollector()
        func.tree.body.visit(collector)
        param_names = set(func.get_signature().params.keys())
        return collector.vars & param_names



    def infer_from_click_option_callbacks(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """Infer Click option callback value type from click.Option declarations.

        Pattern:
            click.Option(..., type=click.Path(...), callback=callback_func)

        Click invokes callbacks as callback(ctx, param, value).  With a plain
        click.Path (no path_type=...), the converted value is str when present,
        and None when the option is omitted.
        """
        param_names = list(func.get_signature().params.keys())
        callback_params = [p for p in param_names if p not in ("self", "cls")]
        if len(callback_params) < 3:
            return []

        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []

        def _kw(call: cst.Call, name: str) -> cst.BaseExpression | None:
            for arg in call.args:
                if arg.keyword is not None and arg.keyword.value == name:
                    return arg.value
            return None

        def _is_click_option_call(call: cst.Call) -> bool:
            chain = _cst_attr_chain(call.func)
            return chain in {"click.Option", "Option"}

        def _is_plain_click_path_type(expr: cst.BaseExpression | None) -> bool:
            if not isinstance(expr, cst.Call):
                return False
            chain = _cst_attr_chain(expr.func)
            if chain not in {"click.Path", "Path"}:
                return False
            return _kw(expr, "path_type") is None

        def _callback_resolves_to_func(expr: cst.BaseExpression | None) -> bool:
            if expr is None:
                return False
            if expr in ma.node2qnames:
                for qname in ma.node2qnames[expr]:
                    if ProjectPath(func.path.module, qname.name) == func.path:
                        return True
            if isinstance(expr, cst.Name):
                return ProjectPath(func.path.module, expr.value) == func.path
            return False

        found = False

        class Visitor(cst.CSTVisitor):
            def visit_Call(self, node: cst.Call) -> None:
                nonlocal found
                if found or not _is_click_option_call(node):
                    return
                if not _callback_resolves_to_func(_kw(node, "callback")):
                    return
                if not _is_plain_click_path_type(_kw(node, "type")):
                    return
                found = True

        ma.module.tree.visit(Visitor())
        if not found:
            return []
        return [BackwardInferenceResult(
            param_name=callback_params[2],
            inferred_type="str | None",
            is_union=True,
            call_site_count=1,
            source="from_click_option_callback",
            hint_only=False,
        )]

    def infer_from_external_callees(self, func: PythonFunction) -> list[BackwardInferenceResult]:
        """
        프로젝트 외부 라이브러리 callee에 파라미터가 전달될 때
        inspect로 해당 callee의 파라미터 타입을 조회해 추론.

        예) parser.parse_args(argv)
            → argparse.ArgumentParser.parse_args 조회
            → args: Sequence[str] | None → argv: Sequence[str] | None
        """
        cached = self._external_callee_cache.get(func.path)
        if cached is not None:
            return list(cached)

        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return []

        prov_walker = _ProvenanceWalker(func)
        param_names = set(func.get_signature().params.keys())
        collected_direct: dict[str, list[str]] = {p: [] for p in param_names}
        blocked_params = self._compute_blocked_params(func) | self._call_default_params(func)
        none_defaults  = self._none_default_params(func)
        none_guarded, _ = self._none_guarded_params(func)
        isinstance_guarded = self._isinstance_guarded_params(func)
        lenient_issubclass_guarded = self._lenient_issubclass_guarded_params(func)
        has_callsites  = bool(self.ua.used2user.get(func.path))

        var_tracker = _LocalVarTypeTracker()
        func.tree.body.visit(var_tracker)
        # 파라미터 annotation도 var_types에 seed — obj.method(param) 패턴에서
        # Jedi가 obj의 타입을 알아야 callee 시그니처를 조회할 수 있으므로
        _sig_for_vt = func.get_signature()
        for _pname, _pannot in _sig_for_vt.params.items():
            if _pannot is not None and _pname not in var_tracker.var_types:
                _ptype = _annot_to_str(_pannot)
                if _ptype:
                    var_tracker.var_types[_pname] = _ptype

        call_finder = _CallFinder()
        func.tree.body.visit(call_finder)

        # infer_from_isinstance가 전담하는 builtins — 여기서 중복 처리 금지
        _SKIP_BUILTINS = frozenset({"isinstance", "issubclass", "type", "hasattr", "getattr"})

        for call_node in call_finder.calls:
            # isinstance 등은 별도 inference가 담당
            if (isinstance(call_node.func, cst.Name)
                    and call_node.func.value in _SKIP_BUILTINS):
                continue
            # 내부 callee는 infer_from_callees에서 처리
            callee_path = self._resolve_call_expr(call_node.func, ma, func.path.module, class_path=func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None)
            if callee_path is not None:
                continue
            # If this is a project class constructor that resolution missed,
            # Jedi is both slow and unlikely to add useful external parameter
            # information. Internal callee inference handles resolved cases.
            if self._is_project_constructor_call(call_node.func, ma, func.path.module):
                continue
            ext_params = self._lookup_external_super_call_params(
                call_node, func.path.module,
                func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None,
            )
            if ext_params is None:
                ext_params = _lookup_external_call_params(call_node, var_tracker.var_types, ma)
            argparse_argv_call = _is_argparse_parse_argv_call(call_node, var_tracker.var_types)
            if not ext_params and argparse_argv_call:
                ext_params = {"args": "Sequence[str] | None"}
            if not ext_params:
                continue

            ext_param_list = list(ext_params.keys())
            for i, arg in enumerate(call_node.args):
                if arg.star:  # *args / **kwargs 전개는 위치 추론 불가 → skip
                    continue
                if not isinstance(arg.value, cst.Name):
                    continue
                arg_var = arg.value.value

                if arg.keyword is not None:
                    annot_str = ext_params.get(arg.keyword.value)
                elif i < len(ext_param_list):
                    annot_str = ext_params.get(ext_param_list[i])
                else:
                    continue

                if annot_str is None:
                    continue
                if (
                    annot_str == "type"
                    and isinstance(call_node.func, (cst.Name, cst.Attribute))
                ):
                    fname = (
                        call_node.func.value
                        if isinstance(call_node.func, cst.Name)
                        else call_node.func.attr.value
                    )
                    if fname in {"get_origin", "get_args"} and arg_var in lenient_issubclass_guarded:
                        continue

                r_param, r_type, is_hint = self._trace_to_param(
                    arg_var, annot_str, prov_walker, param_names, call_id=id(call_node)
                )
                if r_param is None or r_param in blocked_params or r_param in isinstance_guarded or is_hint:
                    continue
                if argparse_argv_call and r_type == "Sequence[str] | None" and r_param not in none_defaults:
                    r_type = "Sequence[str]"

                # 외부 callee 타입이 A | None인 경우:
                #   - callsite 없음: callee 결과를 그대로 신뢰 (A | None 유지)
                #   - callsite 있음 + None 근거 있음 (default=None, none guard): 신뢰
                #   - callsite 있음 + None 근거 없음: skip
                #     (callsite가 있으면 infer_from_callsites가 교집합으로 처리;
                #      여기서 None만 제거한 base 타입을 넣으면 잘못된 단정이 됨)
                has_none = any(p.lower() == "none" for p in _split_union(r_type))
                if has_none:
                    none_evidence = (
                        r_param in none_defaults
                        or r_param in none_guarded
                        or not has_callsites
                    )
                    if none_evidence:
                        collected_direct[r_param].append(r_type)
                    # else: callsite 있고 None 근거 없음 → skip
                else:
                    # union이든 단일이든 모두 direct: Unknown-aware intersection이 처리
                    collected_direct[r_param].append(r_type)

        direct = self._build_results(collected_direct, source="from_external_callees", context_module=func.path.module)
        self._external_callee_cache[func.path] = list(direct)
        return direct

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_default_type(node: cst.BaseExpression) -> str | None:
        match node:
            case cst.Integer():
                return "int"
            case cst.Float():
                return "float"
            case cst.SimpleString() | cst.FormattedString() | cst.ConcatenatedString():
                return "str"
            case cst.Name(value="True") | cst.Name(value="False"):
                return "bool"
            case cst.Name(value="None"):
                return "None"
            case cst.List():
                return "list"
            case cst.Dict():
                return "dict"
            case cst.Tuple():
                return "tuple"
            case cst.Set():
                return "set"
        return None

    @staticmethod
    def _return_name_from_body(body: cst.IndentedBlock) -> str | None:
        names: list[str] = []
        for stmt in body.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            if len(stmt.body) != 1 or not isinstance(stmt.body[0], cst.Return):
                continue
            value = stmt.body[0].value
            if not isinstance(value, cst.Name):
                return None
            names.append(value.value)
        unique = set(names)
        return next(iter(unique)) if len(unique) == 1 else None

    def _callable_return_from_nested_identity_decorator(
        self, func: PythonFunction, ma: ModuleAnalysis
    ) -> str | None:
        """Infer ``Callable[[T], T]`` for nested decorator identity factories.

        Pattern::

            def outer(...):
                def inner(x):
                    annotated_callee(..., x, ...)
                    return x
                return inner
        """
        returned_name = self._return_name_from_body(func.tree.body)
        if returned_name is None:
            return None

        nested: cst.FunctionDef | None = None
        for stmt in func.tree.body.body:
            if isinstance(stmt, cst.FunctionDef) and stmt.name.value == returned_name:
                nested = stmt
                break
        if nested is None:
            return None

        nested_params = [p.name.value for p in nested.params.params]
        if not nested_params:
            return None
        nested_annots: dict[str, str] = {}
        for p in nested.params.params:
            if p.annotation is not None:
                nested_annots[p.name.value] = _annot_to_str(p.annotation)

        nested_return_name = self._return_name_from_body(nested.body)
        if nested_return_name is None or nested_return_name not in nested_params:
            return None

        class_path = func.path.path.rsplit(".", 1)[0] if "." in func.path.path else None
        call_finder = _CallFinder(include_nested=False)
        nested.body.visit(call_finder)
        for call_node in call_finder.calls:
            callee_path = self._resolve_call_expr(
                call_node.func, ma, func.path.module, class_path=class_path,
            )
            if callee_path is None:
                continue
            callee_elem = self.ua.path2elem.get(callee_path)
            if not isinstance(callee_elem, PythonFunction):
                init_path = ProjectPath(callee_path.module, f"{callee_path.path}.__init__")
                init_elem = self.ua.path2elem.get(init_path)
                if isinstance(init_elem, PythonFunction):
                    callee_path = init_path
                    callee_elem = init_elem
            if not isinstance(callee_elem, PythonFunction):
                continue
            callee_sig = self.annotated_sigs.get(callee_path, callee_elem.get_signature())
            param_list = [p for p in callee_sig.params.keys() if p not in ("self", "cls")]
            callee_defaults = {
                p.name.value: p.default
                for p in callee_elem.tree.params.params
            }
            callee_is_setupmethod = any(
                get_decorator_name(dec) == "setupmethod"
                for dec in callee_elem.tree.decorators
            )

            for i, arg in enumerate(call_node.args):
                if arg.star or not isinstance(arg.value, cst.Name):
                    continue
                arg_name = arg.value.value
                if arg_name not in nested_params or arg_name in nested_annots:
                    continue
                annot: cst.Annotation | None = None
                callee_param_name: str | None = None
                if arg.keyword is not None:
                    callee_param_name = arg.keyword.value
                    annot = callee_sig.params.get(callee_param_name)
                elif i < len(param_list):
                    callee_param_name = param_list[i]
                    annot = callee_sig.params.get(callee_param_name)
                if annot is not None:
                    annot_str = _annot_to_str(annot)
                    default = callee_defaults.get(callee_param_name or "")
                    if (
                        callee_is_setupmethod
                        and isinstance(default, cst.Name)
                        and default.value == "None"
                    ):
                        annot_str = _remove_from_union(annot_str, "None") or annot_str
                    nested_annots[arg_name] = annot_str

        if any(p not in nested_annots for p in nested_params):
            return None
        ret_type = nested_annots.get(nested_return_name)
        if ret_type is None:
            return None
        arg_types = ", ".join(nested_annots[p] for p in nested_params)
        return f"Callable[[{arg_types}], {ret_type}]"

    def infer_return_type(self, func: PythonFunction) -> str | None:
        """함수 return type을 정적 추론 (known-call / structured tuple only)."""
        if func.tree.returns is not None:
            return None
        if _is_stub_body(func):
            return None
        ma = self.ua.mod2analysis.get(func.path.module)
        if ma is None:
            return None
        ret = self._callable_return_from_nested_identity_decorator(func, ma)
        if ret is None:
            inferrer = self._get_local_inferrer(func, ma, func.path.module)
            ret = inferrer.heuristic_return_type or inferrer.concrete_return_type
        if ret:
            ret = self._simplify_project_subtype_union(ret, func.path.module)
            ret = self._collapse_type_to_user_alias(ret, func.path.module) or ret
        if ret and _contains_unknown_or_never(ret):
            return None
        if ret and (_is_complex_tuple_return(ret) or _is_useless_tuple_return(ret)):
            return None
        return ret

    def _get_local_inferrer(
        self, caller_func: PythonFunction, ma: ModuleAnalysis, mname: str
    ) -> _LocalInferrer:
        if caller_func.path not in self._local_cache:
            self._local_cache[caller_func.path] = _LocalInferrer(
                caller_func, self.annotated_sigs, self.ua, ma, mname,
                self._resolve_call_expr,
            )
        return self._local_cache[caller_func.path]

    def _infer_arg_type(
        self,
        arg_expr: cst.BaseExpression,
        caller_func: PythonFunction | None,
        ma: ModuleAnalysis | None = None,
        mname: str = "",
        call_id: int | None = None,
    ) -> str | None:
        """argument expression의 타입을 추론."""
        if caller_func is not None and ma is not None:
            inferrer = self._get_local_inferrer(caller_func, ma, mname)
            if call_id is not None:
                t = inferrer.expr_at_call(arg_expr, call_id)
            else:
                t = inferrer.expr(arg_expr)
            if t and (" | " in t or t.startswith("Union[")):
                parts = _parse_union_parts(t)
                lca = _collapse_to_lca(parts) if len(parts) >= 2 else None
                t = lca if lca else _simplify_union(t)
            if t:
                t = self._simplify_project_subtype_union(t, mname)
            if (
                not t
                and isinstance(arg_expr, cst.Name)
                and arg_expr.value == "self"
                and caller_func.parent_class is not None
            ):
                return caller_func.parent_class.path.split(".")[-1]
            return t
        # fallback: 리터럴만
        match arg_expr:
            case cst.Name(value="None"):  return "None"
            case cst.Integer():    return "int"
            case cst.Float():      return "float"
            case cst.SimpleString(value=_sv) if _sv[:2].lower() in ("b'", 'b"'):
                return "bytes"
            case cst.SimpleString() | cst.FormattedString() | cst.ConcatenatedString():
                return "str"
            case cst.Tuple():      return "tuple"
            case cst.List():       return "list"
            case cst.Dict():       return "dict"
        return None

    def _lookup_external_super_call_params(
        self,
        call_node: cst.Call,
        mname: str,
        class_path: str | None,
    ) -> dict[str, str] | None:
        """Lookup params for super().method(...) when the base class is external."""
        if class_path is None or not isinstance(call_node.func, cst.Attribute):
            return None
        if not isinstance(call_node.func.value, cst.Call):
            return None
        super_call = call_node.func.value
        if super_call.args:
            return None
        if not isinstance(super_call.func, cst.Name) or super_call.func.value != "super":
            return None

        cls = self.ua.path2class.get(ProjectPath(mname, class_path))
        if cls is None:
            return None

        method_name = call_node.func.attr.value
        n_args = len(call_node.args)
        args_prefix = _build_args_prefix(call_node)
        for qname in cls.superclasses or []:
            if self.ua.find_class(mname, qname) is not None:
                continue
            base_qname = qname.name
            if not base_qname or "." not in base_qname:
                continue

            if method_name == "__init__":
                chain = base_qname
            else:
                chain = f"{base_qname}.{method_name}"
            parts = chain.split(".")
            if len(parts) < 2:
                continue
            src = f"import {'.'.join(parts[:-1])}\n{chain}({args_prefix}"
            col = len(src.rsplit("\n", 1)[-1])
            result = _jedi_get_params(src, src.count("\n") + 1, col, n_args)
            if result is not None:
                # super().method(...) is a bound call, but the synthetic Jedi
                # source uses Base.method(...), whose signature may include the
                # unbound self/cls slot. Drop it so positional args do not shift.
                first = next(iter(result), None)
                if first in {"self", "cls"}:
                    result = {k: v for k, v in result.items() if k != first}
                return result
        return None

    def _resolve_super_call_expr(
        self,
        func_expr: cst.BaseExpression,
        mname: str,
        class_path: str | None,
    ) -> ProjectPath | None:
        if class_path is None or not isinstance(func_expr, cst.Attribute):
            return None
        if not isinstance(func_expr.value, cst.Call):
            return None
        call = func_expr.value
        if call.args:
            return None
        if not isinstance(call.func, cst.Name) or call.func.value != "super":
            return None

        cls = self.ua.path2class.get(ProjectPath(mname, class_path))
        if cls is None:
            return None
        method_name = func_expr.attr.value
        for qname in cls.superclasses or []:
            base_cls = self.ua.find_class(mname, qname)
            if base_cls is None:
                base_name = qname.name.rsplit(".", 1)[-1]
                matches = [c for c in self.ua.path2class.values() if c.name == base_name]
                unique = {c.path: c for c in matches}
                base_cls = next(iter(unique.values())) if len(unique) == 1 else None
            if base_cls is None:
                continue
            candidate = ProjectPath(base_cls.path.module, f"{base_cls.path.path}.{method_name}")
            if candidate in self.ua.path2elem:
                return candidate
        return None

    def _resolve_call_expr(
        self,
        func_expr: cst.BaseExpression,
        ma: ModuleAnalysis,
        mname: str,
        class_path: str | None = None,
        local_vars: "dict[str, str] | None" = None,
    ) -> ProjectPath | None:
        super_callee = self._resolve_super_call_expr(func_expr, mname, class_path)
        if super_callee is not None:
            return super_callee
        if func_expr not in ma.node2qnames:
            return None
        qnames = ma.node2qnames[func_expr]
        if not qnames:
            return None
        for qname in qnames:
            # LOCAL 이름은 to_abs_import_path가 모듈명을 붙이지 않으므로 직접 체크
            candidate = ProjectPath(mname, qname.name)
            if candidate in self.ua.path2elem:
                return candidate
            # ClassName(...) 생성자 호출: ClassName.__init__ 시도
            init_candidate = ProjectPath(mname, f"{qname.name}.__init__")
            if init_candidate in self.ua.path2elem:
                return init_candidate
            # dataclass 등 __init__ 없는 class: member가 path2elem에 있으면 class path 반환
            cls_prefix = qname.name + "."
            if any(p.module == mname and p.path.startswith(cls_prefix)
                   for p in self.ua.path2elem):
                return candidate
            # self.method() → qname이 '...<locals>.self.method_name' 형태: 현재 클래스에서 재시도
            if "<locals>.self." in qname.name and class_path:
                method_name = qname.name.rsplit(".", 1)[-1]
                self_candidate = ProjectPath(mname, f"{class_path}.{method_name}")
                if self_candidate in self.ua.path2elem:
                    return self_candidate
            # <locals>.X.method 패턴: X가 알려진 타입의 로컬 변수인 경우
            # 예) main.<locals>.app.run → app의 타입(application.Application)을 통해 resolve
            if local_vars and "<locals>." in qname.name:
                m = _LOCALS_VAR_METHOD_RE.match(qname.name)
                if m:
                    var_name, method_name = m.group(1), m.group(2)
                    if var_name not in ("self", "cls"):
                        var_type = local_vars.get(var_name)
                        if var_type:
                            if var_type.startswith(_MODULE_DICT_SENTINEL):
                                # module dict: 첫 번째 매칭 callee 반환
                                callees = self._resolve_module_dict_callees(var_type, method_name, mname)
                                if callees:
                                    return callees[0]
                            else:
                                virtual_qname = f"{var_type}.{method_name}"
                                for abs_p in to_abs_import_path(mname, virtual_qname):
                                    segs = split_import_path(abs_p)
                                    callee = self.ua.ns_hier.resolve_path(segs)
                                    if callee and callee in self.ua.path2elem:
                                        return callee
                                # to_abs_import_path는 현재 모듈 내 로컬 클래스를 못 찾음
                                local_path = ProjectPath(mname, virtual_qname)
                                if local_path in self.ua.path2elem:
                                    return local_path
            # IMPORT 이름은 기존 방식으로
            for abs_p in to_abs_import_path(mname, qname.name):
                segs = split_import_path(abs_p)
                callee = self.ua.ns_hier.resolve_path(segs)
                if callee and callee in self.ua.path2elem:
                    return callee
                # 외부 클래스 생성자: module.ClassName.__init__ 시도
                init_path = ProjectPath(callee.module if callee else segs[0], f"{'.'.join(segs[1:])}.__init__") if segs else None
                if init_path and init_path in self.ua.path2elem:
                    return init_path
        return None

    def _resolve_module_dict_callees(
        self, sentinel: str, method_name: str, mname: str
    ) -> list["ProjectPath"]:
        """module dict sentinel의 각 모듈에서 method_name을 가진 ProjectPath 목록 반환."""
        results: list[ProjectPath] = []
        for mod_fqn in _parse_module_dict_sentinel(sentinel):
            virtual_qname = f"{mod_fqn}.{method_name}"
            for abs_p in to_abs_import_path(mname, virtual_qname):
                segs = split_import_path(abs_p)
                callee = self.ua.ns_hier.resolve_path(segs)
                if callee and callee in self.ua.path2elem:
                    results.append(callee)
                    break
        return results

    # 너무 넓어서 annotation 가치가 없는 타입들
    _USELESS_TYPES: frozenset[str] = frozenset({
        "Any", "object",
        "typing.Any", "typing.object",
        "AnyStr",  # TypeVar(str, bytes) — concrete type 아님, annotation 불가
        "Self", "typing.Self", "typing_extensions.Self",
        "Unknown",
        "Never", "typing.Never", "NoReturn", "typing.NoReturn",
        "NotImplementedType", "types.NotImplementedType",
    })

    _GENERIC_USELESS_RE = re.compile(
        r'\b(?:Unknown|Never)\b',
    )
    _UNRESOLVED_STUB_GENERIC_RE = re.compile(
        r"^(?:_[A-Z][A-Za-z0-9_]*|Supports[A-Za-z0-9_]*T|[A-Z][A-Za-z0-9_]*T)$"
    )
    _ALWAYS_AVAILABLE_TYPE_NAMES: frozenset[str] = frozenset({
        "Any", "Callable", "ClassVar", "Final", "Literal", "Never",
        "NoReturn", "None", "Optional", "Protocol", "Self", "Type",
        "TypeAlias", "Union", "bool", "bytearray", "bytes", "complex",
        "dict", "float", "frozenset", "int", "list", "object", "set",
        "str", "tuple", "type",
        "AbstractContextManager", "AsyncContextManager", "AsyncGenerator",
        "AsyncIterable", "AsyncIterator", "Awaitable", "BinaryIO",
        "Collection", "Container", "ContextManager", "Coroutine",
        "DefaultDict", "Deque", "Dict", "FrozenSet", "Generator",
        "IO", "ItemsView", "Iterable", "Iterator", "KeysView", "List",
        "Mapping", "MutableMapping", "MutableSequence", "MutableSet",
        "Sequence", "Set", "TextIO", "Tuple", "ValuesView",
        "collections.abc.Callable", "collections.abc.Collection",
        "collections.abc.Container", "collections.abc.Iterable",
        "collections.abc.Iterator", "collections.abc.Mapping",
        "collections.abc.MutableMapping", "collections.abc.MutableSequence",
        "collections.abc.MutableSet", "collections.abc.Sequence",
    })


    @staticmethod
    def _has_useless_generic_arg(t: str) -> bool:
        """list[Unknown], dict[str, Never] 등 generic 인자에 Unknown/Never가 있으면 True."""
        bracket = t.find("[")
        if bracket == -1:
            return False
        inner = t[bracket + 1:-1] if t.endswith("]") else t[bracket + 1:]
        return bool(BackwardInferenceEngine._GENERIC_USELESS_RE.search(inner))

    def _is_available_type_atom(self, atom: str, context_module: str) -> bool:
        atom = _strip_type_quotes(atom).strip()
        if not atom or atom in self._ALWAYS_AVAILABLE_TYPE_NAMES:
            return True
        if atom.startswith(("typing.", "typing_extensions.")):
            return True
        if self._resolve_type_alias_value(atom, context_module) is not None:
            return True
        if self._resolve_project_class_type(atom, context_module) is not None:
            return True
        for path in self._type_expr_name_candidates(atom, context_module):
            elem = self.ua.path2elem.get(path)
            if isinstance(elem, PythonClass):
                return True
        return False

    def _has_unresolved_stub_generic_type(self, type_str: str, context_module: str | None) -> bool:
        if context_module is None:
            return False
        s = _strip_type_quotes(type_str).strip()
        if not s:
            return False
        parts = _split_union_like(s)
        if len(parts) > 1:
            return any(self._has_unresolved_stub_generic_type(p, context_module) for p in parts)
        if "[" in s and s.endswith("]"):
            head, rest = s.split("[", 1)
            return any(
                self._has_unresolved_stub_generic_type(arg, context_module)
                for arg in _split_type_args(rest[:-1])
            ) or (
                self._UNRESOLVED_STUB_GENERIC_RE.match(head.strip()) is not None
                and not self._is_available_type_atom(head, context_module)
            )
        atom = s.rsplit(".", 1)[-1] if s.startswith(("typing.", "typing_extensions.")) else s
        return (
            self._UNRESOLVED_STUB_GENERIC_RE.match(atom) is not None
            and not self._is_available_type_atom(s, context_module)
        )

    def _build_results(
        self,
        collected: dict[str, list[str]],
        source: str,
        hint_only: bool = False,
        context_module: str | None = None,
    ) -> list[BackwardInferenceResult]:
        results = []
        for param, types in collected.items():
            if _is_static_excluded_param_name(param):
                continue
            if not types:
                continue
            # Any / object / Unknown은 너무 넓어서 제거
            # list[Unknown], dict[str, Never] 등 generic 인자에 Unknown/Never 포함도 제거
            # tuple[str, str, str] / tuple[tuple[...], ...] 같은 구조적 tuple도
            # alias를 모르는 상태에서는 precision을 크게 해치므로 제외한다.
            normalized_types: list[str] = []
            for t in types:
                if context_module is not None:
                    t = self._rerender_type_for_context(t, context_module)
                stripped = _strip_self_union_members(t)
                if stripped is not None:
                    normalized_types.append(stripped)
            unique = list(dict.fromkeys(
                t for t in normalized_types
                if not _has_invalid_type_text(t)
                and t not in BackwardInferenceEngine._USELESS_TYPES
                and not BackwardInferenceEngine._has_useless_generic_arg(t)
                and not self._has_unresolved_stub_generic_type(t, context_module)
                and not _is_complex_tuple_return(t)
                and not _is_useless_tuple_return(t)
            ))
            if not unique:
                continue
            if any(t.startswith("tuple[") for t in unique):
                unique = [t for t in unique if t != "tuple"]
            if not unique:
                continue
            joined = " | ".join(unique)
            if not hint_only:
                joined = _simplify_union(joined)
            if _contains_unknown_or_never(joined):
                continue
            if _is_complex_tuple_return(joined) or _is_useless_tuple_return(joined):
                continue
            results.append(
                BackwardInferenceResult(
                    param_name=param,
                    inferred_type=joined,
                    is_union=" | " in joined,
                    call_site_count=len(types),
                    source=source,
                    hint_only=hint_only,
                )
            )
        return results


# ---------------------------------------------------------------------------
# Cascade Score
# ---------------------------------------------------------------------------


@dataclass
class FunctionScore:
    path: ProjectPath
    cascade_count: int
    cascade_paths: set[ProjectPath] = field(default_factory=set)
    backward_hints: list[BackwardInferenceResult] = field(default_factory=list)
    propagation_count: int = 0
    caller_reach: int = 0
    callee_reach: int = 0
    candidate_caller_reach: int = 0  # same candidate pool에서 나를 호출하는 함수 수
    delegating_caller_reach: int = 0  # param passthrough wrapper가 나를 먼저 풀어야 하는 수
    is_stub: bool = False
    richness_score: float = 0.0   # 미annotated param에 대한 static analysis hint 풍부함
    annotated_score: float = 0.0  # 이미 annotated된 param 비율 (richness 동률 tie-break)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class TypeInferencePipeline:
    """
    핵심 루프:
        1. select_next()로 LLM에 넘길 함수 선택
        2. LLM이 annotation 추가
        3. mark_annotated()로 완료 표시
        4. 수렴할 때까지 반복

    Parameters
    ----------
    use_backward_inference:
        True면 두 방향 backward inference 활성화.
        False면 LLM에 전적으로 의존.
    """

    def __init__(
        self,
        project: PythonProject,
        initial_annotated: dict[ProjectPath, FunctionSignature] | None = None,
        use_backward_inference: bool = True,
        ua: "UsageAnalysis | None" = None,
        backward_engine: "BackwardInferenceEngine | None" = None,
    ) -> None:
        self.project = project
        self.ua = ua if ua is not None else UsageAnalysis(project, add_override_usages=True)
        self.use_backward_inference = use_backward_inference

        if backward_engine is not None and use_backward_inference:
            self.annotated_sigs = backward_engine.annotated_sigs
            self.annotated_sigs.clear()
            self.annotated_sigs.update(initial_annotated or {})
            backward_engine.ua = self.ua
            self._backward = backward_engine
        else:
            self.annotated_sigs: dict[ProjectPath, FunctionSignature] = dict(
                initial_annotated or {}
            )
            self._backward = (
                BackwardInferenceEngine(self.ua, self.annotated_sigs)
                if use_backward_inference
                else None
            )

        self._last_backward_targets: set[ProjectPath] = set()
        self._last_select_hint_stats: dict[str, float | int] = {}
        self.annotated: set[ProjectPath] = set(self.annotated_sigs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mark_annotated(self, path: ProjectPath, sig: FunctionSignature) -> None:
        # assert_ 함수: LLM이 달아준 annotation에서도 불필요한 None 제거.
        # default=None인 파라미터만 예외 처리.
        if path.path.split(".")[-1].startswith("assert_"):
            func = self._get_func(path)
            none_defaults: set[str] = set()
            if func is not None:
                for param in func.tree.params.params:
                    if param.default is not None and isinstance(param.default, cst.Name) and param.default.value == "None":
                        none_defaults.add(param.name.value)
            new_params: dict[str, cst.Annotation | None] = {}
            for pname, annot in sig.params.items():
                if annot is not None and pname not in none_defaults:
                    annot_str = annot.annotation
                    if isinstance(annot_str, cst.Attribute | cst.Name | cst.Subscript | cst.BinaryOperation):
                        s = _annot_to_str(annot)
                        stripped = _remove_from_union(s, "None")
                        if stripped and stripped != s:
                            annot = cst.Annotation(annotation=cst.parse_expression(stripped))
                new_params[pname] = annot
            sig = FunctionSignature(new_params, sig.returns)
        self.annotated.add(path)
        self.annotated_sigs[path] = sig


    def _same_module_class_names(self, module_name: str) -> set[str]:
        mod = self.project.modules.get(module_name)
        if mod is None:
            return set()
        return {cls.name for cls in mod.all_classes()}

    def _find_same_module_class(self, module_name: str, class_name: str) -> PythonClass | None:
        mod = self.project.modules.get(module_name)
        if mod is None:
            return None
        for cls in mod.all_classes():
            if cls.name == class_name:
                return cls
        return None

    def _same_module_base_for_type(self, type_part: str, module_name: str) -> str | None:
        """Return a same-module direct base class for a concrete return type.

        Used when propagating subclass override returns to an abstract/base method.
        Example in flask.sessions: SecureCookieSession -> SessionMixin.
        """
        part = _strip_type_quotes(type_part).strip()
        if not part or part in {"None", "Any", "Unknown"} or "[" in part:
            return None
        if "." in part:
            maybe_mod, _, class_name = part.rpartition(".")
            if maybe_mod and maybe_mod != module_name:
                return None
        else:
            class_name = part

        cls = self._find_same_module_class(module_name, class_name)
        if cls is None:
            return None
        same_module_names = self._same_module_class_names(module_name)
        candidates: list[str] = []
        for base in cls.tree.bases:
            raw = _EMPTY_MODULE.code_for_node(base.value).strip()
            base_name = raw.split("[")[0].rsplit(".", 1)[-1]
            if base_name in same_module_names and base_name != class_name:
                candidates.append(base_name)
        unique = list(dict.fromkeys(candidates))
        return unique[0] if len(unique) == 1 else None

    def _widen_return_to_same_module_base(self, return_type: str, context_module: str) -> str:
        parts = _split_union_like(return_type)
        if not parts:
            return return_type
        changed = False
        widened: list[str] = []
        for part in parts:
            base = self._same_module_base_for_type(part, context_module)
            if base:
                widened.append(base)
                changed = True
            else:
                widened.append(part)
        if not changed:
            return return_type
        return " | ".join(dict.fromkeys(widened))

    def _is_real_method_override(self, base_path: ProjectPath, override_path: ProjectPath) -> bool:
        base_func = self._get_func(base_path)
        override_func = self._get_func(override_path)
        if base_func is None or override_func is None:
            return False
        if base_func.parent_class is None or override_func.parent_class is None:
            return False
        if base_func.name != override_func.name or base_path == override_path:
            return False

        base_cls = self.ua.path2class.get(base_func.parent_class)
        override_cls = self.ua.path2class.get(override_func.parent_class)
        if base_cls is None or override_cls is None:
            return False

        seen: set[ProjectPath] = set()

        def _inherits_from(cls: PythonClass) -> bool:
            if cls.path in seen:
                return False
            seen.add(cls.path)
            for qname in cls.superclasses or []:
                parent = self.ua.find_class(cls.path.module, qname)
                if parent is None:
                    continue
                if parent.path == base_cls.path or _inherits_from(parent):
                    return True
            return False

        return _inherits_from(override_cls)

    @staticmethod
    def _is_self_type_part(type_part: str) -> bool:
        return type_part.strip() in {"Self", "typing.Self", "typing_extensions.Self"}

    @staticmethod
    def _bare_type_name(type_part: str) -> str:
        bare = _strip_type_quotes(type_part).split("[", 1)[0].strip()
        return bare.rsplit(".", 1)[-1]

    def _class_base_names(self, cls_path: ProjectPath) -> set[str]:
        cls = self.ua.path2class.get(cls_path)
        if cls is None:
            return set()
        names: set[str] = set()
        seen: set[ProjectPath] = set()

        def visit(c: PythonClass) -> None:
            if c.path in seen:
                return
            seen.add(c.path)
            names.add(c.name)
            for qname in c.superclasses or []:
                parent = self.ua.find_class(c.path.module, qname)
                if parent is not None:
                    visit(parent)
                else:
                    names.add(qname.name.rsplit(".", 1)[-1])

        visit(cls)
        return names

    def _simplify_self_union_for_path(self, type_str: str, path: ProjectPath) -> str:
        parts = _split_union_like(type_str)
        if len(parts) <= 1 or not any(self._is_self_type_part(p) for p in parts):
            return type_str
        func = self._get_func(path)
        if func is None or func.parent_class is None:
            return type_str
        class_names = self._class_base_names(func.parent_class)
        if not class_names:
            return type_str
        non_self = [p for p in parts if not self._is_self_type_part(p)]
        if any(self._bare_type_name(p) in class_names for p in non_self):
            return " | ".join(dict.fromkeys(non_self))
        return type_str

    def apply_subclass_return_inference(self) -> dict[ProjectPath, str]:
        """stub/abstract base method에 대해 override 구현체들의 return type을 수집해 추론.

        모든 실제 override가 return annotation을 가지고 있고, 그 타입이 모두 같을 때만
        base method의 return type으로 반환한다. 서로 다른 타입은 LLM에 맡긴다.

        Returns: {base_method_path: inferred_return_type_str}
        """
        results: dict[ProjectPath, str] = {}

        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None:
                continue
            if not _is_stub_body(func):
                continue
            # already has return annotation
            if func.tree.returns is not None:
                continue

            collected: list[str] = []
            has_unannotated = False
            for usage in self.ua.used2user.get(path, []):
                if usage.is_certain:
                    continue  # regular callers, not overrides
                if not self._is_real_method_override(path, usage.user):
                    continue
                override_func = self._get_func(usage.user)
                if override_func is None:
                    continue
                if override_func.tree.returns is None:
                    has_unannotated = True  # annotation 없는 override 존재 → 추론 불가
                    continue
                child_ret = _annot_to_str(override_func.tree.returns)
                child_ret = self._widen_return_to_same_module_base(child_ret, override_func.path.module)
                collected.append(child_ret)

            # unannotated override가 하나라도 있으면 그 override의 return type을 모르므로 스킵
            if not collected or has_unannotated:
                continue
            unique_returns = list(dict.fromkeys(collected))
            if len(unique_returns) != 1:
                continue
            inferred_ret = unique_returns[0]
            if inferred_ret:
                results[path] = inferred_ret

        return results

    def apply_parent_return_widening(self) -> dict[ProjectPath, str]:
        """자식 클래스 override 타입이 부모 타입을 포함(확장)하면 부모 타입을 업데이트.

        조건:
          1. 부모 메소드에 이미 return type annotation이 있을 것 (source or inferred).
          2. 모든 자식 override의 return type이 부모 타입을 "포함"할 것.
             즉, T_parent ⊆ T_child (부모 union의 모든 멤버가 자식 union에 존재).
          3. 충돌 없음: 자식들의 타입이 서로 호환 (union 가능).

        조건 만족 시 부모 return type → union(자식 타입들) 간략화.
        예) parent: str,  children: [str | None, str] → parent: str | None

        Returns: {parent_method_path: new_return_type_str}
        """
        def _parent_contained_in_child(parent_parts: set[str], child_parts: set[str]) -> bool:
            """부모 타입의 모든 멤버가 자식 타입에 포함(서브타이핑 포함)되는지 확인."""
            for p in parent_parts:
                if p in child_parts:
                    continue
                if any(_is_subtype(p, c) or _is_subtype(c, p) for c in child_parts):
                    continue
                return False
            return True

        results: dict[ProjectPath, str] = {}

        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None:
                continue

            # annotated_sigs 또는 소스 annotation에서 부모 return type 가져오기
            ann_sig = self.annotated_sigs.get(path)
            if ann_sig is not None and ann_sig.returns is not None:
                parent_ret = _annot_to_str(ann_sig.returns)
            elif func.tree.returns is not None:
                parent_ret = _annot_to_str(func.tree.returns)
            else:
                continue  # 부모에 annotation 없으면 대상 아님
            if not parent_ret:
                continue

            parent_parts = set(parent_ret.split(" | "))
            base_name = path.path.split(".")[-1]

            child_types: list[str] = []
            for usage in self.ua.used2user.get(path, []):
                if usage.is_certain:
                    continue  # 일반 caller, override 아님
                if not self._is_real_method_override(path, usage.user):
                    continue
                override_func = self._get_func(usage.user)
                if override_func is None:
                    continue

                # override의 return type (annotated_sigs 우선)
                ovr_sig = self.annotated_sigs.get(usage.user)
                if ovr_sig is not None and ovr_sig.returns is not None:
                    child_ret = _annot_to_str(ovr_sig.returns)
                elif override_func.tree.returns is not None:
                    child_ret = _annot_to_str(override_func.tree.returns)
                else:
                    child_ret = None

                if not child_ret:
                    continue  # annotation 없는 override는 무시
                child_types.append(child_ret)

            if not child_types:
                continue

            # 조건 확인: 모든 자식 타입이 부모 타입을 포함하는지
            all_contain = all(
                _parent_contained_in_child(parent_parts, set(ct.split(" | ")))
                for ct in child_types
            )
            if not all_contain:
                continue

            # 새 타입 = 자식 타입들의 union (부모 타입 포함)
            all_parts: list[str] = []
            seen: set[str] = set()
            for t in [parent_ret] + child_types:
                for p in t.split(" | "):
                    if p and p not in seen:
                        seen.add(p)
                        all_parts.append(p)
            new_ret = _simplify_union(" | ".join(all_parts))
            if self._backward is not None:
                new_ret = self._backward._simplify_project_subtype_union(new_ret, path.module)
            if new_ret == parent_ret:
                continue  # 변화 없으면 스킵

            results[path] = new_ret

        return results

    def get_stubs_with_overrides(self) -> set[ProjectPath]:
        """concrete(non-stub) subclass override가 하나라도 있는 stub 함수의 ProjectPath 집합 반환.
        override도 stub body이면 의미 있는 타입 정보를 줄 수 없으므로 제외."""
        results: set[ProjectPath] = set()
        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None or not _is_stub_body(func):
                continue
            base_name = path.path.split(".")[-1]
            for usage in self.ua.used2user.get(path, []):
                if usage.is_certain:
                    continue
                if not self._is_real_method_override(path, usage.user):
                    continue
                override_func = self._get_func(usage.user)
                if override_func is None:
                    continue
                # override 자체도 stub이면 타입 추론에 기여 못 함 → skip
                if _is_stub_body(override_func):
                    continue
                results.add(path)
                break
        return results

    def get_isolated_stubs(
        self,
        stubs_with_overrides: set[ProjectPath] | None = None,
    ) -> set[ProjectPath]:
        """stub body + subclass override 없음 + @overload 없음인 함수들.

        이 함수들은 정적 분석이 의미 있는 annotation을 줄 수 없으므로 LLM 전담.
        """
        if stubs_with_overrides is None:
            stubs_with_overrides = self.get_stubs_with_overrides()
        results: set[ProjectPath] = set()
        for path in self._all_func_paths():
            if path in stubs_with_overrides:
                continue
            func = self._get_func(path)
            if func is None or not _is_stub_body(func):
                continue
            if any(get_decorator_name(dec) == "overload" for dec in func.tree.decorators):
                continue
            results.add(path)
        return results

    def apply_subclass_param_inference(self) -> dict[ProjectPath, dict[str, str]]:
        """stub/abstract base method의 파라미터 타입을 override 구현체에서 추론.

        모든 annotated override가 특정 파라미터에 대해 동일한 타입을 가질 때만 반환.

        Returns: {base_method_path: {param_name: inferred_type_str}}
        """
        results: dict[ProjectPath, dict[str, str]] = {}

        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None:
                continue
            if not _is_stub_body(func):
                continue

            base_sig = func.get_signature()
            unannotated_params = [
                p for p, a in base_sig.params.items()
                if p != "self" and a is None
            ]
            if not unannotated_params:
                continue

            collected: dict[str, list[str]] = {p: [] for p in unannotated_params}

            for usage in self.ua.used2user.get(path, []):
                if usage.is_certain:
                    continue  # regular callers, not overrides
                if not self._is_real_method_override(path, usage.user):
                    continue
                override_func = self._get_func(usage.user)
                if override_func is None:
                    continue
                override_sig = override_func.get_signature()
                for pname in unannotated_params:
                    annot = override_sig.params.get(pname)
                    if annot is not None:
                        collected[pname].append(_annot_to_str(annot))

            inferred: dict[str, str] = {}
            for pname, types in collected.items():
                if not types:
                    continue
                unique = set(types)
                if len(unique) == 1:
                    inferred[pname] = next(iter(unique))

            if inferred:
                results[path] = inferred

        return results

    def apply_return_type_inference(self) -> dict[ProjectPath, str]:
        """함수 본문 분석으로 return type을 정적 추론.

        모든 return 문의 타입이 일치할 때만 annotation 후보로 반환.
        이미 return annotation이 있는 함수는 스킵.

        Returns: {func_path: inferred_return_type_str}
        """
        if self._backward is None:
            return {}
        results: dict[ProjectPath, str] = {}
        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None:
                continue
            ret = self._backward.infer_return_type(func)
            if ret:
                ret = self._simplify_self_union_for_path(ret, path)
                results[path] = ret
        return results

    def get_subclass_init_neighbors(self, paths: set[ProjectPath]) -> set[ProjectPath]:
        """Base.__init__이 바뀌면 super().__init__를 부르는 subclass __init__도 focus에 추가."""
        base_inits = {p for p in paths if p.path.endswith(".__init__")}
        if not base_inits:
            return set()
        base_classes = {ProjectPath(p.module, p.path[: -len(".__init__")]) for p in base_inits}
        neighbors: set[ProjectPath] = set()
        for cls in self.ua.path2class.values():
            for qname in cls.superclasses or []:
                parent = self.ua.find_class(cls.path.module, qname)
                if parent is None:
                    base_name = qname.name.rsplit(".", 1)[-1]
                    matches = [c for c in self.ua.path2class.values() if c.name == base_name]
                    unique = {c.path: c for c in matches}
                    parent = next(iter(unique.values())) if len(unique) == 1 else None
                if parent is None or parent.path not in base_classes:
                    continue
                init_path = ProjectPath(cls.path.module, f"{cls.path.path}.__init__")
                if self._get_func(init_path) is not None:
                    neighbors.add(init_path)
        return neighbors - paths

    def get_member_flow_neighbors(self, paths: set[ProjectPath]) -> set[ProjectPath]:
        """callee return이 self.attr에 저장되면 attr reader method와 그 callee를 focus에 추가."""
        if not paths or self._backward is None:
            return set()

        class _SelfAttrReturnAssignCollector(cst.CSTVisitor):
            def __init__(self, outer: "TypeInferencePipeline", func: PythonFunction) -> None:
                self.outer = outer
                self.func = func
                self.attrs: set[str] = set()

            def visit_Assign(self, node: cst.Assign) -> None:
                if not isinstance(node.value, cst.Call):
                    return
                ma = self.outer.ua.mod2analysis.get(self.func.path.module)
                if ma is None:
                    return
                class_path = self.func.parent_class.path if self.func.parent_class is not None else None
                callee = self.outer._backward._resolve_call_expr(
                    node.value.func, ma, self.func.path.module, class_path=class_path,
                )
                if callee not in paths:
                    return
                for target in node.targets:
                    t = target.target
                    if (
                            isinstance(t, cst.Attribute)
                            and isinstance(t.value, cst.Name)
                            and t.value.value == "self"
                            and isinstance(t.attr, cst.Name)
                    ):
                        self.attrs.add(t.attr.value)

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return False

        class _SelfAttrReadCollector(cst.CSTVisitor):
            def __init__(self, attrs: set[str]) -> None:
                self.attrs = attrs
                self.found = False

            def visit_Attribute(self, node: cst.Attribute) -> None:
                if (
                        isinstance(node.value, cst.Name)
                        and node.value.value == "self"
                        and isinstance(node.attr, cst.Name)
                        and node.attr.value in self.attrs
                ):
                    self.found = True

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return False

        attrs_by_class: dict[ProjectPath, set[str]] = {}
        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None or func.parent_class is None:
                continue
            collector = _SelfAttrReturnAssignCollector(self, func)
            func.tree.body.visit(collector)
            if collector.attrs:
                attrs_by_class.setdefault(func.parent_class, set()).update(collector.attrs)

        if not attrs_by_class:
            return set()

        neighbors: set[ProjectPath] = set()
        for path in self._all_func_paths():
            func = self._get_func(path)
            if func is None or func.parent_class not in attrs_by_class:
                continue
            reader = _SelfAttrReadCollector(attrs_by_class[func.parent_class])
            func.tree.body.visit(reader)
            if not reader.found:
                continue
            neighbors.add(path)
            for usage in self.ua.user2used.get(path, []):
                if self._get_func(usage.used) is not None:
                    neighbors.add(usage.used)

        return neighbors - paths

    def get_call_neighbors(self, paths: set[ProjectPath]) -> set[ProjectPath]:
        """paths의 1-hop callsites + callees 반환 (paths 자신 제외)."""
        neighbors: set[ProjectPath] = set()
        for p in paths:
            for usage in self.ua.used2user.get(p, []):
                if self._get_func(usage.user) is not None:
                    neighbors.add(usage.user)
            for usage in self.ua.user2used.get(p, []):
                if self._get_func(usage.used) is not None:
                    neighbors.add(usage.used)
        neighbors.update(self.get_subclass_init_neighbors(paths))
        neighbors.update(self.get_member_flow_neighbors(paths))
        return neighbors - paths

    def _simplify_self_hints(
        self, path: ProjectPath, hints: list[BackwardInferenceResult]
    ) -> list[BackwardInferenceResult]:
        out: list[BackwardInferenceResult] = []
        for h in hints:
            simplified = self._simplify_self_union_for_path(h.inferred_type, path)
            if simplified != h.inferred_type:
                h = BackwardInferenceResult(
                    param_name=h.param_name,
                    inferred_type=simplified,
                    is_union=" | " in simplified,
                    call_site_count=h.call_site_count,
                    source=h.source,
                    hint_only=h.hint_only,
                    richness_weight=h.richness_weight,
                )
            out.append(h)
        return out

    def apply_backward_inference(
        self, workers: int = 1, verbose: bool = False,
        focus: set[ProjectPath] | None = None,
        dirty: set[ProjectPath] | None = None,
    ) -> dict[ProjectPath, list[BackwardInferenceResult]]:
        """
        현재 annotated 집합으로 backward inference 실행.
        결과를 annotation에 직접 쓰거나 LLM 컨텍스트로 활용.

        workers > 1이면 힌트 계산을 fork 멀티프로세싱으로 병렬화.
        파일 쓰기는 호출자(run_type_inference)에서 직렬 처리.

        focus가 주어지면 해당 집합에 속한 함수만 추론 대상으로 삼는다
        (incremental propagation용).
        """
        import time as _time
        if self._backward is None:
            self._last_backward_targets = set()
            return {}

        # Only signatures that changed since the previous pass can invalidate
        # local inference. A changed callee can also affect callers that use its
        # return type, so drop direct callers too. Keeping the rest of
        # _local_cache warm avoids re-scanning hundreds of unchanged functions
        # on large projects such as black.
        #
        # When dirty is None we are doing a full-project convergence pass. The
        # reused BackwardInferenceEngine must behave like the old per-pass
        # engine construction, otherwise cached LocalInferrers can keep stale
        # views of newly-added annotations and stop the pass-2+ propagation
        # cascade early.
        if dirty is None:
            self._backward._local_cache.clear()
            self._backward._external_callee_cache.clear()
            invalidate_paths: set[ProjectPath] = set()
        else:
            invalidate_paths = set(dirty)
            for changed in dirty:
                self._backward._external_callee_cache.pop(changed, None)
                for usage in self.ua.used2user.get(changed, []):
                    invalidate_paths.add(usage.user)
        for path in invalidate_paths:
            self._backward._local_cache.pop(path, None)

        targets = [
            path for path in self._all_func_paths()
            if not self._is_fully_annotated(path)
            and self._get_func(path) is not None
            and (focus is None or path in focus)
        ]
        self._last_backward_targets = set(targets)

        print(f"    [backward] targets={len(targets)}, workers={workers}", flush=True)
        if verbose:
            print(f"    [v] targets={len(targets)}, workers={workers}", flush=True)

        if workers <= 1 or len(targets) <= 1:
            results: dict[ProjectPath, list[BackwardInferenceResult]] = {}
            for i, path in enumerate(targets):
                if verbose:
                    print(f"    [v] infer [{i+1}/{len(targets)}]: {path}", flush=True)
                hints = self._backward.infer(self._get_func(path))
                if hints:
                    results[path] = self._simplify_self_hints(path, hints)
            return {path: hints for path, hints in results.items() if hints}

        # 병렬: fork CoW로 _g_backward 공유, path(NamedTuple)만 pickle로 전달
        import type_inference_pipeline as _mod

        # fork 전에 main process에서 jedi lookup + _local_cache를 미리 워밍업.
        # (1) jedi: forked worker의 deadlock 방지
        # (2) _local_cache: worker에서 infer_from_callsites 시 caller inferrer 재생성 방지.
        #     target 함수 + target의 모든 caller 함수도 미리 캐싱.
        print(f"    [backward] pre-compute: {len(targets)} targets...", flush=True)
        if verbose:
            print(f"    [v] pre-compute: {len(targets)} funcs...", flush=True)
        t_jedi = _time.time()
        caller_paths: set[ProjectPath] = set()
        for path in targets:
            for usage in self._backward.ua.used2user.get(path, []):
                caller_paths.add(usage.user)
        all_warm = list(dict.fromkeys(list(targets) + list(caller_paths)))
        for i, path in enumerate(all_warm):
            func = self._backward.ua.path2elem.get(path)
            if isinstance(func, PythonFunction):
                if verbose:
                    print(f"    [backward] pre-compute {i}/{len(all_warm)} ({_time.time()-t_jedi:.0f}s): {path}", flush=True)
                elif i % 50 == 0:
                    print(f"    [backward] pre-compute {i}/{len(all_warm)} ({_time.time()-t_jedi:.0f}s)...", flush=True)
                warm_t0 = _time.time()
                ma = self._backward.ua.mod2analysis.get(path.module)
                if ma:
                    self._backward._get_local_inferrer(func, ma, path.module)
                if path in targets:
                    self._backward.infer_from_external_callees(func)
                    self._backward.warm_callsite_arg_type_cache(func)
                warm_elapsed = _time.time() - warm_t0
                if warm_elapsed >= 2.0:
                    print(
                        f"    [backward] slow pre-compute ({warm_elapsed:.1f}s): {path}",
                        flush=True,
                    )
        print(f"    [backward] pre-compute done ({_time.time()-t_jedi:.1f}s), warmed={len(all_warm)}", flush=True)
        if verbose:
            print(f"    [v] pre-compute done ({_time.time()-t_jedi:.1f}s), warmed={len(all_warm)}", flush=True)

        _mod._g_backward = self._backward
        ctx = multiprocessing.get_context("fork")
        print(f"    [backward] creating pool ({workers} workers)...", flush=True)
        if verbose:
            print(f"    [v] creating pool ({workers} workers)...", flush=True)
        timeout_sec = max(120, len(targets) * 10)
        raw: list | None = None
        with ctx.Pool(processes=workers) as pool:
            if verbose:
                print(f"    [v] pool.map started (timeout={timeout_sec}s)...", flush=True)
            try:
                raw = pool.map_async(_infer_worker, targets).get(timeout=timeout_sec)
            except multiprocessing.TimeoutError:
                print(f"    [warn] backward workers timed out ({timeout_sec}s) — falling back to sequential", flush=True)
                pool.terminate()
            if verbose and raw is not None:
                print(f"    [v] pool.map done, results={len(raw)}", flush=True)

        if raw is None:
            # 타임아웃 fallback: sequential (jedi 정상 동작)
            raw = []
            for i, path in enumerate(targets):
                func = self._backward.ua.path2elem.get(path)
                print(f"    [fallback {i+1}/{len(targets)}] start: {path}", flush=True)
                if isinstance(func, PythonFunction):
                    _t_s = _time.time()
                    result_fb = self._backward.infer(func)
                    print(f"    [fallback {i+1}/{len(targets)}] done:  {path} ({_time.time()-_t_s:.1f}s)", flush=True)
                    raw.append((path, result_fb))
                else:
                    raw.append((path, []))

        return {
            path: simplified
            for path, hints in raw
            if hints
            for simplified in [self._simplify_self_hints(path, hints)]
            if simplified
        }

    def select_next(
        self,
        top_k: int | None = 1,
        cached_hints: dict[ProjectPath, list[BackwardInferenceResult]] | None = None,
        richness_top_n: int | None = None,
        impact_tie_callee_first: bool = False,
    ) -> list[FunctionScore]:
        """cascade score 기준으로 LLM 후보 함수 선택 (동률 시 전파력으로 tie-break).

        top_k=None이면 전체 후보를 정렬해 반환.
        cached_hints가 있으면 static propagation에서 이미 계산한 backward hints를
        재사용해 후보 선택 시 중복 infer 비용을 줄인다.
        richness_top_n이 있으면 impact 상위 N개에 대해서만 richness를 계산한다.
        """
        # fully-annotated set을 한 번만 계산 — _score 내부 O(N×K) CST 순회 방지
        annotated_set: set[ProjectPath] = {
            p for p in self._all_func_paths() if self._is_fully_annotated(p)
        }
        not_done = [p for p in self._all_func_paths() if p not in annotated_set]

        pool = not_done

        scores = [self._score(p, annotated_set) for p in pool]

        candidate_set = {s.path for s in scores}
        candidate_callers: dict[ProjectPath, int] = {s.path: 0 for s in scores}
        for s in scores:
            for usage in self.ua.user2used.get(s.path, []):
                if usage.is_certain and usage.used in candidate_set:
                    candidate_callers[usage.used] = candidate_callers.get(usage.used, 0) + 1
        delegating_callers = self._delegating_callee_reach(candidate_set, annotated_set)
        for s in scores:
            s.candidate_caller_reach = candidate_callers.get(s.path, 0)
            s.delegating_caller_reach = delegating_callers.get(s.path, 0)

        def _impact_key(s: FunctionScore) -> tuple:
            return (
                not s.is_stub,
                s.delegating_caller_reach,
                s.cascade_count,
                s.propagation_count,
                s.candidate_caller_reach,
                s.caller_reach,
                -s.callee_reach,
            )

        if impact_tie_callee_first:
            callee_order = self._callee_first_order([s.path for s in scores])
            callee_rank = {path: idx for idx, path in enumerate(callee_order)}
            callee_rank_default = len(callee_rank)
        else:
            callee_rank = {}
            callee_rank_default = 0

        def _full_key(s: FunctionScore) -> tuple:
            # reverse=True 정렬이므로 작은 callee-first rank가 앞서도록 음수로 둔다.
            callee_key = -callee_rank.get(s.path, callee_rank_default)
            return (*_impact_key(s), callee_key, s.richness_score, s.annotated_score)

        # impact가 primary이므로 전체 후보에 대해 비싼 richness/backward hint를
        # 계산할 필요가 없다. 먼저 impact만으로 정렬한 뒤 상위 window만 보강한다.
        # 단, window가 같은 impact tie group 중간에서 잘리면 richness tie-break가
        # 불공정해지므로 cutoff와 같은 impact key를 가진 후보는 모두 포함한다.
        scores.sort(key=_impact_key, reverse=True)
        if richness_top_n is None or richness_top_n >= len(scores):
            hint_scores = scores
        elif richness_top_n <= 0:
            hint_scores = []
        else:
            cutoff = min(richness_top_n, len(scores))
            cutoff_key = _impact_key(scores[cutoff - 1])
            while cutoff < len(scores) and _impact_key(scores[cutoff]) == cutoff_key:
                cutoff += 1
            hint_scores = scores[:cutoff]
        self._fill_hints(hint_scores, cached_hints=cached_hints)

        # 정렬: impact를 먼저 보고, 옵션이 켜지면 impact 동률 안에서 callee-first를
        # richness보다 먼저 본다. annotated_score는 static hint가 없는데도 richness를
        # 높이는 용도로 쓰지 않는다.
        scores.sort(key=_full_key, reverse=True)

        selected = scores if top_k is None else scores[:top_k]
        return selected

    def select_impact_callee_first(self, top_k: int | None = 1) -> list[FunctionScore]:
        """Select candidates by impact, then callee-before-caller order, without richness."""
        annotated_set: set[ProjectPath] = {
            p for p in self._all_func_paths() if self._is_fully_annotated(p)
        }
        scores = [
            self._score(p, annotated_set)
            for p in self._all_func_paths()
            if p not in annotated_set
        ]
        self._last_select_hint_stats = {
            "window": 0,
            "hits": 0,
            "misses": 0,
            "infer_time": 0.0,
            "richness_time": 0.0,
        }
        if not scores:
            return []

        name_key = lambda path: (len(str(path)), str(path))
        callee_order = self._callee_first_order(
            [s.path for s in scores],
            ready_key=name_key,
            include_potential=True,
        )
        callee_rank = {path: idx for idx, path in enumerate(callee_order)}
        missing_rank = len(callee_rank)

        # Stable sorts: shortest names break ties, then callee-first order, then impact.
        scores.sort(key=lambda s: name_key(s.path))
        scores.sort(key=lambda s: callee_rank.get(s.path, missing_rank))
        scores.sort(key=lambda s: s.cascade_count, reverse=True)
        return scores if top_k is None else scores[:top_k]

    def select_in_order(self) -> list[FunctionScore]:
        """aider-only 모드용: callee를 caller보다 먼저 처리한다."""
        annotated_set = {p for p in self._all_func_paths() if self._is_fully_annotated(p)}
        not_done = [p for p in self._all_func_paths() if p not in annotated_set]
        ordered = self._callee_first_order(not_done)
        return [FunctionScore(path=p, cascade_count=0) for p in ordered]

    def select_pure_callee_first(self, top_k: int | None = 1) -> list[FunctionScore]:
        """Select candidates only by callee-before-caller order, using potential edges too."""
        annotated_set: set[ProjectPath] = {
            p for p in self._all_func_paths() if self._is_fully_annotated(p)
        }
        not_done = [p for p in self._all_func_paths() if p not in annotated_set]
        ordered = self._callee_first_order(not_done, include_potential=True)
        scores = [self._score(p, annotated_set) for p in ordered]
        self._last_select_hint_stats = {
            "window": 0,
            "hits": 0,
            "misses": 0,
            "infer_time": 0.0,
            "richness_time": 0.0,
        }
        return scores if top_k is None else scores[:top_k]

    def _callee_first_order(
        self,
        paths: list[ProjectPath],
        ready_key: Callable[[ProjectPath], object] | None = None,
        include_potential: bool = False,
    ) -> list[ProjectPath]:
        """Topologically order candidates so callees precede callers."""
        candidate_set = set(paths)
        original_idx = {path: i for i, path in enumerate(paths)}
        if ready_key is None:
            ready_key = original_idx.__getitem__
        outgoing: dict[ProjectPath, list[ProjectPath]] = {path: [] for path in paths}
        indegree: dict[ProjectPath, int] = {path: 0 for path in paths}

        for caller in paths:
            for usage in self.ua.user2used.get(caller, []):
                callee = usage.used
                if callee not in candidate_set or callee == caller:
                    continue
                if not include_potential and not usage.is_certain:
                    continue
                # Edge direction is callee -> caller, so callee is scheduled first.
                outgoing[callee].append(caller)
                indegree[caller] += 1

        ready = sorted(
            [path for path in paths if indegree[path] == 0],
            key=ready_key,
        )
        ordered: list[ProjectPath] = []

        while ready:
            cur = ready.pop(0)
            ordered.append(cur)
            for caller in sorted(outgoing[cur], key=ready_key):
                indegree[caller] -= 1
                if indegree[caller] == 0:
                    ready.append(caller)
            ready.sort(key=ready_key)

        if len(ordered) != len(paths):
            seen = set(ordered)
            ordered.extend(path for path in paths if path not in seen)

        return ordered

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _delegating_callee_reach(
        self,
        candidate_set: set[ProjectPath],
        annotated_set: set[ProjectPath],
    ) -> dict[ProjectPath, int]:
        """Return callee priority boosts from simple parameter-passthrough wrappers."""
        reach: dict[ProjectPath, int] = {}
        for caller in candidate_set:
            callee = self._single_delegated_callee(caller, candidate_set, annotated_set)
            if callee is not None:
                reach[callee] = reach.get(callee, 0) + 1
        return reach

    def _single_delegated_callee(
        self,
        caller: ProjectPath,
        candidate_set: set[ProjectPath],
        annotated_set: set[ProjectPath],
    ) -> ProjectPath | None:
        func = self._get_func(caller)
        if func is None:
            return None

        unannotated_callees = [
            usage.used
            for usage in self.ua.user2used.get(caller, [])
            if usage.used in candidate_set
            and usage.used not in annotated_set
            and self._get_func(usage.used) is not None
        ]
        unique_callees = list(dict.fromkeys(unannotated_callees))
        if len(unique_callees) != 1:
            scanned_callees: list[ProjectPath] = []
            ma = self.ua.mod2analysis.get(caller.module)
            class_path = func.parent_class.path if func.parent_class is not None else None

            class _CandidateCalleeCollector(cst.CSTVisitor):
                def __init__(self, outer: "TypeInferencePipeline") -> None:
                    self.outer = outer

                def visit_Call(self, node: cst.Call) -> None:
                    resolved = None
                    if self.outer._backward is not None and ma is not None:
                        resolved = self.outer._backward._resolve_call_expr(
                            node.func, ma, caller.module, class_path=class_path,
                        )
                    if (
                            resolved is not None
                            and resolved in candidate_set
                            and resolved not in annotated_set
                            and self.outer._get_func(resolved) is not None
                    ):
                        scanned_callees.append(resolved)

            collector = _CandidateCalleeCollector(self)
            func.tree.body.visit(collector)
            unique_callees = list(dict.fromkeys(scanned_callees))
        if len(unique_callees) != 1:
            return None
        callee = unique_callees[0]

        params = [
            p for p in func.get_signature().params
            if p not in {"self", "cls"}
        ]
        if not params:
            return None
        param_set = set(params)
        callee_leaf = callee.path.rsplit(".", 1)[-1]
        ma = self.ua.mod2analysis.get(caller.module)
        class_path = func.parent_class.path if func.parent_class is not None else None

        class _ForwardedArgCounter(cst.CSTVisitor):
            def __init__(self, outer: "TypeInferencePipeline") -> None:
                self.outer = outer
                self.best = 0

            def visit_Call(self, node: cst.Call) -> None:
                resolved = None
                if self.outer._backward is not None and ma is not None:
                    resolved = self.outer._backward._resolve_call_expr(
                        node.func, ma, caller.module, class_path=class_path,
                    )
                if resolved != callee and not self._same_method_leaf(node.func):
                    return
                forwarded: set[str] = set()
                for arg in node.args:
                    if arg.keyword is not None:
                        key = arg.keyword.value
                        if (
                                key in param_set
                                and isinstance(arg.value, cst.Name)
                                and arg.value.value == key
                        ):
                            forwarded.add(key)
                    elif isinstance(arg.value, cst.Name) and arg.value.value in param_set:
                        forwarded.add(arg.value.value)
                self.best = max(self.best, len(forwarded))

            def _same_method_leaf(self, expr: cst.BaseExpression) -> bool:
                return (
                    isinstance(expr, cst.Attribute)
                    and isinstance(expr.attr, cst.Name)
                    and expr.attr.value == callee_leaf
                ) or (
                    isinstance(expr, cst.Name)
                    and expr.value == callee_leaf
                )

        counter = _ForwardedArgCounter(self)
        func.tree.body.visit(counter)
        if counter.best == 0:
            return None

        threshold = 1 if len(params) == 1 else 2
        if counter.best < threshold and counter.best / len(params) < 0.4:
            return None
        return callee

    def _score(self, func_path: ProjectPath, annotated_set: set[ProjectPath] | None = None) -> FunctionScore:
        """스코어 = unannotated direct caller 수 + unannotated direct callee 수."""
        _is_annotated = (annotated_set.__contains__ if annotated_set is not None
                         else self._is_fully_annotated)
        unannotated_callers = {
            u.user
            for u in self.ua.used2user.get(func_path, [])
            if u.is_certain
            and self._get_func(u.user) is not None
            and not _is_annotated(u.user)
        }
        unannotated_callees = {
            u.used
            for u in self.ua.user2used.get(func_path, [])
            if u.is_certain
            and self._get_func(u.used) is not None
            and not _is_annotated(u.used)
        }
        func = self._get_func(func_path)
        stub = func is not None and _is_stub_body(func)
        return FunctionScore(
            path=func_path,
            cascade_count=len(unannotated_callers) + len(unannotated_callees),
            cascade_paths=set(),
            backward_hints=[],  # top-k 선택 후 _fill_hints()로 채움
            propagation_count=len(unannotated_callers) + len(unannotated_callees),
            caller_reach=len(unannotated_callers),
            callee_reach=len(unannotated_callees),
            is_stub=stub,
        )

    _USELESS_HINT_TYPES: frozenset[str] = frozenset({"Any", "Unknown", "object"})

    @staticmethod
    def _hint_weight(inferred_type: str) -> float:
        """Filter out hints with no usable top-level type information.

        Partial/concrete evidence is already accounted for by richness_weight.
        Keep mixed hints such as ``Sequence[str] | Unknown`` at full weight,
        but ignore hints made only of Any/Unknown/object.
        """
        parts = [p.strip() for p in inferred_type.split("|")]
        useless = TypeInferencePipeline._USELESS_HINT_TYPES
        return 0.0 if all(p in useless for p in parts) else 1.0

    def _compute_annotated_score(self, s: FunctionScore) -> float:
        """이미 annotated된 parameter 비율. richness 동률 tie-break 용도."""
        func = self._get_func(s.path)
        if func is None:
            return 0.0
        sig = func.get_signature()
        params = [p for p in sig.params if p not in ("self", "cls")]
        if not params:
            return 0.0
        n_annotated = sum(1 for p in params if sig.params[p] is not None)
        return n_annotated / len(params)

    def _compute_richness(self, s: FunctionScore, n_unannotated: int = 0) -> float:
        """미annotated parameter의 backward_hints로부터 richness score 계산.

        점수 체계 (미annotated param당):
          callsite+callee 모두 concrete → 0.8   (× hint_weight)
          한쪽만 concrete          → 0.6   (× hint_weight)
          양쪽 모두 partial        → 0.4   (× hint_weight)
          callsite partial only    → 0.2   (× hint_weight)
          그 외                   → 0.0

        이미 annotated된 param은 annotated_score로 따로 계산해 동률 tie-break에만 쓴다.
        """
        func = self._get_func(s.path)
        if func is None:
            return 0.0
        sig = func.get_signature()
        params = [p for p in sig.params if p not in ("self", "cls")]
        unannotated = [p for p in params if sig.params[p] is None]
        if not unannotated:
            return 0.0

        hints_by_param: dict[str, BackwardInferenceResult] = {}
        for h in s.backward_hints:
            # 같은 param에 여러 hint가 있으면 richness_weight 높은 걸 우선
            prev = hints_by_param.get(h.param_name)
            if prev is None or h.richness_weight > prev.richness_weight:
                hints_by_param[h.param_name] = h

        total_score = 0.0
        for pname in unannotated:
            h = hints_by_param.get(pname)
            if h is not None:
                total_score += h.richness_weight * self._hint_weight(h.inferred_type)
        return total_score / len(unannotated)

    def _fill_hints(
        self,
        scores: list[FunctionScore],
        cached_hints: dict[ProjectPath, list[BackwardInferenceResult]] | None = None,
    ) -> None:
        """후보에 대해 backward hints 계산 후 richness_score도 채움."""
        import time as _time

        stats: dict[str, float | int] = {
            "window": len(scores),
            "hits": 0,
            "misses": 0,
            "infer_time": 0.0,
            "richness_time": 0.0,
        }
        self._last_select_hint_stats = stats
        if self._backward is None:
            return
        cached_hints = cached_hints or {}
        for s in scores:
            func = self._get_func(s.path)
            if func:
                if s.path in cached_hints:
                    stats["hits"] = int(stats["hits"]) + 1
                    s.backward_hints = cached_hints[s.path]
                else:
                    stats["misses"] = int(stats["misses"]) + 1
                    t0 = _time.perf_counter()
                    s.backward_hints = self._backward.infer(func)
                    stats["infer_time"] = float(stats["infer_time"]) + (_time.perf_counter() - t0)
                t0 = _time.perf_counter()
                unannotated = [
                    p for p, annot in func.get_signature().params.items()
                    if annot is None and p not in ("self", "cls")
                ]
                s.richness_score = self._compute_richness(s, len(unannotated))
                s.annotated_score = self._compute_annotated_score(s)
                stats["richness_time"] = float(stats["richness_time"]) + (_time.perf_counter() - t0)

    def _collect_reachable_callers(self, start: ProjectPath) -> set[ProjectPath]:
        """start를 호출하는 방향으로 전파 가능한 함수 집합(전이 closure)."""
        seen: set[ProjectPath] = set()
        queue = [start]

        while queue:
            cur = queue.pop()
            for usage in self.ua.used2user.get(cur, []):
                if not usage.is_certain:
                    continue
                caller = usage.user
                if caller == start or caller in seen:
                    continue
                if self._get_func(caller) is None:
                    continue
                seen.add(caller)
                queue.append(caller)

        return seen

    def _collect_reachable_callees(self, start: ProjectPath) -> set[ProjectPath]:
        """start가 호출하는 방향으로 전파 가능한 함수 집합(전이 closure)."""
        seen: set[ProjectPath] = set()
        queue = [start]

        while queue:
            cur = queue.pop()
            for usage in self.ua.user2used.get(cur, []):
                if not usage.is_certain:
                    continue
                callee = usage.used
                if callee == start or callee in seen:
                    continue
                if self._get_func(callee) is None:
                    continue
                seen.add(callee)
                queue.append(callee)

        return seen

    def _is_fully_annotated(self, path: ProjectPath) -> bool:
        """params + return 모두 annotated된 함수인지 확인."""
        func = self._get_func(path)
        if func is None:
            return True
        sig = func.get_signature()
        return sig.n_annots() > 0 and sig.n_annotated() == sig.n_annots()

    def _all_func_paths(self) -> Iterator[ProjectPath]:
        for elem in self.project.all_elems():
            if isinstance(elem, PythonFunction):
                yield elem.path

    def _get_func(self, path: ProjectPath) -> PythonFunction | None:
        elem = self.ua.path2elem.get(path)
        return elem if isinstance(elem, PythonFunction) else None
