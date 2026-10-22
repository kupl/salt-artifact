"""
Shared type comparison utilities for evaluate_typybench.py and compare_aider_vs_pipeline.py.

Provides:
  - build_import_map(tree)    : ast.Module → alias → FQN map
  - resolve_type(s, alias_map): replace aliases with FQNs in a type string
  - file_import_map(path)     : read a file and return its import alias map
  - normalize(t)              : canonical form for comparison (strips quotes,
                                Optional/Union, typing. prefix, capitalised builtins)
  - types_match(a, b)         : True if two type strings are semantically equal
"""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path


# ---------------------------------------------------------------------------
# Import alias resolution
# ---------------------------------------------------------------------------

def build_import_map(tree: ast.Module) -> dict[str, str]:
    """Return alias → fully-qualified name map for all imports in *tree*.

    Examples
    --------
    ``import typing as t``               → ``{"t": "typing"}``
    ``from logging import Logger``       → ``{"Logger": "logging.Logger"}``
    ``import logging``                   → ``{"logging": "logging"}``
    """
    alias_map: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                key = alias.asname or alias.name
                alias_map[key] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                key = alias.asname or alias.name
                fqn = f"{module}.{alias.name}" if module else alias.name
                alias_map[key] = fqn
    # top-level class/function definitions shadow imports with the same name
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            alias_map.pop(node.name, None)
    return alias_map


def resolve_type(type_str: str, alias_map: dict[str, str]) -> str:
    """Replace import aliases in *type_str* with their fully-qualified names.

    Examples
    --------
    ``resolve_type("t.Any", {"t": "typing"})``            → ``"typing.Any"``
    ``resolve_type("Logger", {"Logger": "logging.Logger"})``→ ``"logging.Logger"``
    ``resolve_type("list[Logger]", {"Logger": "logging.Logger"})`` → ``"list[logging.Logger]"``
    """
    if not alias_map or not type_str:
        return type_str

    def _replace(m: re.Match) -> str:
        full = m.group(0)
        dot = full.find(".")
        prefix, rest = (full[:dot], full[dot:]) if dot > 0 else (full, "")
        if prefix in alias_map:
            return alias_map[prefix] + rest
        return full

    return re.sub(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", _replace, type_str)


def file_import_map(file_path: Path) -> dict[str, str]:
    """Parse *file_path* and return its import alias map. Returns ``{}`` on failure."""
    try:
        src = file_path.read_text(encoding="utf-8", errors="ignore")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
        return build_import_map(tree)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Type string normalisation
# ---------------------------------------------------------------------------

def _top_level_split(s: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    i = 0
    slen = len(sep)
    while i < len(s):
        c = s[i]
        if c in "([":
            depth += 1
            cur.append(c)
            i += 1
        elif c in ")]":
            depth -= 1
            cur.append(c)
            i += 1
        elif depth == 0 and s[i:i + slen] == sep:
            parts.append("".join(cur).strip())
            cur = []
            i += slen
        else:
            cur.append(c)
            i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _canonicalize_literal_args(s: str) -> str:
    if "Literal[" not in s:
        return s

    def _normalize_literal_value(part: str) -> str:
        p = part.strip()
        if len(p) >= 2 and p[0] == p[-1] and p[0] in {"'", '"'}:
            return repr(p[1:-1])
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
        result.append("Literal[" + ",".join(sorted(dict.fromkeys(parts))) + "]")
        i = j
    return "".join(result)


def normalize(t: str | None) -> str | None:
    """Return a canonical form of type string *t* for comparison.

    Transformations applied (in order):
    1. Strip surrounding whitespace.
    2. Strip forward-reference quotes: ``"Foo"`` → ``Foo``.
    3. Remove ``typing.`` prefix.
    4. Remove all whitespace.
    5. ``Optional[X]`` → ``X|None``.
    6. ``Union[X,Y,...]`` → ``X|Y|...``.
    7. Capitalised built-in generics → lowercase: ``List`` → ``list``,
       ``Dict`` → ``dict``, ``Tuple`` → ``tuple``, ``Set`` → ``set``.
    """
    if t is None:
        return None
    s = t.strip()
    # Strip forward reference quotes: "Foo" → Foo, 'Foo' → Foo
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1]
    s = re.sub(r"\btyping\.", "", s)
    s = re.sub(r"\bbuiltins\.", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(
        r"(?<![\w.])pydantic_core\.ErrorDetails(?![\w])",
        "dict[str,Any]",
        s,
    )
    s = re.sub(r"(?<![\w.])ErrorDetails(?![\w])", "dict[str,Any]", s)
    s = re.sub(r"(?<![.\w])object(?![\w])", "Any", s)
    # Optional[X] → X|None
    s = re.sub(r"Optional\[(.+?)\]", lambda m: m.group(1) + "|None", s)
    # Union[X,Y,...] → X|Y|...
    s = re.sub(r"Union\[(.+?)\]", lambda m: m.group(1), s)
    # Capitalised generics → lowercase
    s = re.sub(r"\bList\b",  "list",  s)
    s = re.sub(r"\bDict\b",  "dict",  s)
    s = re.sub(r"\bTuple\b", "tuple", s)
    s = re.sub(r"\bSet\b",   "set",   s)
    s = _canonicalize_literal_args(s)
    return s


_resolve_class_cache: dict[str, type | None] = {}

# ctypes alias 해석에 사용할 모듈 목록 (단일 이름 폴백용)
_CTYPES_MODULES = ("ctypes", "ctypes.wintypes")


def _resolve_type_class(type_str: str) -> type | None:
    """'module.Type' 또는 'Type' 문자열을 실제 class 객체로 해석. 실패 시 None."""
    if type_str in _resolve_class_cache:
        return _resolve_class_cache[type_str]
    import importlib
    result: type | None = None
    parts = type_str.split(".")
    # 점(.) 이 있는 경우: 마지막 부분이 클래스명, 앞이 모듈
    if len(parts) >= 2:
        for i in range(len(parts) - 1, 0, -1):
            mod_name = ".".join(parts[:i])
            attr_path = parts[i:]
            for prefix in [mod_name, f"ctypes.{mod_name}"]:
                try:
                    mod = importlib.import_module(prefix)
                    obj = mod
                    for attr in attr_path:
                        obj = getattr(obj, attr)
                    if isinstance(obj, type):
                        result = obj
                        break
                except Exception:
                    continue
            if result is not None:
                break
    else:
        # 단일 이름: ctypes 관련 모듈에서 탐색
        for mod_name in _CTYPES_MODULES:
            try:
                mod = importlib.import_module(mod_name)
                obj = getattr(mod, type_str, None)
                if isinstance(obj, type):
                    result = obj
                    break
            except Exception:
                continue
    _resolve_class_cache[type_str] = result
    return result


def types_match(a: str | None, b: str | None) -> bool:
    """Return ``True`` when *a* and *b* are semantically equal type strings.

    Comparison is done after :func:`normalize`.  Union members are compared
    as unordered sets, so ``int|str`` == ``str|int``.
    ctypes type aliases (e.g. wintypes.HANDLE == c_void_p) are resolved via
    importlib so that semantically identical types compare as equal.
    """
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return True
    if na and nb:
        if set(na.split("|")) == set(nb.split("|")):
            return True
        # ctypes alias 해석: 양쪽을 실제 class로 resolve해서 동일 객체면 match
        a_parts = na.split("|")
        b_parts = nb.split("|")
        if len(a_parts) == len(b_parts) == 1:
            ca = _resolve_type_class(na)
            cb = _resolve_type_class(nb)
            if ca is not None and cb is not None and ca is cb:
                return True
    return False
