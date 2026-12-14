"""
Shared type comparison utilities for evaluate_typybench.py and postprocess_type_aliases.py.

Provides:
  - build_import_map(tree)    : ast.Module → alias → FQN map
  - resolve_type(s, alias_map): replace aliases with FQNs in a type string
  - normalize(t)              : canonical form for comparison (strips quotes,
                                Optional/Union, typing. prefix, capitalised builtins)
"""

from __future__ import annotations

import ast
import re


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
