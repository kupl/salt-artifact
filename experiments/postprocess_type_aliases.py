"""postprocess_type_aliases.py

추론(1) → 후처리(2) → 평가(3) 파이프라인의 2단계.

프로젝트 내 type alias 정의를 스캔하고, 예측 파일에서 expanded form을 alias name으로 교체.
예) str | Text  →  TextType  (단, TextType이 해당 파일에서 import된 경우)

Usage:
    python postprocess_type_aliases.py --pred-root ~/processed_typybench_pipeline_gpt_run1
    python postprocess_type_aliases.py --pred-root ~/processed_typybench_pipeline_gpt_run1 --project rich
    python postprocess_type_aliases.py --pred-root ~/processed_typybench_pipeline_gpt_run1 --split test1
    python postprocess_type_aliases.py --pred-root ~/processed_typybench_pipeline_gpt_run1 --dry-run
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import warnings
from pathlib import Path

HOME = Path.home()
DATA_ROOT = Path(os.environ.get("TYPYBENCH_ROOT", HOME / "typybenchdata")).expanduser().resolve()
SPLIT_FILE = DATA_ROOT / "split.json"
EXCLUDE_DIRS = frozenset({"venv", ".venv", "__pycache__", "build", "dist", ".git"})

sys.path.insert(0, str(Path(__file__).parent))
from type_compare_utils import build_import_map, resolve_type
from evaluate_typybench import _norm, _canon

# ---------------------------------------------------------------------------
# alias map 구축
# ---------------------------------------------------------------------------

_FWD_REF_RE = re.compile(r"""['"]([A-Za-z_]\w*)['"]""")

# RHS가 이 단순 타입이면 alias로 등록하지 않음 (e.g. Validator = Any)
_TRIVIAL_RHS: frozenset[str] = frozenset({
    "Any", "None", "int", "float", "str", "bool", "bytes",
    "object", "type", "dict", "list", "tuple", "set",
})


def _py_files(root: Path) -> list[Path]:
    return [
        p for p in root.rglob("*.py")
        if not any(part in p.parts for part in EXCLUDE_DIRS)
    ]


def _normalize(raw: str, imap: dict[str, str]) -> str | None:
    """forward ref 제거 → resolve → _canon(_norm(...))."""
    stripped = _FWD_REF_RE.sub(r"\1", raw)
    resolved = resolve_type(stripped, imap)
    return _canon(_norm(resolved))


def _split_generic_args(s: str) -> tuple[str, list[str]] | None:
    """'Base[A, B]' → ('Base', ['A', 'B']). 최외각 bracket이 없으면 None."""
    s = s.strip()
    bracket_pos = s.find("[")
    if bracket_pos == -1:
        return None
    base = s[:bracket_pos].strip()
    depth = 0
    end_pos = -1
    for i in range(bracket_pos, len(s)):
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                end_pos = i
                break
    if end_pos != len(s) - 1:
        return None
    inner = s[bracket_pos + 1:end_pos]
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in inner:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if depth == 0 and ch == ",":
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return base, args


def _collect_tvars(tree: ast.Module) -> set[str]:
    """모듈에서 TypeVar 정의 이름 수집."""
    tvars: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        tgt = node.targets[0]
        val = node.value
        if not isinstance(tgt, ast.Name):
            continue
        if not isinstance(val, ast.Call):
            continue
        func = val.func
        fname = (getattr(func, "id", None) or getattr(func, "attr", None))
        if fname in ("TypeVar", "ParamSpec", "TypeVarTuple"):
            tvars.add(tgt.id)
    return tvars


def _build_generic_alias_templates(gt_root: Path) -> list[dict]:
    """프로젝트 소스에서 generic type alias 템플릿 수집.

    반환 형식:
        [{'alias': 'TResult',
          'base_can': 'rusty.Result',
          'args': [None, 'trans.CannotTransform']},  # None = TypeVar (capture)
         ...]
    """
    templates: list[dict] = []
    seen: set[tuple] = set()  # 중복 방지

    for py_file in _py_files(gt_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue

        stem = py_file.stem
        file_imap = build_import_map(tree)
        local_imap = dict(file_imap)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name not in local_imap:
                    local_imap[node.name] = f"{stem}.{node.name}"

        tvars = _collect_tvars(tree)
        # TypeVar도 local_imap에 추가 (canonical 변환에 사용)
        for tv in tvars:
            if tv not in local_imap:
                local_imap[tv] = f"{stem}.{tv}"

        top_level_stmts: list[ast.stmt] = list(tree.body)
        for cls_node in ast.walk(tree):
            if isinstance(cls_node, ast.ClassDef):
                top_level_stmts.extend(cls_node.body)

        for node in top_level_stmts:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                continue
            alias_name = node.targets[0].id
            if not (alias_name[0].isupper() or
                    (alias_name.startswith("_") and len(alias_name) > 1 and alias_name[1].isupper())):
                continue
            try:
                rhs = ast.unparse(node.value)
            except Exception:
                continue

            parsed = _split_generic_args(rhs)
            if not parsed:
                continue
            base_raw, args_raw = parsed

            # TypeVar를 하나 이상 포함해야 generic alias
            if not any(a.strip() in tvars for a in args_raw):
                continue

            base_can = _normalize(base_raw, local_imap)
            if not base_can:
                continue

            args_can: list[str | None] = []
            for a in args_raw:
                stripped_a = a.strip()
                if stripped_a in tvars:
                    args_can.append(None)  # TypeVar → capture
                else:
                    can = _normalize(stripped_a, local_imap)
                    args_can.append(can)

            key = (alias_name, base_can, tuple(args_can))
            if key in seen:
                continue
            seen.add(key)
            templates.append({"alias": alias_name, "base_can": base_can, "args": args_can})

    return templates


def _apply_generic_alias_to_type(
    s: str,
    templates: list[dict],
    file_imap: dict[str, str],
    available: set[str],
) -> str:
    """예측 타입 문자열에서 generic alias 확장 형식을 alias 형식으로 재귀 치환.

    예) Result[Line, CannotTransform] → TResult[Line]
    """
    s = s.strip()
    parsed = _split_generic_args(s)
    if parsed is None:
        return s

    base_raw, args_raw = parsed
    # 자식 arg 먼저 재귀 처리
    processed_args = [
        _apply_generic_alias_to_type(a, templates, file_imap, available)
        for a in args_raw
    ]

    base_can = _normalize(base_raw, file_imap)
    if base_can:
        for tmpl in templates:
            if tmpl["base_can"] != base_can:
                continue
            if len(processed_args) != len(tmpl["args"]):
                continue
            if tmpl["alias"] not in available:
                continue

            captured: list[str] = []
            matched = True
            for arg, tmpl_arg in zip(processed_args, tmpl["args"]):
                if tmpl_arg is None:
                    captured.append(arg)
                else:
                    arg_can = _normalize(arg, file_imap)
                    if arg_can != tmpl_arg:
                        matched = False
                        break
            if matched:
                if captured:
                    return f"{tmpl['alias']}[{', '.join(captured)}]"
                return tmpl["alias"]

    return f"{base_raw}[{', '.join(processed_args)}]"


def _split_union_args(s: str) -> list[str] | None:
    s = s.strip()
    for prefix in ("Union[", "typing.Union["):
        if s.startswith(prefix) and s.endswith("]"):
            return _split_generic_args("_U" + s[len(prefix) - 1:])[1]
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
    if parts:
        parts.append("".join(cur).strip())
        return parts
    return None


def _strip_qualifiers_for_alias_match(s: str) -> str:
    return re.sub(r'(?<![\w])(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)', r'\1', s)


def _union_ok_err_to_result(
    s: str,
    file_imap: dict[str, str],
    available: set[str],
) -> str | None:
    """Collapse Union[Ok[T], Err[E]] into Result[T, E] when Result is available."""
    if "Result" not in available:
        return None
    args = _split_union_args(s)
    if not args or len(args) != 2:
        return None

    ok_arg: str | None = None
    err_arg: str | None = None
    for arg in args:
        parsed = _split_generic_args(arg)
        if not parsed:
            return None
        base, inner = parsed
        if len(inner) != 1:
            return None
        base_can = _normalize(base, file_imap) or base
        base_name = base_can.rsplit(".", 1)[-1]
        if base_name == "Ok":
            ok_arg = _strip_qualifiers_for_alias_match(inner[0])
        elif base_name == "Err":
            err_arg = _strip_qualifiers_for_alias_match(inner[0])
        else:
            return None
    if ok_arg is None or err_arg is None:
        return None
    return f"Result[{ok_arg}, {err_arg}]"


def _build_simple_alias_map(gt_root: Path) -> dict[str, str]:
    """Collect simple aliases such as Index = int for reverse-key variants only."""
    result: dict[str, str] = {}
    for py_file in _py_files(gt_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue
        file_imap = build_import_map(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                file_imap.setdefault(node.name, f"{py_file.stem}.{node.name}")
        for node in tree.body:
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            alias = node.targets[0].id
            if not (alias[0].isupper() or (alias.startswith("_") and len(alias) > 1 and alias[1].isupper())):
                continue
            try:
                rhs = ast.unparse(node.value)
                can = _normalize(rhs, file_imap)
            except Exception:
                continue
            if can and can != alias and len(can) <= 80:
                result[alias] = can
    return result


def _build_reverse_alias_map(gt_root: Path) -> dict[str, str]:
    """프로젝트 소스를 스캔해 {expanded_canonical → bare_alias_name} 역방향 맵 반환."""
    reverse: dict[str, str] = {}

    for py_file in _py_files(gt_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue

        stem = py_file.stem
        try:
            module_name = ".".join(py_file.relative_to(gt_root).with_suffix("").parts)
        except ValueError:
            module_name = stem
        module_aliases = [stem]
        if module_name and module_name not in module_aliases:
            module_aliases.insert(0, module_name)
        if module_name.startswith("src."):
            no_src = module_name.split(".", 1)[1]
            if no_src not in module_aliases:
                module_aliases.append(no_src)
        file_imap = build_import_map(tree)

        # local class/TypeVar 이름 → module.Name (forward ref 해소용).
        # Keep the short stem alias as a fallback by emitting canonical variants below.
        local_imap = dict(file_imap)
        local_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                local_names.add(node.name)
                if node.name not in local_imap:
                    local_imap[node.name] = f"{module_aliases[0]}.{node.name}"

        # 모듈 레벨 + 클래스 바디 레벨만 순회 (함수 body 안 로컬 변수 제외).
        # 예) 메서드 내 `_Region = Region` 같은 로컬 alias가 TypeAlias로 잘못 등록되는 것 방지.
        top_level_stmts: list[ast.stmt] = list(tree.body)
        for cls_node in ast.walk(tree):
            if isinstance(cls_node, ast.ClassDef):
                top_level_stmts.extend(cls_node.body)

        for node in top_level_stmts:
            alias_name: str | None = None
            alias_raw: str | None = None

            # X = SomeType  (PascalCase or _UPPER_SNAKE_CASE heuristic)
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and (node.targets[0].id[0].isupper()
                         or (node.targets[0].id.startswith("_")
                             and len(node.targets[0].id) > 1
                             and node.targets[0].id[1].isupper()))):
                alias_name = node.targets[0].id
                val = node.value
                # X = TypeVar("X", bound=SomeType) → bound만 추출
                if (isinstance(val, ast.Call) and
                        isinstance(val.func, (ast.Name, ast.Attribute)) and
                        (getattr(val.func, "id", None) == "TypeVar" or
                         getattr(val.func, "attr", None) == "TypeVar")):
                    for kw in val.keywords:
                        if kw.arg == "bound":
                            try:
                                alias_raw = ast.unparse(kw.value)
                            except Exception:
                                pass
                            break
                else:
                    try:
                        alias_raw = ast.unparse(val)
                    except Exception:
                        pass

            # X: TypeAlias = SomeType
            elif (isinstance(node, ast.AnnAssign) and node.value is not None
                    and isinstance(node.target, ast.Name)):
                try:
                    ann_str = ast.unparse(node.annotation)
                except Exception:
                    ann_str = ""
                if "TypeAlias" in ann_str:
                    alias_name = node.target.id
                    try:
                        alias_raw = ast.unparse(node.value)
                    except Exception:
                        pass

            if not alias_name or not alias_raw:
                continue
            # 단순 primitive/generic 타입을 alias로 등록하지 않음 (e.g. Validator = Any)
            if alias_raw.strip() in _TRIVIAL_RHS:
                continue
            try:
                canonical = _normalize(alias_raw, local_imap)
                if canonical and canonical != alias_name:
                    # Type[Any] normalizes to bare `type`; treating that as a
                    # reverse alias makes inner substitution rewrite
                    # `type[Enum]` into `AnyType[Enum]`, which is too broad.
                    if canonical in _TRIVIAL_RHS:
                        continue
                    # 너무 긴 canonical은 실제 annotation에 등장하지 않으므로 제외
                    if len(canonical) > 500:
                        continue
                    # 이미 등록된 경우 첫 번째 wins
                    canonical_variants = {canonical}
                    for local_name in local_names:
                        for mod_alias in module_aliases:
                            short_pat = re.compile(rf'(?<![.\w]){re.escape(stem)}\.{re.escape(local_name)}(?![.\w])')
                            full_pat = re.compile(rf'(?<![.\w]){re.escape(module_aliases[0])}\.{re.escape(local_name)}(?![.\w])')
                            canonical_variants.add(short_pat.sub(f"{mod_alias}.{local_name}", canonical))
                            canonical_variants.add(full_pat.sub(f"{mod_alias}.{local_name}", canonical))
                    for canonical_variant in canonical_variants:
                        if len(canonical_variant) > 500:
                            continue
                        if canonical_variant not in reverse:
                            reverse[canonical_variant] = alias_name
            except Exception:
                pass

    # Fixpoint: canonical key 안에 남아있는 내부 alias 이름을 재귀 확장
    # 예) tuple[list[str], list[str], _LogicalMapping] → _LogicalMapping을 그 canonical로 치환
    # 매 iteration은 이전 iteration에서 새로 추가된 항목만 대상으로 처리 (전체 재처리 방지)
    alias_to_canonical: dict[str, str] = {alias: can for can, alias in reverse.items()}
    simple_aliases = _build_simple_alias_map(gt_root)
    simple_aliases.update({
        alias: can
        for alias, can in alias_to_canonical.items()
        if re.fullmatch(r"[A-Za-z_]\w*(?:\[[^\]]+\])?", can or "")
        and alias not in _TRIVIAL_RHS
    })
    for canonical, alias_name in list(reverse.items()):
        for alias, can in simple_aliases.items():
            pat = re.compile(rf'(?<![.\w]){re.escape(alias)}(?![\w])')
            expanded = pat.sub(lambda _m, repl=can: repl, canonical)
            if expanded != canonical and len(expanded) <= 500 and expanded not in reverse:
                reverse[expanded] = alias_name
                alias_to_canonical[alias_name] = expanded
    to_expand = list(reverse.items())
    for _ in range(5):  # alias 중첩 깊이는 실제로 5 이하
        compiled = [
            (re.compile(rf'(?<![.\w]){re.escape(a)}(?![.\w])'), c)
            for a, c in alias_to_canonical.items()
        ]
        new_entries: dict[str, str] = {}
        for canonical, alias_name in to_expand:
            expanded = canonical
            for pat, inner_can in compiled:
                if pat.search(expanded):
                    expanded = pat.sub(lambda m, r=inner_can: r, expanded)
                    if len(expanded) > 500:
                        break  # 확장 결과가 너무 길면 중단
            if expanded != canonical and len(expanded) <= 500 and expanded not in reverse:
                new_entries[expanded] = alias_name
        if not new_entries:
            break
        reverse.update(new_entries)
        alias_to_canonical.update({v: k for k, v in new_entries.items()})
        to_expand = list(new_entries.items())  # 다음 iteration은 신규 항목만

    return reverse


# ---------------------------------------------------------------------------
# 클래스 상속 계층 구축
# ---------------------------------------------------------------------------

_EXTERNAL_CLASS_BASES: dict[str, set[str]] = {
    # click is outside the TypyBench project tree, so source scanning can see
    # TyperGroup -> click.core.Group but not click.core.Group -> click.core.Command.
    "click.core.Group": {"click.core.Command"},
    "click.Group": {"click.Command"},
    "click.core.Argument": {"click.core.Parameter", "click.Parameter"},
    "click.Argument": {"click.Parameter", "click.core.Parameter"},
    "click.core.Option": {"click.core.Parameter", "click.Parameter"},
    "click.Option": {"click.Parameter", "click.core.Parameter"},
    "starlette.responses.JSONResponse": {"starlette.responses.Response", "Response"},
    "fastapi.responses.JSONResponse": {"starlette.responses.Response", "Response"},
    "JSONResponse": {"starlette.responses.Response", "Response"},
}


def _module_name_for_py_file(root: Path, py_file: Path) -> str:
    rel = py_file.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _class_base_name(base: ast.expr, imap: dict[str, str]) -> str | None:
    if isinstance(base, ast.Name):
        return imap.get(base.id, base.id)
    if isinstance(base, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = base
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            first = parts[-1]
            resolved = imap.get(first, first)
            rest = ".".join(reversed(parts[:-1]))
            return f"{resolved}.{rest}" if rest else resolved
    try:
        return ast.unparse(base)
    except Exception:
        return None


def _build_class_hierarchy(gt_root: Path) -> dict[str, set[str]]:
    """프로젝트 소스에서 {ClassName/FQN: {DirectBaseName/FQN, ...}} 수집."""
    hierarchy: dict[str, set[str]] = {k: set(v) for k, v in _EXTERNAL_CLASS_BASES.items()}
    for py_file in _py_files(gt_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue

        module_name = _module_name_for_py_file(gt_root, py_file)
        module_aliases = [module_name] if module_name else []
        if "." in module_name:
            # build_import_map can resolve `from typer.core import X` as
            # `core.X`; keep that short module form in the hierarchy too.
            module_aliases.append(module_name.split(".", 1)[1])
        file_imap = build_import_map(tree)
        local_imap = dict(file_imap)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for mod_alias in module_aliases:
                    local_imap.setdefault(node.name, f"{mod_alias}.{node.name}")

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases: set[str] = set()
            for base in node.bases:
                resolved = _class_base_name(base, local_imap)
                if not resolved:
                    continue
                bases.add(resolved)
                simple = resolved.split(".")[-1]
                if simple and simple.isidentifier():
                    bases.add(simple)
            if bases:
                hierarchy.setdefault(node.name, set()).update(bases)
                for mod_alias in module_aliases:
                    hierarchy.setdefault(f"{mod_alias}.{node.name}", set()).update(bases)
    return hierarchy


# ---------------------------------------------------------------------------
# alias expansion map: alias_name → 포함 멤버 집합
# ---------------------------------------------------------------------------

def _extract_canonical_union_members(canonical: str) -> set[str] | None:
    """canonical union 문자열에서 simple-name 멤버 집합 추출."""
    try:
        tree = ast.parse(canonical, mode="eval")
        parts = _extract_union_parts(tree.body)
        if parts is None:
            return None
        return {ast.unparse(p).split(".")[-1] for p in parts}
    except Exception:
        return None


def _build_alias_expansion_map(reverse_map: dict[str, str]) -> dict[str, frozenset[str]]:
    """reverse_alias_map에서 alias_name → simple-name 멤버 집합 구축."""
    expansion: dict[str, set[str]] = {}
    for canonical, alias_name in reverse_map.items():
        members = _extract_canonical_union_members(canonical)
        if members:
            expansion.setdefault(alias_name, set()).update(members)
    return {k: frozenset(v) for k, v in expansion.items()}


# ---------------------------------------------------------------------------
# Union 단순화: subtype 관계 기반
# ---------------------------------------------------------------------------

# Numeric tower는 source-level annotation 보존을 위해 보수적으로 적용한다.
# bool은 int의 strict subclass라 bool | int는 int로 접고,
# int | float는 benchmark/eval canonicalization에 맞춰 float로 접는다.
_NUMERIC_TOWER: list[str] = ["bool", "int", "float", "complex"]
_NUMERIC_RANK:  dict[str, int] = {t: i for i, t in enumerate(_NUMERIC_TOWER)}


def _simplify_numeric(parts: list[str]) -> list[str]:
    """Apply conservative numeric simplifications for source annotations."""
    result: list[str] = []
    for part in parts:
        if part == "bool" and "int" in parts:
            continue
        if part == "int" and "float" in parts:
            continue
        if part not in result:
            result.append(part)
    return result


def _simplify_by_alias_absorption(
    parts: list[str],
    alias_expansion: dict[str, frozenset[str]],
    available: set[str] | None = None,
) -> list[str]:
    """Union에서 alias 하나가 나머지 멤버를 이미 포함하면 alias 하나로 축약.

    두 가지 케이스:
    - Case 1: Union의 한 멤버가 alias일 때, 나머지 멤버가 alias 안에 있으면 alias만 남김
              예: Union[None, _TYPE_TIMEOUT] → _TYPE_TIMEOUT  (None ∈ _TYPE_TIMEOUT)
    - Case 2: Union 멤버 전체가 어떤 alias의 expansion subset일 때 alias로 치환
              예: Union[_TYPE_DEFAULT, float] → _TYPE_TIMEOUT
    """

    def is_absorbed(simple: str, member_simples: frozenset[str]) -> bool:
        # Do not use the numeric tower here: int should not be absorbed by
        # aliases that merely contain float/complex.
        return simple in member_simples

    simples = [p.split(".")[-1] for p in parts]

    # Case 1: Union의 한 멤버가 alias → 나머지 흡수 여부 확인
    for i, (part, simple) in enumerate(zip(parts, simples)):
        members = alias_expansion.get(simple)
        if members is None:
            continue
        member_simples = frozenset(m.split(".")[-1] for m in members)
        others = [s for j, s in enumerate(simples) if j != i]
        if others and all(is_absorbed(s, member_simples) for s in others):
            return [part]

    # Case 2: alias가 Union에 없지만 모든 멤버가 어떤 alias의 subset
    # numeric tower는 사용하지 않음 — int가 float를 통해 _TYPE_TIMEOUT에 흡수되는 오작동 방지
    if available:
        for alias_name, members in alias_expansion.items():
            if alias_name not in available:
                continue
            member_simples = frozenset(m.split(".")[-1] for m in members)
            if all(s in member_simples for s in simples):
                return [alias_name]

    return parts


_COMMON_EXTERNAL_UNION_PARENTS: frozenset[str] = frozenset({
    "click.core.Command",
    "click.Parameter",
    "click.core.Parameter",
})


def _simplify_by_common_external_parent(parts: list[str], hierarchy: dict[str, set[str]]) -> list[str]:
    """Collapse sibling project classes through a known external common parent."""
    cache: dict[str, set[str]] = {}

    def ancestors(name: str, visiting: frozenset[str] = frozenset()) -> set[str]:
        if name in cache:
            return cache[name]
        result: set[str] = set()
        for base in hierarchy.get(name, set()):
            if base not in visiting:
                result.add(base)
                result.update(ancestors(base, visiting | {name}))
        cache[name] = result
        return result

    out = list(parts)
    changed = False
    for parent in _COMMON_EXTERNAL_UNION_PARENTS:
        indices = [
            i for i, part in enumerate(out)
            if part == parent or parent in ancestors(part)
        ]
        if len(indices) < 2:
            continue
        first = indices[0]
        for i in reversed(indices[1:]):
            del out[i]
        out[first] = parent
        changed = True
    return out if changed else parts


def _simplify_by_parent(parts: list[str], hierarchy: dict[str, set[str]]) -> list[str]:
    """Union 멤버 중 다른 멤버의 subtype인 것을 제거 (simple name 기반 transitive)."""
    simples = [p.split(".")[-1] for p in parts]
    simple_set = set(simples)
    cache: dict[str, set[str]] = {}

    def ancestors(name: str, visiting: frozenset[str] = frozenset()) -> set[str]:
        if name in cache:
            return cache[name]
        result: set[str] = set()
        for base in hierarchy.get(name, set()):
            if base not in visiting:
                result.add(base)
                result.update(ancestors(base, visiting | {name}))
        cache[name] = result
        return result

    to_remove: set[int] = set()
    for i, s in enumerate(simples):
        if ancestors(s) & (simple_set - {s}):
            to_remove.add(i)

    return [p for i, p in enumerate(parts) if i not in to_remove]


def _literal_base_type(val: ast.expr) -> str | None:
    """val이 Literal[...] 이면 모든 값의 공통 Python base type("str"/"int"/"bytes") 반환."""
    if not isinstance(val, ast.Subscript):
        return None
    func = val.value
    if not ((isinstance(func, ast.Name) and func.id == "Literal")
            or (isinstance(func, ast.Attribute) and func.attr == "Literal")):
        return None
    slc = val.slice
    elts = slc.elts if isinstance(slc, ast.Tuple) else [slc]
    types: set[str] = set()
    for elt in elts:
        if not isinstance(elt, ast.Constant):
            return None
        v = elt.value
        if isinstance(v, str):
            types.add("str")
        elif isinstance(v, bool):  # bool이 int 전에 와야 함
            types.add("bool")
        elif isinstance(v, int):
            types.add("int")
        elif isinstance(v, bytes):
            types.add("bytes")
        else:
            return None
    return types.pop() if len(types) == 1 else None


def _find_module_file(module: str, from_dir: Path) -> Path | None:
    """module FQN을 from_dir 기준으로 파일 경로로 변환.

    예: "rich.console" → from_dir/console.py  (from_dir가 rich/ 패키지 내부인 경우)
    """
    parts = module.split(".")
    for i in range(len(parts)):
        sub = parts[i:]
        candidate = from_dir.joinpath(*sub[:-1], sub[-1] + ".py") if len(sub) > 1 else from_dir / (sub[0] + ".py")
        if candidate.exists():
            return candidate
        pkg = from_dir.joinpath(*sub, "__init__.py")
        if pkg.exists():
            return pkg
    return None


_TUPLE_CAPITAL_RE = re.compile(r'\bTuple\b')
_TUPLE_SUBSCRIPT_RE = re.compile(r'^tuple\[(.+)\]$', re.DOTALL)

# Numeric tower is intentionally not used for NamedTuple/tuple absorption.


def _top_level_split(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _simple_type_name(t: str) -> str:
    t = t.strip().strip('"\'')
    t = _TUPLE_CAPITAL_RE.sub("tuple", t)
    for prefix in ("typing.", "builtins."):
        if t.startswith(prefix):
            t = t[len(prefix):]
    return t.rsplit(".", 1)[-1]


def _union_parts_for_equiv(t: str) -> list[str] | None:
    t = t.strip()
    parsed = _split_generic_args(t)
    if parsed:
        base, args = parsed
        base_simple = _simple_type_name(base)
        if base_simple in {"Union", "Optional"}:
            if base_simple == "Optional" and len(args) == 1:
                return ["None", args[0]]
            return args
    depth = 0
    pieces: list[str] = []
    cur: list[str] = []
    saw_pipe = False
    for ch in t:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "|" and depth == 0:
            saw_pipe = True
            pieces.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if saw_pipe:
        pieces.append("".join(cur).strip())
        return pieces
    return None


def _types_equivalent_for_namedtuple(a: str, b: str) -> bool:
    a = _TUPLE_CAPITAL_RE.sub("tuple", a.strip())
    b = _TUPLE_CAPITAL_RE.sub("tuple", b.strip())
    a_union = _union_parts_for_equiv(a)
    b_union = _union_parts_for_equiv(b)
    if a_union is not None or b_union is not None:
        if a_union is None:
            a_union = [a]
        if b_union is None:
            b_union = [b]
        norm_a = {_canonical_namedtuple_field_type(p) for p in a_union}
        norm_b = {_canonical_namedtuple_field_type(p) for p in b_union}
        return norm_a == norm_b

    parsed_a = _split_generic_args(a)
    parsed_b = _split_generic_args(b)
    if parsed_a or parsed_b:
        if not parsed_a or not parsed_b:
            return False
        base_a, args_a = parsed_a
        base_b, args_b = parsed_b
        if _simple_type_name(base_a) != _simple_type_name(base_b):
            return False
        if len(args_a) != len(args_b):
            return False
        return all(_types_equivalent_for_namedtuple(x, y) for x, y in zip(args_a, args_b))

    return _simple_type_name(a) == _simple_type_name(b)


def _canonical_namedtuple_field_type(t: str) -> str:
    parsed = _split_generic_args(t.strip())
    if parsed:
        base, args = parsed
        base_simple = _simple_type_name(base)
        if base_simple == "Optional" and len(args) == 1:
            return "Union[None," + _canonical_namedtuple_field_type(args[0]) + "]"
        if base_simple == "Union":
            return "Union[" + ",".join(sorted(_canonical_namedtuple_field_type(a) for a in args)) + "]"
        return base_simple + "[" + ",".join(_canonical_namedtuple_field_type(a) for a in args) + "]"
    union = _union_parts_for_equiv(t)
    if union is not None:
        return "Union[" + ",".join(sorted(_canonical_namedtuple_field_type(a) for a in union)) + "]"
    return _simple_type_name(t)


def _namedtuple_subsumes_tuple(nt_equiv: str, tuple_str: str) -> bool:
    """NamedTuple equivalent(nt_equiv)가 tuple_str와 같은 구조이면 True.

    Optional[T] / Union[None, T] 표기 차이와 import-qualified 이름 차이는 허용한다.
    Numeric tower(int ⊆ float)는 source-level annotation 보존을 위해 적용하지 않는다.
    """
    nt_equiv = _TUPLE_CAPITAL_RE.sub("tuple", nt_equiv.strip())
    tuple_str = _TUPLE_CAPITAL_RE.sub("tuple", tuple_str.strip())
    if nt_equiv == tuple_str:
        return True
    m_nt = _TUPLE_SUBSCRIPT_RE.match(nt_equiv)
    m_tu = _TUPLE_SUBSCRIPT_RE.match(tuple_str)
    if not m_nt or not m_tu:
        return False
    nt_types = _top_level_split(m_nt.group(1))
    tup_types = _top_level_split(m_tu.group(1))
    if len(nt_types) != len(tup_types):
        return False
    return all(
        _types_equivalent_for_namedtuple(nt_t, tu_t)
        for nt_t, tu_t in zip(nt_types, tup_types)
    )


def _replace_namedtuple_equiv_type(type_str: str, namedtuple_map: dict[str, str]) -> str:
    """Replace a tuple slot, including one wrapped in Optional or Union.

    A tuple used as a collection element is only structurally similar to a
    NamedTuple; its elements need not be instances of that NamedTuple.
    """
    original = type_str.strip()
    raw = _TUPLE_CAPITAL_RE.sub("tuple", original)
    for name, equiv in namedtuple_map.items():
        if _namedtuple_subsumes_tuple(equiv, raw):
            return name

    parsed = _split_generic_args(raw)
    if not parsed:
        return original
    base, args = parsed
    if _simple_type_name(base) not in {"Optional", "Union"}:
        return original
    new_args = [_replace_namedtuple_equiv_type(arg, namedtuple_map) for arg in args]
    if new_args == args:
        return original
    return f"{base}[{', '.join(new_args)}]"


def _replace_namedtuple_equiv_annotation(
    ann_node: ast.expr, namedtuple_map: dict[str, str] | None,
) -> str | None:
    if not namedtuple_map:
        return None
    try:
        raw = ast.unparse(ann_node)
    except Exception:
        return None
    replaced = _replace_namedtuple_equiv_type(raw, namedtuple_map)
    return replaced if replaced != raw else None


def _extract_namedtuple_equiv(cls_node: ast.ClassDef) -> str | None:
    """ClassDef가 NamedTuple 상속이면 equivalent tuple 타입 문자열 반환.

    e.g. class ColorTriplet(NamedTuple): red: float; green: float; blue: float
         → "tuple[float, float, float]"
    """
    is_nt = any(
        (isinstance(b, ast.Name) and b.id == "NamedTuple") or
        (isinstance(b, ast.Attribute) and b.attr == "NamedTuple")
        for b in cls_node.bases
    )
    if not is_nt:
        return None
    field_types: list[str] = []
    for stmt in cls_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            try:
                field_types.append(ast.unparse(stmt.annotation))
            except Exception:
                return None
    if not field_types:
        return None
    return f"tuple[{', '.join(field_types)}]"


def _scan_file_for_union_hints(
    src_tree: ast.Module,
) -> tuple[dict[str, str], dict[str, str]]:
    """파일 top-level에서 Literal TypeAlias와 NamedTuple equiv를 한 번에 수집.

    반환: (literal_map, namedtuple_map)
      literal_map:    {name: "str"/"int"/"bytes"}
      namedtuple_map: {name: "tuple[T1, T2, ...]"}
    """
    lit: dict[str, str] = {}
    nt:  dict[str, str] = {}
    for node in src_tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            base = _literal_base_type(node.value)
            if base:
                lit[node.targets[0].id] = base
        elif isinstance(node, ast.ClassDef):
            equiv = _extract_namedtuple_equiv(node)
            if equiv:
                nt[node.name] = equiv
    return lit, nt


def _collect_type_hint_maps(
    tree: ast.Module,
    from_dir: Path,
    file_imap: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """현재 파일 + import된 모듈에서 Literal TypeAlias와 NamedTuple equiv를 수집.

    반환: (literal_map, namedtuple_map)
      literal_map:    {"JustifyMethod": "str", ...}
      namedtuple_map: {"ColorTriplet": "tuple[float, float, float]", ...}
    """
    lit_map, nt_map = _scan_file_for_union_hints(tree)

    seen: set[Path] = set()
    for _iname, fqn in file_imap.items():
        if "." not in fqn:
            continue
        mod = fqn.rsplit(".", 1)[0]
        src_file = _find_module_file(mod, from_dir)
        if src_file is None or src_file in seen:
            continue
        seen.add(src_file)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                src_tree = ast.parse(src_file.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        f_lit, f_nt = _scan_file_for_union_hints(src_tree)
        lit_map.update(f_lit)
        nt_map.update(f_nt)

    return lit_map, nt_map


def _collect_literal_type_map(
    tree: ast.Module,
    from_dir: Path,
    file_imap: dict[str, str],
) -> dict[str, str]:
    """하위 호환용 래퍼 — Literal 맵만 반환."""
    lit, _ = _collect_type_hint_maps(tree, from_dir, file_imap)
    return lit


def _extract_union_parts(node: ast.expr) -> list[ast.expr] | None:
    """Union annotation AST 노드 → 구성 타입 노드 리스트. Union이 아니면 None."""
    # X | Y (Python 3.10+)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left  = _extract_union_parts(node.left)
        right = _extract_union_parts(node.right)
        l = left  if left  is not None else [node.left]
        r = right if right is not None else [node.right]
        return l + r
    # Union[X, Y, ...] or typing.Union[X, Y, ...]
    if isinstance(node, ast.Subscript):
        func = node.value
        is_union = (
            (isinstance(func, ast.Name) and func.id == "Union") or
            (isinstance(func, ast.Attribute) and func.attr == "Union")
        )
        if is_union:
            slc = node.slice
            return list(slc.elts) if isinstance(slc, ast.Tuple) else [slc]
    return None


def _node_simple_name(node: ast.expr, imap: dict[str, str]) -> str | None:
    """단순 Name/Attribute 노드 → resolve된 이름. 복합 타입(Subscript 등)은 None."""
    if isinstance(node, ast.Constant) and node.value is None:
        return "None"
    # forward reference 문자열 상수: e.g. "RenderableType" | str 에서 "RenderableType" 부분
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        return imap.get(val, val)
    if isinstance(node, ast.Name):
        return imap.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            chain = ".".join(reversed(parts))
            first = parts[-1]   # leftmost (e.g. "manager")
            class_name = parts[0]  # rightmost (e.g. "OptionManager")
            resolved = imap.get(first, first)
            rest = ".".join(reversed(parts[:-1]))
            result = f"{resolved}.{rest}" if rest else resolved
            # leftmost가 imap에 없지만 class_name이 imap에 있고
            # imap[class_name]이 chain으로 끝나면 동일 타입 → fully-qualified로 교체
            # 예) manager.OptionManager, imap["OptionManager"]="flake8.options.manager.OptionManager"
            if first not in imap and class_name in imap:
                fq = imap[class_name]
                if fq.endswith(chain):
                    return fq
            return result
    return None


_ANY_NAMES = frozenset({"Any", "typing.Any"})
_BYTES_LIKE = frozenset({"bytes", "bytearray", "memoryview"})


_PATHLIKE_BARE_NAMES = frozenset({"PathLike", "os.PathLike"})
_PATHLIKE_STR_NAMES = frozenset({"PathLike[str]", "os.PathLike[str]"})


def _pathlike_union_with_str_fix(parts: list[str]) -> list[str] | None:
    """Specialize bare os.PathLike to os.PathLike[str] when str is present.

    Do not apply if bytes is in the union: bare PathLike could mean
    PathLike[bytes] in that case.
    """
    if "bytes" in parts:
        return None
    if "str" not in parts:
        return None
    if not any(p in _PATHLIKE_BARE_NAMES for p in parts):
        return None

    changed = False
    fixed: list[str] = []
    for part in parts:
        if part in _PATHLIKE_BARE_NAMES:
            replacement = f"{part}[str]"
            changed = True
        else:
            replacement = part
        if replacement not in fixed:
            fixed.append(replacement)
    return fixed if changed else None


def _split_union_type_string(s: str) -> list[str]:
    s = s.strip()
    if s.startswith("Union[") and s.endswith("]"):
        return _split_generic_args(s)[1]
    if s.startswith("typing.Union[") and s.endswith("]"):
        return _split_generic_args(s)[1]
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if depth == 0 and s.startswith(" | ", i):
            parts.append("".join(cur).strip())
            cur = []
            i += 3
            continue
        cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts if len(parts) > 1 else [s]


def _is_env_var_type(s: str) -> bool:
    s = s.strip().strip("\'\"")
    return s == "Var" or s.endswith(".Var")


def _is_env_unset_type(s: str) -> bool:
    s = s.strip().strip("\'\"")
    return s == "_Unset" or s.endswith("._Unset")


def _is_patches_value_like_type(s: str) -> bool:
    s = s.strip()
    union = _split_union_type_string(s)
    if len(union) > 1:
        return all(_is_patches_value_like_type(part) for part in union)
    if s in {"str", "Any", "typing.Any"} or _is_env_unset_type(s):
        return True
    parsed = _split_generic_args(s)
    if parsed is None:
        return False
    base, args = parsed
    if base.split(".")[-1] != "tuple" or not args:
        return False
    if len(args) == 2 and args[1] == "...":
        return all(
            part in {"str", "Any", "typing.Any"} or _is_env_var_type(part)
            for part in _split_union_type_string(args[0])
        )
    return all(arg in {"str", "Any", "typing.Any"} or _is_env_var_type(arg) for arg in args)


def _is_patches_pair_like_type(s: str) -> bool:
    parsed = _split_generic_args(s.strip())
    if parsed is None:
        return False
    base, args = parsed
    if base.split(".")[-1] != "tuple" or len(args) != 2:
        return False
    return args[0] == "str" and _is_patches_value_like_type(args[1])


def _patches_t_like_alias(ann_str: str, file_imap: dict[str, str], available: set[str]) -> str | None:
    if "PatchesT" not in available:
        return None
    canonical = _normalize(ann_str, file_imap)
    if not canonical:
        return None
    parsed = _split_generic_args(canonical)
    if parsed is None:
        return None
    base, args = parsed
    if base.split(".")[-1] != "tuple" or len(args) != 2 or args[1] != "...":
        return None
    pair_union = _split_union_type_string(args[0])
    if pair_union and all(_is_patches_pair_like_type(part) for part in pair_union):
        return "PatchesT"
    return None


def _simplify_union_annotation(
    ann_node: ast.expr,
    file_imap: dict[str, str],
    hierarchy: dict[str, set[str]] | None = None,
    alias_expansion: dict[str, frozenset[str]] | None = None,
    available: set[str] | None = None,
    literal_type_map: dict[str, str] | None = None,
    namedtuple_map: dict[str, str] | None = None,
) -> str | None:
    """annotation Union의 subtype을 제거한 새 annotation 문자열 반환.
    변경 없으면 None."""
    parts_nodes = _extract_union_parts(ann_node)
    if not parts_nodes or len(parts_nodes) < 2:
        return None

    # Union에 Any / typing.Any 가 있으면 전체를 Any로 축약
    # 단, 나머지 멤버가 None뿐인 경우(Optional[Any])는 제외
    _part_strs = []
    for part in parts_nodes:
        try:
            _part_strs.append(ast.unparse(part))
        except Exception:
            _part_strs.append("")
    if any(s in _ANY_NAMES for s in _part_strs):
        non_any = [s for s in _part_strs if s not in _ANY_NAMES]
        if non_any and all(s == "None" for s in non_any):
            pass  # Optional[Any] — 축약하지 않음
        else:
            return "Any"

    # Literal-alias가 base type을 커버하면 base type 제거
    # e.g. Union[JustifyMethod, str] → JustifyMethod
    #      (JustifyMethod = Literal["left", "right", ...] ⊆ str)
    if literal_type_map:
        base_types_to_remove: set[str] = set()
        for part in _part_strs:
            # bare name으로 조회 (import alias 포함)
            resolved = file_imap.get(part, part)
            bare = resolved.rsplit(".", 1)[-1]
            base = literal_type_map.get(bare) or literal_type_map.get(resolved)
            if base:
                base_types_to_remove.add(base)
        if base_types_to_remove:
            new_parts = [p for p in _part_strs if p not in base_types_to_remove]
            if new_parts and len(new_parts) < len(_part_strs):
                return " | ".join(new_parts) if len(new_parts) > 1 else new_parts[0]

    # NamedTuple 클래스가 equivalent tuple 타입과 함께 있으면 tuple 제거
    # e.g. Union[tuple[int, int, int], ColorTriplet] → ColorTriplet
    # Numeric tower는 적용하지 않는다.
    if namedtuple_map:
        norm = [_TUPLE_CAPITAL_RE.sub("tuple", p) for p in _part_strs]
        tuples_to_remove: set[str] = set()
        for part in _part_strs:
            resolved = file_imap.get(part, part)
            bare = resolved.rsplit(".", 1)[-1]
            equiv = namedtuple_map.get(bare) or namedtuple_map.get(resolved)
            if not equiv:
                continue
            equiv_norm = _TUPLE_CAPITAL_RE.sub("tuple", equiv)
            for orig, n in zip(_part_strs, norm):
                if orig != part and _namedtuple_subsumes_tuple(equiv_norm, n):
                    tuples_to_remove.add(orig)
        if tuples_to_remove:
            new_parts = [p for p in _part_strs if p not in tuples_to_remove]
            if new_parts and len(new_parts) < len(_part_strs):
                return " | ".join(new_parts) if len(new_parts) > 1 else new_parts[0]

    # bytes-like 타입이 2개 이상 있으면 bytes 하나로 합침
    # e.g. Union[bytearray, bytes, memoryview] → bytes
    #      Union[bytearray, bytes, str] → Union[bytes, str]
    bytes_like_present = [s for s in _part_strs if s in _BYTES_LIKE]
    if _BYTES_LIKE <= set(bytes_like_present):  # 3개 모두 있을 때만
        rest = [s for s in _part_strs if s not in _BYTES_LIKE]
        merged = ["bytes"] + rest
        if len(merged) == 1:
            return "bytes"
        return " | ".join(merged)

    # NotImplementedType is an implementation artifact from binary special methods.
    # If it appears in a union with real return types, drop it.
    notimplemented_names = {"NotImplementedType", "types.NotImplementedType"}
    if len(_part_strs) > 1 and any(p in notimplemented_names for p in _part_strs):
        new_parts = [p for p in _part_strs if p not in notimplemented_names]
        if new_parts:
            return " | ".join(new_parts) if len(new_parts) > 1 else new_parts[0]

    pathlike_fixed = _pathlike_union_with_str_fix(_part_strs)
    if pathlike_fixed is not None:
        return " | ".join(pathlike_fixed) if len(pathlike_fixed) > 1 else pathlike_fixed[0]

    # 각 부분의 단순 이름 추출 (복합 타입은 None)
    names = [_node_simple_name(n, file_imap) for n in parts_nodes]

    # 단순 이름만 있는 부분에 parent class → alias absorption 단순화 적용
    simple_names = [n for n in names if n is not None]
    _all_simple = len(simple_names) == len(names)
    after_numeric = _simplify_numeric(simple_names)
    after_parent  = _simplify_by_parent(after_numeric, hierarchy) if hierarchy else after_numeric
    after_common_parent = (
        _simplify_by_common_external_parent(after_parent, hierarchy)
        if hierarchy and _all_simple else after_parent
    )
    if after_common_parent != after_parent:
        return " | ".join(after_common_parent) if len(after_common_parent) > 1 else after_common_parent[0]
    # alias absorption은 모든 멤버가 단순 이름일 때만 적용
    # — 복합 타입(Callable[...], tuple[str,int] 등)이 있으면 해당 부분을 날릴 수 있으므로 skip
    after_alias   = (
        _simplify_by_alias_absorption(after_common_parent, alias_expansion, available=available)
        if alias_expansion and _all_simple else after_common_parent
    )
    simplified = set(after_alias)

    # 변경 없으면 스킵
    if len(simplified) == len(simple_names):
        return None

    # Case 2: alias absorption이 원래 없던 alias 이름 하나로 축약한 경우
    # → 원본 노드에 해당 이름이 없으므로 직접 반환
    original_name_set = set(n for n in names if n is not None)
    new_names = simplified - original_name_set
    if new_names:
        # simplified에 새 alias 하나만 있어야 정상
        if len(after_alias) == 1 and after_alias[0] not in original_name_set:
            return after_alias[0].split(".")[-1]  # bare alias name 반환
        return None  # 복잡한 케이스 — 건너뜀

    # 살아남은 노드만 수집 (복합 타입은 항상 유지, 중복 resolved name은 첫 번째만)
    kept: list[str] = []
    seen_resolved: set[str] = set()
    for node, name in zip(parts_nodes, names):
        if name is not None and name not in simplified:
            continue  # subtype으로 제거
        if name is not None:
            if name in seen_resolved:
                continue  # 동일 resolved name 중복 → 제거
            seen_resolved.add(name)
        # forward reference 문자열 상수: 따옴표 없이 값 자체를 사용
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            kept.append(node.value.strip())
        else:
            try:
                kept.append(ast.unparse(node))
            except Exception:
                return None  # 재구성 불가

    if not kept:
        return None
    return " | ".join(kept) if len(kept) > 1 else kept[0]


def _apply_union_simplification(
    pred_file: Path,
    dry_run: bool = False,
    hierarchy: dict[str, set[str]] | None = None,
    alias_expansion: dict[str, frozenset[str]] | None = None,
) -> int:
    """파일 내 annotation Union에서 subtype/alias absorption 제거. 교체 수 반환."""
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    file_imap = build_import_map(tree)
    offsets   = _make_line_offsets(src)
    ann_nodes = _collect_annotation_nodes(tree)

    # alias absorption용 available 이름 집합
    available: set[str] = set(file_imap.keys())
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            available.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            available.add(node.targets[0].id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            available.add(node.target.id)

    # Literal + NamedTuple absorption 맵 (파일 + imports 한 번에 수집)
    literal_type_map, namedtuple_map = _collect_type_hint_maps(tree, pred_file.parent, file_imap)

    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for ann in ann_nodes:
        new_ann = _replace_namedtuple_equiv_annotation(
            ann, namedtuple_map or None,
        )
        if new_ann is None:
            new_ann = _simplify_union_annotation(
                ann, file_imap, hierarchy=hierarchy,
                alias_expansion=alias_expansion, available=available,
                literal_type_map=literal_type_map or None,
                namedtuple_map=namedtuple_map or None,
            )
        if new_ann is None:
            continue

        span = _node_span(offsets, ann)
        if span is None or span in seen_spans:
            continue
        start, end = span
        # 따옴표 스타일 차이 무시 (LLM은 "X", ast.unparse는 'X' 사용)
        if src[start:end].strip().replace('"', "'") != ast.unparse(ann).strip().replace('"', "'"):
            continue

        seen_spans.add(span)
        replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)

    replacements.sort(key=lambda r: r[0], reverse=True)
    src_chars = list(src)
    for start, end, new_ann in replacements:
        src_chars[start:end] = list(new_ann)
    pred_file.write_text("".join(src_chars), encoding="utf-8")
    return len(replacements)


# ---------------------------------------------------------------------------
# annotation 노드 수집 및 소스 교체 (alias 교체용)
# ---------------------------------------------------------------------------

def _build_reexport_simplification_map(gt_root: Path) -> dict[str, str]:
    """__init__.py의 re-export를 분석해 긴 모듈 경로 → 짧은 경로 맵 구축.

    예: typer/__init__.py에 `from .main import Typer` 가 있으면
        "typer.main.Typer" → "typer.Typer" 매핑 생성.
    긴 것이 우선 적용되도록 반환값은 정렬이 필요.
    """
    result: dict[str, str] = {}

    for init_file in sorted(gt_root.rglob("__init__.py")):
        rel = init_file.relative_to(gt_root)
        pkg_parts = list(rel.parts[:-1])  # __init__.py 제외
        package = ".".join(pkg_parts)     # e.g. "typer", "typer.utils"

        try:
            src = init_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(src)
        except Exception:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue

            if node.level > 0:
                # from .module import Name  (relative)
                base_parts = pkg_parts[:-(node.level - 1)] if node.level > 1 else pkg_parts
                full_module = ".".join(base_parts + [node.module])
            else:
                full_module = node.module

            for alias in node.names:
                name = alias.name
                as_name = alias.asname or name
                long_path  = f"{full_module}.{name}"
                short_path = f"{package}.{as_name}" if package else as_name
                if long_path != short_path and len(short_path) < len(long_path):
                    if long_path not in result or len(short_path) < len(result[long_path]):
                        result[long_path] = short_path

    return result


def _apply_reexport_simplification(
    pred_file: Path,
    reexport_map: dict[str, str],
    dry_run: bool = False,
) -> int:
    """__init__.py re-export 기반으로 긴 모듈 경로를 짧은 경로로 교체. 교체 수 반환.

    예: typer.main.Typer → typer.Typer
    annotation 단위로 ast.unparse 한 뒤 regex 치환을 적용하고,
    변경된 경우 원본 소스 span을 교체.
    긴 path부터 매칭해 부분 치환 오류 방지.
    """
    if not reexport_map:
        return 0

    # 긴 path부터 매칭 (longer-first 우선순위)
    sorted_pairs = sorted(reexport_map.items(), key=lambda kv: -len(kv[0]))
    # 각 long_path에 대한 compiled regex (word-boundary 체크: 앞뒤로 .이나 \w가 없어야 함)
    patterns = [
        (re.compile(rf'(?<![.\w]){re.escape(lp)}(?![.\w])'), sp)
        for lp, sp in sorted_pairs
    ]

    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    offsets = _make_line_offsets(src)
    ann_nodes = _collect_annotation_nodes(tree)

    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for ann in ann_nodes:
        try:
            ann_str = ast.unparse(ann)
        except Exception:
            continue

        new_str = ann_str
        for pat, short_path in patterns:
            new_str = pat.sub(short_path, new_str)
        if new_str == ann_str:
            continue

        span = _node_span(offsets, ann)
        if span is None or span in seen_spans:
            continue

        start, end = span
        if src[start:end].strip().replace('"', "'") != ann_str.strip().replace('"', "'"):
            continue

        seen_spans.add(span)
        replacements.append((start, end, new_str))

    if not replacements:
        return 0

    if not dry_run:
        replacements.sort(key=lambda r: r[0], reverse=True)
        src_chars = list(src)
        for start, end, new_ann in replacements:
            src_chars[start:end] = list(new_ann)
        pred_file.write_text("".join(src_chars), encoding="utf-8")

    return len(replacements)


def _apply_base_exception_coercion(pred_file: Path, dry_run: bool = False) -> int:
    """Exception 자손 클래스의 메서드 파라미터에서 BaseException → Exception 교체.

    예: PluginRequestedUnknownParameters(Flake8Exception) → Flake8Exception(Exception) 이므로
        __init__(self, name: str, exception: BaseException) → exception: Exception 으로 교체.
    파라미터 annotation에만 적용 (return annotation 제외).
    """
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    # 파일 내 클래스 → 직접 부모 이름 맵 (Name 또는 Attribute.attr)
    class_bases: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(base.attr)
            class_bases[node.name] = bases

    # Exception 자손 집합 (파일 내 이름 기준으로만 전이적으로 확장)
    exception_descendants: set[str] = {"Exception"}
    changed = True
    while changed:
        changed = False
        for cls, bases in class_bases.items():
            if cls not in exception_descendants and any(b in exception_descendants for b in bases):
                exception_descendants.add(cls)
                changed = True

    # Exception 자손 클래스의 메서드 파라미터 annotation만 수집
    param_anns: list[ast.expr] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name not in exception_descendants:
            continue
        for item in ast.walk(node):
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            all_args = item.args.args + item.args.posonlyargs + item.args.kwonlyargs
            for arg in all_args:
                if arg.annotation is not None:
                    param_anns.append(arg.annotation)

    if not param_anns:
        return 0

    _pat = re.compile(r'(?<![.\w])BaseException(?![.\w])')
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for ann in param_anns:
        try:
            ann_str = ast.unparse(ann)
        except Exception:
            continue
        new_str = _pat.sub("Exception", ann_str)
        if new_str == ann_str:
            continue
        span = _node_span(offsets, ann)
        if span is None or span in seen_spans:
            continue
        start, end = span
        if src[start:end].strip().replace('"', "'") != ann_str.strip().replace('"', "'"):
            continue
        seen_spans.add(span)
        replacements.append((start, end, new_str))

    if not replacements or dry_run:
        return len(replacements)

    replacements.sort(key=lambda r: r[0], reverse=True)
    src_chars = list(src)
    for start, end, new_str in replacements:
        src_chars[start:end] = list(new_str)
    pred_file.write_text("".join(src_chars), encoding="utf-8")
    return len(replacements)


def _apply_inner_alias_substitution(
    pred_file: Path,
    reverse_alias_map: dict[str, str],
    dry_run: bool = False,
) -> int:
    """annotation 내부의 canonical sub-expression을 alias name으로 교체.

    예) tuple[str, str, list[tuple[int, tuple[int, int]]]] 에서
        list[tuple[int, tuple[int, int]]] → _LogicalMapping
    결과: tuple[str, str, _LogicalMapping]

    전체 annotation이 아닌 내부 부분만 일치하는 경우를 처리.
    canonical을 길이 내림차순 정렬 후 순차 치환.
    """
    if not reverse_alias_map:
        return 0

    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    # canonical 길이 내림차순 정렬 (긴 것을 먼저 치환해 부분 매칭 방지)
    sorted_pairs = sorted(reverse_alias_map.items(), key=lambda kv: -len(kv[0]))
    # 전체 annotation 일치(단순 이름 포함)는 _postprocess_file이 처리.
    # 여기서는 복합 annotation 안에 등장하는 sub-expression을 치환하므로
    # 단순 이름(e.g. TemplateFilterCallable)도 포함해야 함.
    compound_pairs = sorted_pairs
    if not compound_pairs:
        return 0

    offsets = _make_line_offsets(src)
    ann_nodes = _collect_annotation_nodes(tree)
    file_imap = build_import_map(tree)

    # _build_reverse_alias_map과 동일하게 로컬 클래스/함수를 stem.Name으로 imap에 추가.
    # 예) blueprints.py의 BlueprintSetupState → 'blueprints.BlueprintSetupState'
    # 이렇게 해야 reverse_alias_map 키와 normalize 결과가 일치함.
    stem = pred_file.stem
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name not in file_imap:
                file_imap[node.name] = f"{stem}.{node.name}"

    # 이 파일에서 사용 가능한 이름 집합 (import + local def)
    available: set[str] = set(file_imap.keys())
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            available.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            available.add(node.targets[0].id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            available.add(node.target.id)

    # 이 파일에서 실제로 사용 가능한 alias만 대상으로 필터링
    file_compound_pairs = [(can, alias) for can, alias in compound_pairs if alias in available]
    if not file_compound_pairs:
        return 0

    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for ann in ann_nodes:
        try:
            ann_str = ast.unparse(ann)
        except Exception:
            continue

        # 전체 annotation이 역맵에 있으면 _postprocess_file이 처리 → skip
        canonical = _normalize(ann_str, file_imap)
        if canonical and canonical in reverse_alias_map:
            continue

        # canonical 형태에서 치환 (str | None vs Union[None, str] 포맷 차이 해결)
        work = canonical if canonical else ann_str
        new_work = work
        for can, alias in file_compound_pairs:
            if can not in new_work:
                continue
            new_work = re.sub(
                rf'(?<![.\w]){re.escape(can)}(?![.\w])',
                alias,
                new_work,
            )

        # raw ann_str에서도 시도 (canonical 변환 전 포맷이 이미 맞는 경우)
        if new_work == work:
            new_str = ann_str
            for can, alias in file_compound_pairs:
                if can not in new_str:
                    continue
                new_str = re.sub(
                    rf'(?<![.\w]){re.escape(can)}(?![.\w])',
                    alias,
                    new_str,
                )
            if new_str == ann_str:
                continue
        else:
            new_str = new_work

        if new_str == ann_str:
            continue

        span = _node_span(offsets, ann)
        if span is None or span in seen_spans:
            continue

        start, end = span
        # source span이 unparse 결과와 다를 수 있음 (포맷 차이) — 교체는 span 기준
        seen_spans.add(span)
        replacements.append((start, end, new_str))

    if not replacements or dry_run:
        return len(replacements)

    replacements.sort(key=lambda r: r[0], reverse=True)
    src_chars = list(src)
    for start, end, new_str in replacements:
        src_chars[start:end] = list(new_str)
    pred_file.write_text("".join(src_chars), encoding="utf-8")
    return len(replacements)


def _make_line_offsets(src: str) -> list[int]:
    """각 줄의 시작 byte offset 리스트."""
    offsets = [0]
    for line in src.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_span(offsets: list[int], node: ast.AST) -> tuple[int, int] | None:
    """AST node → (start, end) byte offset. 실패 시 None."""
    try:
        start = offsets[node.lineno - 1] + node.col_offset
        end   = offsets[node.end_lineno - 1] + node.end_col_offset
        return start, end
    except (AttributeError, IndexError):
        return None


def _collect_annotation_nodes(tree: ast.Module) -> list[ast.expr]:
    """파일 내 모든 type annotation AST 노드 수집."""
    anns: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = (
                node.args.args
                + node.args.posonlyargs
                + node.args.kwonlyargs
            )
            for arg in all_args:
                if arg.annotation:
                    anns.append(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation:
                anns.append(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation:
                anns.append(node.args.kwarg.annotation)
            if node.returns:
                anns.append(node.returns)
        elif isinstance(node, ast.AnnAssign) and node.annotation:
            anns.append(node.annotation)
    return anns


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _class_fqn_param_suffixes(fqn: str) -> set[str]:
    pieces = [p for p in fqn.split(".") if p]
    snake = [_camel_to_snake(p) for p in pieces]
    return {"_".join(snake[i:]) for i in range(len(snake))}


def _class_fqn_matches_param(fqn: str, param_name: str) -> bool:
    # Require a compound name such as table_column.  A bare name like column is
    # too weak for a postprocess rewrite.
    return "_" in param_name and param_name in _class_fqn_param_suffixes(fqn)


def _module_file_has_class(module_fqn: str, class_name: str, from_dir: Path) -> bool:
    src_file = _find_module_file(module_fqn, from_dir)
    if src_file is None:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src_file.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return False
    return any(isinstance(node, ast.ClassDef) and node.name == class_name for node in tree.body)


def _imported_class_name_for_param(
    param_name: str,
    file_imap: dict[str, str],
    from_dir: Path,
) -> str | None:
    matches: dict[str, str] = {}
    for local_name, fqn in file_imap.items():
        if "." not in fqn:
            continue
        module_fqn, _, class_name = fqn.rpartition(".")
        if not class_name or not class_name[:1].isupper():
            continue
        if not _class_fqn_matches_param(fqn, param_name):
            continue
        if not _module_file_has_class(module_fqn, class_name, from_dir):
            continue
        matches[local_name] = fqn
    return next(iter(matches)) if len(set(matches.values())) == 1 else None


def _is_none_expr(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_any_name(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "Any"
    if isinstance(node, ast.Attribute):
        return node.attr == "Any"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value in {"Any", "typing.Any"}
    return False


def _any_annotation_none_flag(node: ast.expr) -> bool | None:
    """Return whether an annotation is Any-like and includes None.

    Returns:
      False for Any / typing.Any
      True  for Any | None / Optional[Any] / Union[Any, None]
      None  for non-Any-like annotations
    """
    if _is_any_name(node):
        return False
    parts = _extract_union_parts(node)
    if parts:
        has_any = any(_is_any_name(p) for p in parts)
        has_none = any(_is_none_expr(p) for p in parts)
        if has_any and all(_is_any_name(p) or _is_none_expr(p) for p in parts):
            return has_none
    if isinstance(node, ast.Subscript):
        value = node.value
        name = ""
        if isinstance(value, ast.Name):
            name = value.id
        elif isinstance(value, ast.Attribute):
            name = value.attr
        if name == "Optional" and _is_any_name(node.slice):
            return True
    return None



def _is_default_placeholder_name(raw: str) -> bool:
    base = raw.strip().strip("'").strip('"')
    if "[" in base:
        base = base.split("[", 1)[0].strip()
    return (
        base == "DefaultPlaceholder"
        or base.endswith(".DefaultPlaceholder")
        or base == "Default"
        or base.endswith(".Default")
    )


def _default_placeholder_guarded_params(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    guarded: set[str] = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "isinstance":
            continue
        if len(node.args) < 2 or not isinstance(node.args[0], ast.Name):
            continue
        parts = _extract_union_parts(node.args[1]) or [node.args[1]]
        for part in parts:
            try:
                raw = ast.unparse(part)
            except Exception:
                continue
            if _is_default_placeholder_name(raw):
                guarded.add(node.args[0].id)
                break
    return guarded


def _strip_default_placeholder_annotation(ann: ast.expr) -> str | None:
    parts = _extract_union_parts(ann)
    if not parts or len(parts) < 2:
        return None
    kept: list[str] = []
    removed = False
    for part in parts:
        try:
            raw = ast.unparse(part)
        except Exception:
            return None
        if _is_default_placeholder_name(raw):
            removed = True
        else:
            kept.append(raw)
    if not removed or not kept:
        return None
    return " | ".join(dict.fromkeys(kept))


def _callable_annotation_from_function(func: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    arg_types: list[str] = []
    for arg in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs):
        if arg.arg in {"self", "cls"}:
            continue
        if arg.annotation is None:
            return None
        arg_types.append(ast.unparse(arg.annotation))
    if func.args.vararg is not None or func.args.kwarg is not None:
        return None
    if func.returns is None:
        return None
    return f"Callable[[{', '.join(arg_types)}], {ast.unparse(func.returns)}]"


def _build_callable_signature_map(pred_root: Path) -> dict[str, str]:
    raw: dict[str, set[str]] = {}

    def add(key: str, value: str) -> None:
        if key:
            raw.setdefault(key, set()).add(value)

    for py_file in _py_files(pred_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue
        module_name = _module_name_for_py_file(pred_root, py_file)

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.scope: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                for stmt in node.body:
                    self.visit(stmt)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle(node)

            def _handle(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                ann = _callable_annotation_from_function(node)
                if ann is None:
                    return
                qname = ".".join([*self.scope, node.name])
                add(qname, ann)
                add(node.name, ann)
                if module_name:
                    add(f"{module_name}.{qname}", ann)
                    if module_name.startswith("src."):
                        add(f"{module_name.split('.', 1)[1]}.{qname}", ann)

        _Visitor().visit(tree)

    return {key: next(iter(values)) for key, values in raw.items() if len(values) == 1}


def _build_callable_param_annotation_map(pred_root: Path) -> dict[str, dict[str, str]]:
    raw: dict[str, dict[str, set[str]]] = {}

    def add(key: str, params: dict[str, str]) -> None:
        if not key:
            return
        bucket = raw.setdefault(key, {})
        for param, ann in params.items():
            bucket.setdefault(param, set()).add(ann)

    for py_file in _py_files(pred_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue
        module_name = _module_name_for_py_file(pred_root, py_file)

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.scope: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                for stmt in node.body:
                    self.visit(stmt)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle(node)

            def _handle(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                params: dict[str, str] = {}
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    if arg.arg in {"self", "cls"} or arg.annotation is None:
                        continue
                    params[arg.arg] = ast.unparse(arg.annotation)
                if not params:
                    return
                qname = ".".join([*self.scope, node.name])
                add(qname, params)
                add(node.name, params)
                if module_name:
                    add(f"{module_name}.{qname}", params)
                    if module_name.startswith("src."):
                        add(f"{module_name.split('.', 1)[1]}.{qname}", params)

        _Visitor().visit(tree)

    return {
        key: {param: next(iter(values)) for param, values in params.items() if len(values) == 1}
        for key, params in raw.items()
    }


def _resolve_expr_name(raw: str, imap: dict[str, str]) -> str:
    parts = raw.split(".")
    if not parts:
        return raw
    first = parts[0]
    resolved_first = imap.get(first)
    if resolved_first:
        return ".".join([resolved_first, *parts[1:]])
    return raw


def _build_self_attr_type_map(pred_root: Path) -> dict[str, str]:
    raw: dict[str, set[str]] = {}

    def add(key: str, value: str) -> None:
        raw.setdefault(key, set()).add(value)

    for py_file in _py_files(pred_root):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=str(py_file))
        except Exception:
            continue
        imap = build_import_map(tree)
        module_name = _module_name_for_py_file(pred_root, py_file)

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.scope: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                for stmt in node.body:
                    self.visit(stmt)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.generic_visit(node)

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Assign(self, node: ast.Assign) -> None:
                self._handle_targets(node.targets, node.value)
                self.generic_visit(node)

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                self._handle_targets([node.target], node.value, node.annotation)
                self.generic_visit(node)

            def _handle_targets(
                self,
                targets: list[ast.expr],
                value: ast.expr | None,
                annotation: ast.expr | None = None,
            ) -> None:
                if not self.scope:
                    return
                attr_names = []
                for target in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        attr_names.append(target.attr)
                if not attr_names:
                    return
                type_name = None
                if annotation is not None:
                    type_name = ast.unparse(annotation)
                elif isinstance(value, ast.Call):
                    type_name = _ast_attr_chain(value.func)
                if not type_name:
                    return
                resolved = _resolve_expr_name(type_name, imap)
                simple = resolved.rsplit(".", 1)[-1]
                cls = self.scope[-1]
                for attr in attr_names:
                    add(f"{cls}.{attr}", resolved)
                    add(f"{cls}.{attr}", simple)
                    if module_name:
                        add(f"{module_name}.{cls}.{attr}", resolved)
                        add(f"{module_name}.{cls}.{attr}", simple)

        _Visitor().visit(tree)

    return {key: sorted(values, key=len, reverse=True)[0] for key, values in raw.items()}


def _ast_attr_chain(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _ast_attr_chain(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _is_non_none_default_wrapper(default: ast.expr | None) -> bool:
    if not isinstance(default, ast.Call):
        return False
    callee = _ast_attr_chain(default.func)
    if callee is None or callee.rsplit(".", 1)[-1] != "Default":
        return False
    if len(default.args) != 1 or default.keywords:
        return False
    return not _is_none_expr(default.args[0])


def _strip_none_from_union_annotation(ann: ast.expr) -> str | None:
    parts = _extract_union_parts(ann)
    if not parts or len(parts) < 2:
        return None
    kept: list[str] = []
    removed = False
    for part in parts:
        if _is_none_expr(part):
            removed = True
        else:
            kept.append(ast.unparse(part))
    if not removed or not kept:
        return None
    return " | ".join(dict.fromkeys(kept))


def _resolve_default_wrapped_callable_annotation(
    default: ast.expr | None,
    file_imap: dict[str, str],
    callable_signatures: dict[str, str],
) -> str | None:
    if not isinstance(default, ast.Call):
        return None
    callee = _ast_attr_chain(default.func)
    if callee is None or callee.rsplit(".", 1)[-1] != "Default":
        return None
    if len(default.args) != 1 or default.keywords:
        return None
    target = _ast_attr_chain(default.args[0])
    if target is None:
        return None
    candidates = [target]
    first, *rest = target.split(".")
    resolved_first = file_imap.get(first)
    if resolved_first:
        candidates.append(".".join([resolved_first, *rest]) if rest else resolved_first)
    candidates.append(target.rsplit(".", 1)[-1])
    for candidate in candidates:
        ann = callable_signatures.get(candidate)
        if ann is not None:
            return ann
    return None


def _explicit_none_checked_params(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    checked: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            ops = node.ops
            for left, op, right in zip(operands, ops, operands[1:]):
                if isinstance(op, (ast.Is, ast.IsNot)):
                    if _is_none_expr(right) and isinstance(left, ast.Name):
                        checked.add(left.id)
                    if _is_none_expr(left) and isinstance(right, ast.Name):
                        checked.add(right.id)
        elif isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "isinstance"):
                continue
            if len(node.args) < 2 or not isinstance(node.args[0], ast.Name):
                continue
            if _is_none_expr(node.args[1]):
                checked.add(node.args[0].id)
    return checked


def _strip_none_from_annotation(ann: ast.expr) -> str | None:
    parts = _extract_union_parts(ann)
    if not parts or len(parts) < 2:
        return None
    kept: list[str] = []
    removed = False
    for part in parts:
        if _is_none_expr(part):
            removed = True
        else:
            kept.append(ast.unparse(part))
    if not removed or not kept:
        return None
    return " | ".join(dict.fromkeys(kept))


def _is_default_none_wrapper(default: ast.expr | None) -> bool:
    if not isinstance(default, ast.Call):
        return False
    callee = _ast_attr_chain(default.func)
    if callee is None or callee.rsplit(".", 1)[-1] != "Default":
        return False
    if len(default.args) != 1 or default.keywords:
        return False
    return _is_none_expr(default.args[0])


def _is_ellipsis_expr(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def _is_call_with_none_default_arg(default: ast.expr | None) -> bool:
    return isinstance(default, ast.Call) and bool(default.args) and _is_none_expr(default.args[0])


def _is_non_none_default_expr(default: ast.expr | None) -> bool:
    if default is None:
        return False
    if _is_none_expr(default) or _is_ellipsis_expr(default):
        return False
    if _is_default_none_wrapper(default) or _is_call_with_none_default_arg(default):
        return False
    return True


def _annotation_contains_none(raw: str) -> bool:
    try:
        expr = ast.parse(raw, mode="eval").body
    except SyntaxError:
        return "None" in raw
    parts = _extract_union_parts(expr)
    if parts:
        return any(_is_none_expr(part) for part in parts)
    if isinstance(expr, ast.Subscript):
        value = expr.value
        name = value.id if isinstance(value, ast.Name) else value.attr if isinstance(value, ast.Attribute) else ""
        return name == "Optional"
    return _is_none_expr(expr)


def _call_callee_candidates(
    call: ast.Call,
    current_class: str | None,
    file_imap: dict[str, str],
    self_attr_types: dict[str, str],
) -> list[str]:
    raw = _ast_attr_chain(call.func)
    if raw is None:
        return []
    candidates: list[str] = []

    def add(candidate: str) -> None:
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    add(raw)
    add(_resolve_expr_name(raw, file_imap))

    parts = raw.split(".")
    if isinstance(call.func, ast.Name):
        add(parts[-1])
    elif current_class and len(parts) >= 3 and parts[0] == "self":
        attr_name = parts[1]
        method_name = parts[-1]
        receiver_type = self_attr_types.get(f"{current_class}.{attr_name}")
        if receiver_type:
            add(f"{receiver_type}.{method_name}")
            add(f"{receiver_type.rsplit('.', 1)[-1]}.{method_name}")

    return candidates


def _has_nonoptional_forwarding_evidence(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    arg_name: str,
    current_class: str | None,
    file_imap: dict[str, str],
    callable_param_annotations: dict[str, dict[str, str]],
    self_attr_types: dict[str, str],
) -> bool:
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        forwards_arg = False
        for keyword in node.keywords:
            if keyword.arg != arg_name:
                continue
            if isinstance(keyword.value, ast.Name) and keyword.value.id == arg_name:
                forwards_arg = True
                break
        if not forwards_arg:
            continue
        for candidate in _call_callee_candidates(node, current_class, file_imap, self_attr_types):
            params = callable_param_annotations.get(candidate)
            if not params or arg_name not in params:
                continue
            if not _annotation_contains_none(params[arg_name]):
                return True
    return False


def _apply_non_none_default_spurious_none_strip(
    pred_file: Path,
    callable_param_annotations: dict[str, dict[str, str]],
    self_attr_types: dict[str, str],
    dry_run: bool = False,
    details: list[tuple[int, str, str, str, str, str]] | None = None,
) -> int:
    """Remove None only when wrapper forwards the param to a non-Optional callee.

    Keeps Optional when the default is None / Default(None), when the function body
    explicitly checks the parameter against None, or when there is no concrete callee
    signature proving the forwarded keyword is non-Optional.
    """
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0
    file_imap = build_import_map(tree)
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    def handle_func(func: ast.FunctionDef | ast.AsyncFunctionDef, current_class: str | None) -> None:
        checked = _explicit_none_checked_params(func)

        positional_defaults: dict[str, ast.expr | None] = {}
        if func.args.defaults:
            positional = func.args.posonlyargs + func.args.args
            for arg, default in zip(positional[-len(func.args.defaults):], func.args.defaults):
                positional_defaults[arg.arg] = default
        kw_defaults = {
            arg.arg: default
            for arg, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
        }

        all_args = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
        for arg in all_args:
            if arg.annotation is None or arg.arg in checked:
                continue
            default = positional_defaults.get(arg.arg, kw_defaults.get(arg.arg))
            if not _is_non_none_default_expr(default):
                continue
            new_ann = _strip_none_from_annotation(arg.annotation)
            if new_ann is None or new_ann == ast.unparse(arg.annotation):
                continue
            if not _has_nonoptional_forwarding_evidence(
                func,
                arg.arg,
                current_class,
                file_imap,
                callable_param_annotations,
                self_attr_types,
            ):
                continue
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            if details is not None:
                details.append((
                    getattr(arg, "lineno", getattr(func, "lineno", 0)),
                    func.name,
                    arg.arg,
                    ast.unparse(arg.annotation),
                    ast.unparse(default),
                    new_ann,
                ))
            replacements.append((start, end, new_ann))

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            for stmt in node.body:
                self.visit(stmt)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            handle_func(node, self.scope[-1] if self.scope else None)
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.visit(stmt)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            handle_func(node, self.scope[-1] if self.scope else None)
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.visit(stmt)

    _Visitor().visit(tree)

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)


def _name_based_spurious_none_target_params(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = [
        arg.arg
        for arg in (func.args.posonlyargs + func.args.args + func.args.kwonlyargs)
        if arg.arg not in {"self", "cls"}
    ]
    if func.name.startswith("parse_"):
        suffix = func.name[len("parse_"):]
        return {suffix} if suffix in args else set()
    if func.name == "decompress" and len(args) == 1:
        return {args[0]}
    return set()


def _apply_name_based_spurious_none_strip(pred_file: Path, dry_run: bool = False) -> int:
    """Remove weak Optional from parse_* target params and simple decompress inputs."""
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        target_params = _name_based_spurious_none_target_params(func)
        if not target_params:
            continue
        none_defaults = {
            arg.arg
            for arg, default in zip(
                func.args.args[-len(func.args.defaults):] if func.args.defaults else [],
                func.args.defaults,
            )
            if _is_none_expr(default)
        }
        none_defaults.update(
            arg.arg for arg, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
            if _is_none_expr(default)
        )
        checked = _explicit_none_checked_params(func)
        guarded = none_defaults | checked
        all_args = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
        for arg in all_args:
            if arg.annotation is None or arg.arg not in target_params or arg.arg in guarded:
                continue
            new_ann = _strip_none_from_annotation(arg.annotation)
            if new_ann is None:
                continue
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)


def _default_wrapped_class_name(default: ast.expr | None) -> str | None:
    if not isinstance(default, ast.Call):
        return None
    callee = _ast_attr_chain(default.func)
    if callee is None or callee.rsplit(".", 1)[-1] != "Default":
        return None
    if len(default.args) != 1 or default.keywords:
        return None
    return _ast_attr_chain(default.args[0])


def _default_class_annotation_name(ann: ast.expr) -> str | None:
    if isinstance(ann, (ast.Name, ast.Attribute)):
        return _ast_attr_chain(ann)
    if not isinstance(ann, ast.Subscript):
        return None
    base = _ast_attr_chain(ann.value)
    if base is None or base.rsplit(".", 1)[-1] != "Default":
        return None
    slc = ann.slice
    if isinstance(slc, ast.Tuple) or _extract_union_parts(slc):
        return None
    return _ast_attr_chain(slc)


def _preferred_parent_for_default_class(class_name: str, hierarchy: dict[str, set[str]]) -> str | None:
    candidates: list[str] = []
    for key in (class_name, class_name.rsplit(".", 1)[-1]):
        for parent in hierarchy.get(key, set()):
            if parent not in candidates:
                candidates.append(parent)
    if not candidates:
        return None
    # Prefer the public/simple spelling when available in the file/imports. For
    # FastAPI's response_class parameters this produces type[Response].
    for candidate in candidates:
        if candidate == "Response":
            return candidate
    for candidate in candidates:
        if candidate.endswith(".Response"):
            return candidate.rsplit(".", 1)[-1]
    return candidates[0].rsplit(".", 1)[-1]


def _apply_default_class_parent_type_rewrite(
    pred_file: Path,
    hierarchy: dict[str, set[str]],
    dry_run: bool = False,
    details: list[tuple[int, str, str, str, str, str]] | None = None,
) -> int:
    """Rewrite overly concrete Default(SubClass) annotations to type[Parent]."""
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        positional_defaults: dict[str, ast.expr | None] = {}
        if func.args.defaults:
            positional = func.args.posonlyargs + func.args.args
            for param, default in zip(positional[-len(func.args.defaults):], func.args.defaults):
                positional_defaults[param.arg] = default
        kw_defaults = {
            param.arg: default
            for param, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
        }
        for arg in (func.args.posonlyargs + func.args.args + func.args.kwonlyargs):
            if arg.annotation is None:
                continue
            default = positional_defaults.get(arg.arg, kw_defaults.get(arg.arg))
            default_class = _default_wrapped_class_name(default)
            if default_class is None:
                continue
            ann_class = _default_class_annotation_name(arg.annotation)
            if ann_class is None:
                continue
            if ann_class.rsplit(".", 1)[-1] != default_class.rsplit(".", 1)[-1]:
                continue
            parent = _preferred_parent_for_default_class(default_class, hierarchy)
            if parent is None or parent.rsplit(".", 1)[-1] == ann_class.rsplit(".", 1)[-1]:
                continue
            new_ann = f"type[{parent.rsplit('.', 1)[-1]}]"
            if new_ann == ast.unparse(arg.annotation):
                continue
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            if details is not None:
                details.append((
                    getattr(arg, "lineno", getattr(func, "lineno", 0)),
                    func.name,
                    arg.arg,
                    ast.unparse(arg.annotation),
                    ast.unparse(default),
                    new_ann,
                ))
            replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)



def _is_default_subscript(node: ast.expr) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    base = _ast_attr_chain(node.value)
    return base is not None and base.rsplit(".", 1)[-1] == "Default"


def _unwrap_default_subscript_annotation(ann: ast.expr) -> str | None:
    if not _is_default_subscript(ann):
        return None
    slc = ann.slice
    if isinstance(slc, ast.Tuple):
        return None
    return ast.unparse(slc)


def _apply_default_generic_unwrap(
    pred_file: Path,
    hierarchy: dict[str, set[str]] | None = None,
    dry_run: bool = False,
    details: list[tuple[int, str, str, str, str, str]] | None = None,
) -> int:
    """Unwrap top-level Default[T] annotations to T.

    Default is a runtime sentinel wrapper, not a stable user-facing parameter type.
    The class-object special case, e.g. Default[JSONResponse] + Default(JSONResponse),
    is handled by _apply_default_class_parent_type_rewrite before this pass.
    """
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()
    hierarchy = hierarchy or {}

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        positional_defaults: dict[str, ast.expr | None] = {}
        if func.args.defaults:
            positional = func.args.posonlyargs + func.args.args
            for param, default in zip(positional[-len(func.args.defaults):], func.args.defaults):
                positional_defaults[param.arg] = default
        kw_defaults = {
            param.arg: default
            for param, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
        }
        all_args = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
        if func.args.vararg is not None:
            all_args.append(func.args.vararg)
        if func.args.kwarg is not None:
            all_args.append(func.args.kwarg)
        for arg in all_args:
            if arg.annotation is None:
                continue
            new_ann = _unwrap_default_subscript_annotation(arg.annotation)
            if new_ann is None or new_ann == ast.unparse(arg.annotation):
                continue
            if new_ann.strip() == "None":
                continue
            default = positional_defaults.get(arg.arg, kw_defaults.get(arg.arg))
            default_class = _default_wrapped_class_name(default)
            if default_class is not None:
                ann_class = _default_class_annotation_name(arg.annotation)
                parent = _preferred_parent_for_default_class(default_class, hierarchy)
                if ann_class is not None and ann_class.rsplit(".", 1)[-1] == default_class.rsplit(".", 1)[-1] and parent is not None:
                    # Let the more specific Default(SubClass) -> type[Parent] rule own this case.
                    continue
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            if details is not None:
                details.append((
                    getattr(arg, "lineno", getattr(func, "lineno", 0)),
                    func.name,
                    arg.arg,
                    ast.unparse(arg.annotation),
                    ast.unparse(default) if default is not None else "<no default>",
                    new_ann,
                ))
            replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)



def _apply_default_placeholder_strip(
    pred_file: Path,
    callable_signatures: dict[str, str] | None = None,
    dry_run: bool = False,
) -> int:
    """Remove DefaultPlaceholder from parameter annotations unless body checks it.

    Sentinel types such as fastapi.datastructures.DefaultPlaceholder and
    typer.models.DefaultPlaceholder are runtime implementation details. Keep
    them only for parameters that branch on isinstance(param, DefaultPlaceholder).
    """
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0
    offsets = _make_line_offsets(src)
    file_imap = build_import_map(tree)
    callable_signatures = callable_signatures or {}
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        guarded = _default_placeholder_guarded_params(func)
        all_args = (
            func.args.posonlyargs
            + func.args.args
            + func.args.kwonlyargs
        )
        if func.args.vararg is not None:
            all_args.append(func.args.vararg)
        if func.args.kwarg is not None:
            all_args.append(func.args.kwarg)
        positional_defaults: dict[str, ast.expr | None] = {}
        if func.args.defaults:
            positional = func.args.posonlyargs + func.args.args
            for param, default in zip(positional[-len(func.args.defaults):], func.args.defaults):
                positional_defaults[param.arg] = default
        kw_defaults = {
            param.arg: default
            for param, default in zip(func.args.kwonlyargs, func.args.kw_defaults)
        }
        for arg in all_args:
            if arg.annotation is None or arg.arg in guarded:
                continue
            default = positional_defaults.get(arg.arg, kw_defaults.get(arg.arg))
            new_ann = _resolve_default_wrapped_callable_annotation(
                default, file_imap, callable_signatures
            )
            if new_ann is None:
                new_ann = _strip_default_placeholder_annotation(arg.annotation)
            if new_ann is None and _is_non_none_default_wrapper(default):
                new_ann = _strip_none_from_union_annotation(arg.annotation)
            if new_ann is None or new_ann == ast.unparse(arg.annotation):
                continue
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)


def _apply_any_param_name_class_rewrite(pred_file: Path, dry_run: bool = False) -> int:
    """Rewrite Any-like parameter annotations using imported class FQN suffixes.

    Example: from rich.table import Column; table_column: Any | None = None
             -> table_column: Column | None = None
    """
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    file_imap = build_import_map(tree)
    offsets = _make_line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        all_args = (
            node.args.posonlyargs
            + node.args.args
            + node.args.kwonlyargs
        )
        positional_defaults: dict[str, ast.expr | None] = {}
        if node.args.defaults:
            positional = node.args.posonlyargs + node.args.args
            for arg, default in zip(positional[-len(node.args.defaults):], node.args.defaults):
                positional_defaults[arg.arg] = default
        kw_defaults = {
            arg.arg: default
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
        }
        for arg in all_args:
            if arg.annotation is None:
                continue
            none_flag = _any_annotation_none_flag(arg.annotation)
            if none_flag is None:
                continue
            class_name = _imported_class_name_for_param(arg.arg, file_imap, pred_file.parent)
            if class_name is None:
                continue
            default = positional_defaults.get(arg.arg, kw_defaults.get(arg.arg))
            include_none = none_flag or _is_none_expr(default)
            new_ann = f"{class_name} | None" if include_none else class_name
            span = _node_span(offsets, arg.annotation)
            if span is None or span in seen_spans:
                continue
            start, end = span
            if src[start:end].strip().replace('"', "'") != ast.unparse(arg.annotation).strip().replace('"', "'"):
                continue
            seen_spans.add(span)
            replacements.append((start, end, new_ann))

    if not replacements or dry_run:
        return len(replacements)
    chars = list(src)
    for start, end, new_ann in sorted(replacements, reverse=True):
        chars[start:end] = list(new_ann)
    pred_file.write_text("".join(chars), encoding="utf-8")
    return len(replacements)


def _postprocess_file(
    pred_file: Path,
    reverse_alias_map: dict[str, str],
    generic_templates: list[dict] | None = None,
    dry_run: bool = False,
) -> int:
    """예측 파일의 annotation을 alias form으로 교체. 교체 수 반환."""
    src = pred_file.read_text(encoding="utf-8", errors="ignore")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, filename=str(pred_file))
    except SyntaxError:
        return 0

    file_imap = build_import_map(tree)

    # _build_reverse_alias_map과 동일하게 로컬 클래스를 stem.Name으로 추가.
    # 예) blueprints.py의 BlueprintSetupState → 'blueprints.BlueprintSetupState'
    # reverse_alias_map 키와 normalize 결과를 일치시키기 위함.
    stem = pred_file.stem
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name not in file_imap:
                file_imap[node.name] = f"{stem}.{node.name}"

    # 이 파일에서 사용 가능한 이름들 (import + local def + local type aliases)
    available: set[str] = set(file_imap.keys())
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            available.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            available.add(node.targets[0].id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            available.add(node.target.id)

    offsets = _make_line_offsets(src)
    ann_nodes = _collect_annotation_nodes(tree)

    # (start, end, alias_name) 교체 목록 수집
    replacements: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()

    for ann in ann_nodes:
        try:
            ann_str = ast.unparse(ann)
        except Exception:
            continue

        canonical = _normalize(ann_str, file_imap)
        if not canonical:
            continue

        alias_name = reverse_alias_map.get(canonical)
        if alias_name and alias_name in available:
            replacement = alias_name
        else:
            replacement = None
            ok_err_result = _union_ok_err_to_result(ann_str, file_imap, available)
            if ok_err_result:
                ok_err_canonical = _normalize(ok_err_result, file_imap)
                ok_err_alias = reverse_alias_map.get(ok_err_canonical or "")
                if ok_err_alias and ok_err_alias in available:
                    replacement = ok_err_alias
                elif generic_templates:
                    replaced = _apply_generic_alias_to_type(ok_err_result, generic_templates, file_imap, available)
                    if replaced != ok_err_result:
                        replaced_can = _normalize(replaced, file_imap)
                        replaced_alias = reverse_alias_map.get(replaced_can or "")
                        replacement = replaced_alias if replaced_alias and replaced_alias in available else replaced
            if replacement is None and generic_templates:
                # simple map miss → generic alias 구조 매칭 시도
                # 예) Result[Line, CannotTransform] → TResult[Line]
                replaced = _apply_generic_alias_to_type(ann_str, generic_templates, file_imap, available)
                replacement = replaced if replaced != ann_str else None

        if not replacement:
            replacement = _patches_t_like_alias(ann_str, file_imap, available)
        if not replacement:
            continue

        # 이미 alias 형태인 경우 건너뜀
        if ann_str.strip() == replacement:
            continue

        span = _node_span(offsets, ann)
        if span is None or span in seen_spans:
            continue

        # 실제 소스 구간이 annotation과 일치하는지 검증
        # 따옴표 스타일 차이 무시 (LLM은 "X", ast.unparse는 'X' 사용)
        start, end = span
        if src[start:end].strip().replace('"', "'") != ann_str.strip().replace('"', "'"):
            continue

        seen_spans.add(span)
        replacements.append((start, end, replacement))

    if not replacements:
        return 0

    if not dry_run:
        # end→start 순 적용으로 offset 유지
        replacements.sort(key=lambda r: r[0], reverse=True)
        src_chars = list(src)
        for start, end, alias in replacements:
            src_chars[start:end] = list(alias)
        pred_file.write_text("".join(src_chars), encoding="utf-8")

    return len(replacements)


# ---------------------------------------------------------------------------
# 프로젝트 단위
# ---------------------------------------------------------------------------

def postprocess_project(
    project: str,
    pred_root: Path,
    dry_run: bool = False,
    verbose: bool = False,
    evidence_root: Path | None = None,
) -> dict:
    gt_root       = DATA_ROOT / project / "original_repo"
    proj_pred_root = pred_root / project

    if not gt_root.exists():
        return {"project": project, "skipped": True, "reason": "no gt_root"}
    if not proj_pred_root.exists():
        return {"project": project, "skipped": True, "reason": "no pred_root"}

    reverse_alias_map = _build_reverse_alias_map(gt_root)
    generic_templates = _build_generic_alias_templates(gt_root)
    hierarchy         = _build_class_hierarchy(gt_root)
    alias_expansion   = _build_alias_expansion_map(reverse_alias_map)
    reexport_map      = _build_reexport_simplification_map(gt_root)
    # The no-feedback ablation normalizes existing output annotations against
    # initial evidence, never another function's newly generated LLM types.
    evidence_source = evidence_root if evidence_root is not None else proj_pred_root
    callable_signatures = _build_callable_signature_map(evidence_source)
    callable_param_annotations = _build_callable_param_annotation_map(evidence_source)
    self_attr_types = _build_self_attr_type_map(evidence_source)

    total_alias    = 0
    total_union    = 0
    total_reexport = 0
    total_base_exc = 0
    total_inner    = 0
    total_any_name = 0
    total_default_placeholder = 0
    total_default_class_parent = 0
    total_default_unwrap = 0
    total_non_none_default_none = 0
    total_name_none = 0
    for pred_file in _py_files(proj_pred_root):
        # pass 1: alias 교체 (str | Text → TextType, Result[X, CannotTransform] → TResult[X])
        n_alias = _postprocess_file(
            pred_file, reverse_alias_map,
            generic_templates=generic_templates or None,
            dry_run=dry_run,
        ) if (reverse_alias_map or generic_templates) else 0
        # pass 2: union 단순화 (int | bool → int, SubClass | Base → Base, alias absorption)
        n_union = _apply_union_simplification(
            pred_file, dry_run=dry_run, hierarchy=hierarchy, alias_expansion=alias_expansion
        )
        # pass 3: re-export 경로 단축 (typer.main.Typer → typer.Typer)
        n_reexport = _apply_reexport_simplification(pred_file, reexport_map, dry_run=dry_run) \
                     if reexport_map else 0
        # pass 4: Exception 자손 클래스 파라미터에서 BaseException → Exception
        n_base_exc = _apply_base_exception_coercion(pred_file, dry_run=dry_run)
        # pass 5: annotation 내부 sub-expression에서 canonical → alias 교체
        #         (전체 annotation 일치는 pass 1에서 처리, 내부 부분 일치만 대상)
        n_inner = _apply_inner_alias_substitution(
            pred_file, reverse_alias_map, dry_run=dry_run
        ) if reverse_alias_map else 0
        # pass 6: Any-like parameter annotation + imported class path suffix
        #         e.g. table_column: Any | None + rich.table.Column → Column | None
        n_any_name = _apply_any_param_name_class_rewrite(pred_file, dry_run=dry_run)
        # pass 7: strip DefaultPlaceholder sentinels unless body checks them
        n_default_placeholder = _apply_default_placeholder_strip(
            pred_file, callable_signatures=callable_signatures, dry_run=dry_run
        )
        # pass 8: Default(SubClass) means a class object; widen concrete class to type[Parent]
        default_class_parent_details: list[tuple[int, str, str, str, str, str]] = []
        n_default_class_parent = _apply_default_class_parent_type_rewrite(
            pred_file,
            hierarchy=hierarchy,
            dry_run=dry_run,
            details=default_class_parent_details if verbose else None,
        )
        # pass 9: unwrap remaining top-level Default[T] annotations to T
        default_unwrap_details: list[tuple[int, str, str, str, str, str]] = []
        n_default_unwrap = _apply_default_generic_unwrap(
            pred_file,
            hierarchy=hierarchy,
            dry_run=dry_run,
            details=default_unwrap_details if verbose else None,
        )
        # pass 10: strip None from params with non-None defaults unless body checks None
        non_none_default_details: list[tuple[int, str, str, str, str, str]] = []
        n_non_none_default_none = _apply_non_none_default_spurious_none_strip(
            pred_file,
            callable_param_annotations=callable_param_annotations,
            self_attr_types=self_attr_types,
            dry_run=dry_run,
            details=non_none_default_details if verbose else None,
        )
        # pass 11: strip weak None from parse_* target params / simple decompress inputs
        n_name_none = _apply_name_based_spurious_none_strip(pred_file, dry_run=dry_run)

        if verbose and (n_alias or n_union or n_reexport or n_base_exc or n_inner or n_any_name or n_default_placeholder or n_default_class_parent or n_default_unwrap or n_non_none_default_none or n_name_none):
            rel = pred_file.relative_to(proj_pred_root)
            parts = []
            if n_alias:    parts.append(f"alias×{n_alias}")
            if n_union:    parts.append(f"union×{n_union}")
            if n_reexport: parts.append(f"reexport×{n_reexport}")
            if n_base_exc: parts.append(f"base_exc×{n_base_exc}")
            if n_inner:    parts.append(f"inner×{n_inner}")
            if n_any_name: parts.append(f"any_name×{n_any_name}")
            if n_default_placeholder: parts.append(f"default_placeholder×{n_default_placeholder}")
            if n_default_class_parent: parts.append(f"default_class_parent×{n_default_class_parent}")
            if n_default_unwrap: parts.append(f"default_unwrap×{n_default_unwrap}")
            if n_non_none_default_none: parts.append(f"non_none_default_none×{n_non_none_default_none}")
            if n_name_none: parts.append(f"name_none×{n_name_none}")
            print(f"    {rel}: {', '.join(parts)}")
            for lineno, func_name, param_name, old_ann, default_src, new_ann in default_class_parent_details:
                print(
                    f"      default_class_parent L{lineno} "
                    f"{func_name}::{param_name}: {old_ann} = {default_src} -> {new_ann}"
                )
            for lineno, func_name, param_name, old_ann, default_src, new_ann in default_unwrap_details:
                print(
                    f"      default_unwrap L{lineno} "
                    f"{func_name}::{param_name}: {old_ann} = {default_src} -> {new_ann}"
                )
            for lineno, func_name, param_name, old_ann, default_src, new_ann in non_none_default_details:
                print(
                    f"      non_none_default_none L{lineno} "
                    f"{func_name}::{param_name}: {old_ann} = {default_src} -> {new_ann}"
                )

        total_alias    += n_alias
        total_union    += n_union
        total_reexport += n_reexport
        total_base_exc += n_base_exc
        total_inner    += n_inner
        total_any_name += n_any_name
        total_default_placeholder += n_default_placeholder
        total_default_class_parent += n_default_class_parent
        total_default_unwrap += n_default_unwrap
        total_non_none_default_none += n_non_none_default_none
        total_name_none += n_name_none

    return {
        "project":              project,
        "skipped":              False,
        "alias_count":          len(reverse_alias_map),
        "alias_replacements":   total_alias,
        "union_replacements":   total_union,
        "reexport_replacements": total_reexport,
        "base_exc_replacements": total_base_exc,
        "inner_replacements":   total_inner,
        "any_name_replacements": total_any_name,
        "default_placeholder_replacements": total_default_placeholder,
        "default_class_parent_replacements": total_default_class_parent,
        "default_unwrap_replacements": total_default_unwrap,
        "non_none_default_none_replacements": total_non_none_default_none,
        "name_none_replacements": total_name_none,
        "replacements":         total_alias + total_union + total_reexport + total_base_exc + total_inner + total_any_name + total_default_placeholder + total_default_class_parent + total_default_unwrap + total_non_none_default_none + total_name_none,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="후처리: 예측 파일에서 expanded type form을 alias name으로 교체."
    )
    parser.add_argument("--pred-root", type=Path, required=True,
                        help="processed_typybench_* 디렉토리 경로")
    parser.add_argument("--project", action="append",
                        help="처리할 프로젝트 이름 (반복 가능, 미지정 시 split 전체)")
    parser.add_argument("--split", default="all",
                        choices=["all", "train", "dev", "test1", "test2"],
                        help="처리할 split (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="파일을 수정하지 않고 교체 수만 출력")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="파일별 교체 내용 출력")
    args = parser.parse_args()

    splits = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    if args.split == "all":
        all_projects = [p for ps in splits.values() for p in ps]
    else:
        all_projects = splits[args.split]

    projects = args.project if args.project else [
        p for p in all_projects if (args.pred_root / p).exists()
    ]

    mode = "[dry-run] " if args.dry_run else ""
    print(f"{mode}pred_root={args.pred_root}  projects={len(projects)}")

    total_replaced = 0
    for project in projects:
        result = postprocess_project(project, args.pred_root,
                                     dry_run=args.dry_run, verbose=args.verbose)
        if result.get("skipped"):
            print(f"  [skip] {project}: {result.get('reason', '')}")
        elif result["replacements"]:
            print(f"  [ok]   {project}: {result['replacements']} replacement(s)"
                  f"  ({result['alias_count']} alias(es) found)")
            total_replaced += result["replacements"]

    print(f"\ntotal replacements: {total_replaced}")


if __name__ == "__main__":
    main()
