"""
Standalone extraction of PythonType + parse_type_str from TypeT5.
Only depends on stdlib (ast, dataclasses).

Original: TypeT5/src/typet5/type_check.py
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field


@dataclass(unsafe_hash=True, order=True)
class PythonType:
    head: tuple[str, ...]
    args: tuple["PythonType", ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        h = ".".join(self.head)
        if h.startswith("<"):
            match h:
                case "<List>":
                    return f"[{', '.join(map(str, self.args))}]"
                case "<|>":
                    return " | ".join(map(str, self.args))
                case "<FuncCall>":
                    return "_FuncCall_"
                case "<Tuple>":
                    if len(self.args) == 1:
                        return f"({self.args[0]},)"
                    return f"({', '.join(map(str, self.args))})"
                case _:
                    raise ValueError(f"Unknown special head: {h!r}")
        if not self.args:
            return h
        return f"{h}[{', '.join(map(str, self.args))}]"

    def __repr__(self) -> str:
        return f"ty'{self}'"

    def head_name(self) -> str:
        return self.head[-1] if self.head else "<empty>"

    def is_any(self) -> bool:
        return self.head_name() == "Any"

    def is_none(self) -> bool:
        return self.head_name() == "None"

    def is_union(self) -> bool:
        return self.head_name() in ("Union", "<|>")

    def is_optional(self) -> bool:
        return self.head_name() == "Optional"

    def normalized(self) -> "PythonType":
        return _normalize(self)

    def all_names(self):
        yield self.head_name()
        for arg in self.args:
            yield from arg.all_names()

    @staticmethod
    def from_name(name: str) -> "PythonType":
        return PythonType((name,))

    @staticmethod
    def Any() -> "PythonType":
        return PythonType(("Any",))


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_NAME_MAP = {"list": "List", "tuple": "Tuple", "dict": "Dict", "set": "Set", "object": "Any"}


def _normalize_name(name: str) -> str:
    return _NAME_MAP.get(name, name)


def _normalize_head(head: tuple[str, ...]) -> tuple[str, ...]:
    if not head:
        return head
    normalized_last = _normalize_name(head[-1])
    if normalized_last == "Any" and head[:-1] in {("builtins",), ("typing",)}:
        return ("Any",)
    return (*head[:-1], normalized_last)


def _normalize(typ: PythonType) -> PythonType:
    n_args = tuple(_normalize(a) for a in typ.args)
    if typ.is_union() or typ.is_optional():
        arg_set: set[PythonType] = set()
        if typ.is_optional():
            arg_set.add(PythonType(("None",)))
            if not typ.args:
                arg_set.add(PythonType.Any())
        for arg in n_args:
            if arg.is_union():
                arg_set.update(arg.args)
            else:
                arg_set.add(arg)
        return PythonType(("Union",), tuple(sorted(arg_set)))
    if all(a.is_any() for a in n_args):
        n_args = ()
    return PythonType(_normalize_head(typ.head), n_args)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_type_str(typ_str: str) -> PythonType:
    """Parse a type annotation string into a PythonType."""
    tree = ast.parse(typ_str.strip(), mode="eval").body
    return _from_ast(tree)


def _from_literal_arg(tree: ast.expr) -> PythonType:
    match tree:
        case ast.Constant(value=str() as s):
            return PythonType((repr(s),))
        case ast.Constant(value=v):
            return PythonType((repr(v),))
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=v)):
            return PythonType((repr(-v),))
        case _:
            return _from_ast(tree)


def _from_ast(tree: ast.expr) -> PythonType:
    match tree:
        case ast.Name() | ast.Attribute():
            return PythonType(_qualified_name(tree))

        case ast.Constant(value=str() as s):
            # forward reference string
            return _from_ast(ast.parse(s, mode="eval").body)

        case ast.Constant(value=v) if v is None:
            return PythonType(("None",))

        case ast.Constant(value=v) if v is ...:
            return PythonType(("...",))

        case ast.Constant(value=v):
            return PythonType((str(v),))

        case ast.List(elts=elts):
            # appears inside Callable[[int, str], bool]
            return PythonType(("<List>",), tuple(_from_ast(e) for e in elts))

        case ast.Subscript(value=(ast.Attribute() | ast.Name()) as v, slice=sl):
            head = _qualified_name(v)
            if head[-1] == "Literal":
                match sl:
                    case ast.Tuple(elts=elts):
                        args = tuple(_from_literal_arg(e) for e in elts)
                    case _:
                        args = (_from_literal_arg(sl),)
                return PythonType(head, args)
            match sl:
                case ast.Tuple(elts=elts):
                    args = tuple(_from_ast(e) for e in elts)
                case _:
                    args = (_from_ast(sl),)
            return PythonType(head, args)

        case ast.BinOp(left=left, right=right, op=ast.BitOr()):
            # X | Y  (PEP 604)
            return PythonType(("<|>",), (_from_ast(left), _from_ast(right)))

        case ast.Call():
            return PythonType(("<FuncCall>",))

        case ast.Tuple(elts=elts):
            return PythonType(("<Tuple>",), tuple(_from_ast(e) for e in elts))

        case _:
            raise SyntaxError(
                f"Unsupported type expression: {ast.dump(tree)}"
            )


def _qualified_name(tree: ast.Name | ast.Attribute) -> tuple[str, ...]:
    segs: list[str] = []
    while isinstance(tree, ast.Attribute):
        segs.append(tree.attr)
        tree = tree.value  # type: ignore[assignment]
    assert isinstance(tree, ast.Name)
    segs.append(tree.id)
    return tuple(reversed(segs))
