"""
_is_complex_pyrefly_return 테스트.
"""
from pathlib import Path
import pytest
from run_type_inference import (
    _collapse_io_anystr_type,
    _collapse_none_bool_str_union_to_any,
    _is_complex_pyrefly_return as is_complex,
    simplify_redundant_union_annotations,
)
from type_inference_pipeline import _simplify_union


def test_io_anystr_collapse_handles_qualified_and_imported_names() -> None:
    assert _collapse_io_anystr_type("_io.BufferedReader | _io.TextIOWrapper") == "IO[AnyStr]"
    assert _collapse_io_anystr_type("BufferedReader | TextIOWrapper") == "IO[AnyStr]"
    assert _collapse_io_anystr_type("Union[BufferedReader, TextIOWrapper]") == "IO[AnyStr]"
    assert _collapse_io_anystr_type("BufferedReader | TextIOWrapper | None") == "IO[AnyStr] | None"
    assert _collapse_io_anystr_type("_Reader | TextIOWrapper[_Reader]") is None


def test_none_bool_str_union_collapses_to_any() -> None:
    assert _collapse_none_bool_str_union_to_any("Union[None, bool, str]") == "Any"
    assert _collapse_none_bool_str_union_to_any("None | bool | str") == "Any"
    assert _collapse_none_bool_str_union_to_any("typing.Union[str, None, bool]") == "Any"
    assert _collapse_none_bool_str_union_to_any("None | str") is None


def test_simplify_union_preserves_bool_int_pair() -> None:
    assert _simplify_union("bool | int") == "bool | int"
    assert _simplify_union("None | bool | int | Retry") == "None | bool | int | Retry"


def test_redundant_union_postprocess_collapses_none_bool_str_to_any(tmp_path: Path) -> None:
    f = tmp_path / "mod.py"
    f.write_text(
        "from typing import Union\n\n"
        "def f(x: Union[None, bool, str]) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    assert simplify_redundant_union_annotations(tmp_path) == 1
    src = f.read_text(encoding="utf-8")
    assert "from typing import Any" in src
    assert "x: Any" in src
    assert "Union[None, bool, str]" not in src


def test_redundant_union_postprocess_lifts_dict_and_mutable_mapping_subclass_to_mapping(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "urllib3"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_collections.py").write_text(
        "import typing\n\n"
        "class HTTPHeaderDict(typing.MutableMapping[str, str]):\n"
        "    pass\n",
        encoding="utf-8",
    )
    target = pkg / "connectionpool.py"
    target.write_text(
        "from __future__ import annotations\n"
        "from typing import Union\n"
        "from urllib3._collections import HTTPHeaderDict\n\n"
        "def f(headers: Union[dict[str, str], None, HTTPHeaderDict]) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    assert simplify_redundant_union_annotations(tmp_path) >= 1
    src = target.read_text(encoding="utf-8")
    assert "from typing import Mapping" in src
    assert "headers: Mapping[str, str] | None" in src
    assert "dict[str, str]" not in src
    assert "HTTPHeaderDict" not in src.split("def f", 1)[1]


# ── True (복잡 → 필터링해야 함) ─────────────────────────────────────────────

@pytest.mark.parametrize("type_str", [
    # PEP 646 variadic tuple
    "tuple[str, str, str, *tuple[str, ...], str, str]",
    "*tuple[str, ...]",
    "tuple[int, *tuple[str, ...]]",

    # Union of tuples (Union[] 형태)
    "Union[tuple, tuple[str, str]]",
    "Union[tuple, tuple[str]]",
    "Union[tuple[str], tuple[str, str]]",
    "typing.Union[tuple, tuple[str, str]]",

    # Union of tuples (| 형태)
    "tuple[str] | tuple[str, str]",
    "tuple | tuple[str]",

    # fixed tuple with 3+ direct elements
    "tuple[str, str, str]",

    # nested tuple (outer tuple의 직접 원소에 tuple)
    "tuple[tuple[str, ...], str]",
    "tuple[str, tuple[int, ...]]",
    "tuple[tuple[str], tuple[int]]",
    "tuple[tuple[str, str]]",
])
def test_complex(type_str) -> None:
    assert is_complex(type_str), f"expected complex: {type_str!r}"


# ── False (단순 → 그대로 사용해야 함) ────────────────────────────────────────

@pytest.mark.parametrize("type_str", [
    # 기본 tuple
    "tuple[str, ...]",
    "tuple[str, int]",
    "tuple[()]",
    "tuple",

    # 다른 컨테이너 안에 tuple
    "dict[str, tuple[str, ...]]",
    "list[tuple[str, int]]",
    "Sequence[tuple[str, ...]]",

    # Union이지만 tuple 멤버 1개 이하
    "Union[str, int]",
    "str | int | None",
    "tuple[str, ...] | None",    # Optional[tuple[str, ...]]
    "Union[tuple[str, ...], None]",

    # 일반 타입
    "str",
    "int",
    "None",
    "list[str]",
    "dict[str, int]",
    "Callable[..., None]",
])
def test_not_complex(type_str) -> None:
    assert not is_complex(type_str), f"expected NOT complex: {type_str!r}"


# ── _strip_speculative_none: nullable class attr ──────────────────────────────

import tempfile
import textwrap
from pathlib import Path
from run_type_inference import _strip_speculative_none, simplify_self_union_return_types, strip_overload_none_pollution, strip_stub_none_returns


def _make_tmp(src: str) -> Path:
    f = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
    f.write(textwrap.dedent(src).strip())
    f.close()
    return Path(f.name)


def test_nullable_dataclass_attr_preserved() -> None:
    path = _make_tmp("""
        from dataclasses import dataclass
        from typing import Union
        _TYPE_BODY = Union[bytes, str]

        @dataclass
        class EmscriptenRequest:
            body: _TYPE_BODY | None = None

            def set_body(self, body: _TYPE_BODY | None) -> None:
                self.body = body
    """)
    changed = _strip_speculative_none(path, "EmscriptenRequest.set_body")
    assert not changed
    assert "_TYPE_BODY | None" in path.read_text()


def test_non_nullable_attr_stripped() -> None:
    path = _make_tmp("""
        class Foo:
            name: str = ""

            def set_name(self, name: str | None) -> None:
                self.name = name
    """)
    changed = _strip_speculative_none(path, "Foo.set_name")
    assert changed
    assert "str | None" not in path.read_text()


def test_init_none_default_attr_preserved() -> None:
    path = _make_tmp("""
        class Bar:
            def __init__(self):
                self.value = None

            def set_value(self, value: int | None) -> None:
                self.value = value
    """)
    changed = _strip_speculative_none(path, "Bar.set_value")
    assert not changed
    assert "int | None" in path.read_text()


def test_overload_return_call_pollution_preserves_protected_llm_return(tmp_path: Path) -> None:
    src = tmp_path / "pkg"
    src.mkdir()
    f = src / "m.py"
    f.write_text(textwrap.dedent("""
        import typing

        class C:
            @typing.overload
            def loop(self, func):
                ...

            @typing.overload
            def loop(self, func, arg):
                ...

            def loop(self, func, arg=None) -> TypeVar[_ReturnValue]:
                ret = None
                if arg is None:
                    ret = func()
                else:
                    ret = func(arg)
                return typing.cast(_ReturnValue, ret)

            def wrap(self, func) -> int:
                return self.loop(func)

            def outer(self, func) -> int | None:
                return self.wrap(func)
    """).lstrip())

    protected = {f.resolve(): {("C", "wrap")}}
    assert strip_overload_none_pollution(tmp_path, protected_funcs=protected) == 0
    out = f.read_text()
    assert "def wrap(self, func) -> int:" in out
    assert "def outer(self, func) -> int | None:" in out


def test_overload_return_call_pollution_strips_wrapper_returns(tmp_path: Path) -> None:
    src = tmp_path / "pkg"
    src.mkdir()
    f = src / "m.py"
    f.write_text(textwrap.dedent("""
        import typing

        class C:
            @typing.overload
            def loop(self, func):
                ...

            @typing.overload
            def loop(self, func, arg):
                ...

            def loop(self, func, arg=None) -> TypeVar[_ReturnValue]:
                ret = None
                if arg is None:
                    ret = func()
                else:
                    ret = func(arg)
                return typing.cast(_ReturnValue, ret)

            def wrap(self, func) -> int | None:
                try:
                    return self.loop(func)
                except OSError:
                    return 0

            def outer(self, func) -> int | None:
                return self.wrap(func)
    """).lstrip())

    assert strip_overload_none_pollution(tmp_path) == 1
    out = f.read_text()
    assert "def wrap(self, func):" in out
    assert "def outer(self, func):" in out
    assert "def loop(self, func, arg=None) -> TypeVar[_ReturnValue]:" in out


def test_self_union_return_simplifies_to_enclosing_class_or_base(tmp_path: Path) -> None:
    f = tmp_path / "m.py"
    f.write_text(textwrap.dedent("""
        from typing import Self

        class Style:
            def copy(self) -> Style | Self:
                return self

            def alone(self) -> Self:
                return self

        class Child(Style):
            def copy2(self) -> Style | Self:
                return self

            def other(self) -> int | Self:
                return self
    """).lstrip())

    assert simplify_self_union_return_types(tmp_path) == 1
    out = f.read_text()
    assert "def copy(self) -> Style:" in out
    assert "def alone(self) -> Self:" in out
    assert "def copy2(self) -> Style:" in out
    assert "def other(self) -> int | Self:" in out


def test_overload_pollution_needs_second_pass_after_stub_none_strip(tmp_path: Path) -> None:
    f = tmp_path / "m.py"
    f.write_text(textwrap.dedent("""
        import typing

        class C:
            @typing.overload
            def loop(self, func) -> None:
                ...

            @typing.overload
            def loop(self, func, arg) -> None:
                ...

            def loop(self, func, arg=None) -> TypeVar[_ReturnValue]:
                ret = None
                if arg is None:
                    ret = func()
                else:
                    ret = func(arg)
                return typing.cast(_ReturnValue, ret)

            def wrap(self, func) -> int | None:
                try:
                    return self.loop(func)
                except OSError:
                    return 0
    """).lstrip())

    # Even when pyrefly left bogus overload stub -> None annotations, the
    # implementation's TypeVar return tells us wrappers returning it are polluted.
    assert strip_overload_none_pollution(tmp_path) == 1
    assert "def wrap(self, func):" in f.read_text()
