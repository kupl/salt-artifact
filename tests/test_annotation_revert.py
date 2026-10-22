"""
apply_backward_inference_to_file / revert_param_annotations 단위 테스트.

- 모듈 함수: apply → 파일에 annotation 기록, revert → 원래대로 복원
- class method: class 구분 정확히 동작 (같은 이름 다른 클래스 건드리지 않음)
- hint_only: 파일에 쓰지 않음
- allow_overwrite: 이미 달린 annotation 덮어쓰기
- round-trip: apply 후 revert 하면 원본과 동일
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from run_type_inference import (
    BackwardInferenceResult,
    _narrow_fstring_str_pathlike_annotations_in_file,
    apply_backward_inference_to_file,
    apply_override_assert_parent_hints_to_file,
    promote_literal_default_str_aliases_in_file,
    revert_param_annotations,
    strip_invalid_runtime_annotation_types,
    strip_static_excluded_param_annotations,
)


def _hint(param: str, typ: str, hint_only: bool = False) -> BackwardInferenceResult:
    return BackwardInferenceResult(
        param_name=param,
        inferred_type=typ,
        is_union=False,
        call_site_count=1,
        source="test",
        hint_only=hint_only,
    )


def _write(tmp_path: Path, src: str) -> Path:
    p = tmp_path / "mod.py"
    p.write_text(textwrap.dedent(src), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# apply_backward_inference_to_file — module-level function
# ---------------------------------------------------------------------------

def test_apply_module_function(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x, y):
        return x + y
    """)
    written = apply_backward_inference_to_file(f, "foo", [_hint("x", "int"), _hint("y", "str")])
    assert written == {"x", "y"}
    src = f.read_text()
    assert "x: int" in src
    assert "y: str" in src


def test_apply_hint_only_not_written(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x):
        return x
    """)
    original = f.read_text()
    written = apply_backward_inference_to_file(f, "foo", [_hint("x", "list", hint_only=True)])
    assert written == set()
    assert f.read_text() == original


def test_apply_hint_only_fstring_str_bytes_pathlike_can_write_str(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(filename):
        return f"{filename} - Could not parse ast"
    """)
    written = apply_backward_inference_to_file(
        f,
        "foo",
        [_hint("filename", "str | bytes | os.PathLike[Any]", hint_only=True)],
    )
    assert written == {"filename"}
    src = f.read_text()
    assert "filename: str" in src
    assert "bytes" not in src
    assert "PathLike" not in src


def test_apply_hint_only_non_fstring_str_bytes_pathlike_not_written(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(filename):
        return filename
    """)
    original = f.read_text()
    written = apply_backward_inference_to_file(
        f,
        "foo",
        [_hint("filename", "str | bytes | os.PathLike[Any]", hint_only=True)],
    )
    assert written == set()
    assert f.read_text() == original


def test_apply_skips_existing_annotation(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x: int, y):
        pass
    """)
    written = apply_backward_inference_to_file(f, "foo", [_hint("x", "str"), _hint("y", "str")])
    # x already annotated — not overwritten
    assert "x" not in written
    assert "y" in written
    assert "x: int" in f.read_text()  # original preserved


def test_apply_widens_existing_static_like_annotation(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x: str | None):
        pass
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("x", "bytes | str | None")]
    )
    assert written == {"x"}
    assert "x: bytes | str | None" in f.read_text()


def test_apply_override_assert_parent_hint_overwrites_llm_narrow_annotation(tmp_path) -> None:
    f = _write(tmp_path, """\
    class TableBodyElement:
        def on_child_close(self, context, child: TableRowElement) -> bool:
            assert isinstance(child, TableRowElement)
            return False
    """)
    hint = BackwardInferenceResult(
        param_name="child",
        inferred_type="MarkdownElement",
        is_union=False,
        call_site_count=1,
        source="from_override_assert_parent",
        hint_only=False,
    )

    written = apply_override_assert_parent_hints_to_file(
        f, "TableBodyElement.on_child_close", [hint]
    )

    assert written == {"child"}
    src = f.read_text()
    assert "child: MarkdownElement" in src
    assert "child: TableRowElement" not in src


def test_apply_allow_overwrite(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x: int):
        pass
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("x", "str")], allow_overwrite={"x"}
    )
    assert "x" in written
    assert "x: str" in f.read_text()


def test_apply_skips_invalid_self_attribute_type(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(pool):
        pass
    """)
    original = f.read_text()
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("pool", "self.QueueCls")]
    )
    assert written == set()
    assert f.read_text() == original


def test_static_apply_excludes_node_param(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(node):
        return node
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("node", "Node")]
    )
    assert written == set()
    assert "def foo(node):" in f.read_text()


def test_strip_static_excluded_strips_node_and_leaf_annotations(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(node: Node, leaf: Leaf, other: int) -> None:
        pass
    """)
    changed = strip_static_excluded_param_annotations(tmp_path)
    src = f.read_text()
    assert changed == 1
    assert "def foo(node, leaf, other: int) -> None:" in src


def test_strip_static_excluded_keeps_protected_node_annotations(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(node: Node, other: int) -> None:
        pass

    def bar(node: Node) -> None:
        pass
    """)
    changed = strip_static_excluded_param_annotations(
        tmp_path,
        protected_funcs={f.resolve(): {("", "foo")}},
    )
    src = f.read_text()
    assert changed == 1
    assert "def foo(node: Node, other: int) -> None:" in src
    assert "def bar(node) -> None:" in src


def test_strip_invalid_self_attribute_type_annotation(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(pool: self.QueueCls) -> cls.Result:
        pass
    """)
    changed = strip_invalid_runtime_annotation_types(tmp_path)
    src = f.read_text()
    assert changed == 1
    assert "self.QueueCls" not in src
    assert "cls.Result" not in src
    assert "def foo(pool):" in src


def test_apply_empty_hints_noop(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x):
        pass
    """)
    original = f.read_text()
    written = apply_backward_inference_to_file(f, "foo", [])
    assert written == set()
    assert f.read_text() == original


def test_apply_fstring_str_pathlike_prefers_str(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(path):
        return f"path={path}"
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("path", "str | os.PathLike[str]")]
    )
    assert written == {"path"}
    assert "path: str" in f.read_text()
    assert "PathLike" not in f.read_text()


def test_apply_fstring_str_bytes_pathlike_prefers_str(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(filename):
        return f"{filename} - Could not parse ast"
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("filename", "str | bytes | os.PathLike[Any]")]
    )
    assert written == {"filename"}
    src = f.read_text()
    assert "filename: str" in src
    assert "bytes" not in src
    assert "PathLike" not in src


def test_apply_fstring_str_bytes_keeps_input_union_when_bytes_guarded(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(value):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        return f"value={value}"
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("value", "str | bytes")]
    )
    assert written == {"value"}
    assert "value: str | bytes" in f.read_text()


def test_apply_hint_only_fstring_str_bytes_not_written_when_bytes_guarded(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(value):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        return f"value={value}"
    """)
    original = f.read_text()
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("value", "str | bytes", hint_only=True)]
    )
    assert written == set()
    assert f.read_text() == original


def test_apply_fstring_str_bytes_pathlike_none_prefers_str_none(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(filename):
        return f"file={filename}"
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("filename", "str | bytes | os.PathLike[Any] | None")]
    )
    assert written == {"filename"}
    assert "filename: str | None" in f.read_text()


def test_apply_non_fstring_keeps_str_pathlike(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(path):
        return path
    """)
    written = apply_backward_inference_to_file(
        f, "foo", [_hint("path", "str | os.PathLike[str]")]
    )
    assert written == {"path"}
    assert "path: str | os.PathLike[str]" in f.read_text()


def test_llm_written_fstring_str_pathlike_is_narrowed(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(path: str | os.PathLike[str]):
        return f"path={path}"
    """)
    assert _narrow_fstring_str_pathlike_annotations_in_file(f, "foo") is True
    src = f.read_text()
    assert "path: str" in src
    assert "PathLike" not in src


def test_llm_written_fstring_str_bytes_pathlike_is_narrowed(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(filename: str | bytes | os.PathLike[Any]):
        return f"file={filename}"
    """)
    assert _narrow_fstring_str_pathlike_annotations_in_file(f, "foo") is True
    src = f.read_text()
    assert "filename: str" in src
    assert "bytes" not in src
    assert "PathLike" not in src


def test_llm_written_fstring_str_bytes_is_not_narrowed_when_bytes_guarded(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(value: str | bytes):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        return f"value={value}"
    """)
    assert _narrow_fstring_str_pathlike_annotations_in_file(f, "foo") is False
    assert "value: str | bytes" in f.read_text()


def test_llm_written_non_fstring_str_pathlike_is_not_narrowed(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(path: str | os.PathLike[str]):
        return path
    """)
    assert _narrow_fstring_str_pathlike_annotations_in_file(f, "foo") is False
    assert "path: str | os.PathLike[str]" in f.read_text()


# ---------------------------------------------------------------------------
# revert_param_annotations — module-level function
# ---------------------------------------------------------------------------

def test_revert_module_function(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x: int, y: str):
        pass
    """)
    result = revert_param_annotations(f, "foo", {"x"})
    assert result is True
    src = f.read_text()
    assert "x: int" not in src
    assert "y: str" in src  # untouched


def test_revert_empty_set_noop(tmp_path) -> None:
    f = _write(tmp_path, """\
    def foo(x: int):
        pass
    """)
    original = f.read_text()
    result = revert_param_annotations(f, "foo", set())
    assert result is False
    assert f.read_text() == original


# ---------------------------------------------------------------------------
# Round-trip: apply → revert == original
# ---------------------------------------------------------------------------

def test_round_trip_module_function(tmp_path) -> None:
    original_src = textwrap.dedent("""\
    def foo(x, y, z):
        return x
    """)
    f = tmp_path / "mod.py"
    f.write_text(original_src, encoding="utf-8")

    written = apply_backward_inference_to_file(
        f, "foo", [_hint("x", "int"), _hint("y", "str"), _hint("z", "bool")]
    )
    assert written == {"x", "y", "z"}
    assert f.read_text() != original_src

    revert_param_annotations(f, "foo", written)
    assert f.read_text() == original_src


# ---------------------------------------------------------------------------
# Class method: apply and revert
# ---------------------------------------------------------------------------

def test_apply_class_method(tmp_path) -> None:
    f = _write(tmp_path, """\
    class Foo:
        def method(self, x, y):
            pass
    """)
    written = apply_backward_inference_to_file(
        f, "Foo.method", [_hint("x", "int"), _hint("y", "str")]
    )
    assert written == {"x", "y"}
    src = f.read_text()
    assert "x: int" in src
    assert "y: str" in src


def test_revert_class_method_full_path(tmp_path) -> None:
    f = _write(tmp_path, """\
    class Foo:
        def method(self, x: int, y: str):
            pass
    """)
    result = revert_param_annotations(f, "Foo.method", {"x", "y"})
    assert result is True
    src = f.read_text()
    assert "x: int" not in src
    assert "y: str" not in src


def test_round_trip_class_method(tmp_path) -> None:
    original_src = textwrap.dedent("""\
    class Foo:
        def method(self, x, y):
            pass
    """)
    f = tmp_path / "mod.py"
    f.write_text(original_src, encoding="utf-8")

    written = apply_backward_inference_to_file(
        f, "Foo.method", [_hint("x", "int"), _hint("y", "str")]
    )
    revert_param_annotations(f, "Foo.method", written)
    assert f.read_text() == original_src


# ---------------------------------------------------------------------------
# Class method: same method name in different classes
# ---------------------------------------------------------------------------

def test_apply_does_not_touch_other_class(tmp_path) -> None:
    f = _write(tmp_path, """\
    class A:
        def method(self, x):
            pass

    class B:
        def method(self, x):
            pass
    """)
    apply_backward_inference_to_file(f, "A.method", [_hint("x", "int")])
    src = f.read_text()
    lines = src.splitlines()
    # A.method should be annotated; B.method should not
    a_idx = next(i for i, l in enumerate(lines) if "class A" in l)
    b_idx = next(i for i, l in enumerate(lines) if "class B" in l)
    a_method_line = next(l for l in lines[a_idx:b_idx] if "def method" in l)
    b_method_line = next(l for l in lines[b_idx:] if "def method" in l)
    assert "x: int" in a_method_line
    assert "x: int" not in b_method_line


def test_revert_does_not_touch_other_class(tmp_path) -> None:
    f = _write(tmp_path, """\
    class A:
        def method(self, x: int):
            pass

    class B:
        def method(self, x: int):
            pass
    """)
    revert_param_annotations(f, "A.method", {"x"})
    src = f.read_text()
    lines = src.splitlines()
    a_idx = next(i for i, l in enumerate(lines) if "class A" in l)
    b_idx = next(i for i, l in enumerate(lines) if "class B" in l)
    a_method_line = next(l for l in lines[a_idx:b_idx] if "def method" in l)
    b_method_line = next(l for l in lines[b_idx:] if "def method" in l)
    assert "x: int" not in a_method_line   # reverted
    assert "x: int" in b_method_line       # untouched


# ---------------------------------------------------------------------------
# apply: self is always skipped
# ---------------------------------------------------------------------------

def test_apply_skips_self(tmp_path) -> None:
    f = _write(tmp_path, """\
    class Foo:
        def method(self, x):
            pass
    """)
    written = apply_backward_inference_to_file(
        f, "Foo.method", [_hint("self", "Foo"), _hint("x", "int")]
    )
    assert "self" not in written
    assert "x" in written
    assert "self: Foo" not in f.read_text()


def test_promote_literal_default_str_aliases_in_llm_output(tmp_path) -> None:
    pkg = tmp_path / "rich"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "console.py").write_text(textwrap.dedent("""\
        from typing import Literal
        JustifyMethod = Literal["default", "left", "center", "right", "full"]
        OverflowMethod = Literal["fold", "crop", "ellipsis", "ignore"]
    """), encoding="utf-8")
    f = pkg / "containers.py"
    f.write_text(textwrap.dedent("""\
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from .console import JustifyMethod, OverflowMethod

        class Lines:
            def justify(
                self,
                justify: str = "left",
                overflow: str = "fold",
            ) -> None:
                pass
    """), encoding="utf-8")

    promoted = promote_literal_default_str_aliases_in_file(f, "Lines.justify")

    assert promoted == {"justify": "JustifyMethod", "overflow": "OverflowMethod"}
    src = f.read_text(encoding="utf-8")
    assert 'justify: JustifyMethod = "left"' in src
    assert 'overflow: OverflowMethod = "fold"' in src


def test_promote_literal_default_str_aliases_uses_param_name_for_ambiguity(tmp_path) -> None:
    pkg = tmp_path / "rich"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "console.py").write_text(textwrap.dedent("""\
        from typing import Literal
        JustifyMethod = Literal["left", "right"]
        AlignMethod = Literal["left", "center"]
    """), encoding="utf-8")
    f = pkg / "containers.py"
    f.write_text(textwrap.dedent("""\
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from .console import JustifyMethod, AlignMethod

        def make(justify: str = "left", other: str = "left") -> None:
            pass
    """), encoding="utf-8")

    promoted = promote_literal_default_str_aliases_in_file(f, "make")

    assert promoted == {"justify": "JustifyMethod"}
    src = f.read_text(encoding="utf-8")
    assert 'justify: JustifyMethod = "left"' in src
    assert 'other: str = "left"' in src
