"""
build_filtered_context 단위 테스트.

- class method: base class 헤더, class-level 변수, __init__ 포함, self.xxx 공유 메서드 포함
- module-level: global 변수 포함
- caller/callee: caller → body 포함, fully-annotated callee → sig stub
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from run_type_inference import build_filtered_context


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_context(source: str, func_path: str, module: str = "mymod") -> str:
    """source 문자열로 UA를 구성하고, func_path에 대한 filtered context를 반환."""
    tmp = Path("/tmp/_test_bfc_source.py")
    tmp.write_text(textwrap.dedent(source), encoding="utf-8")

    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, module)
    proj = PythonProject.from_modules(tmp.parent, [pm])
    ua = UsageAnalysis(proj)

    pp = ProjectPath(module, func_path)
    return build_filtered_context(tmp, pp, ua, annotated_sigs={})


# ---------------------------------------------------------------------------
# Class method: base class, class-level vars, __init__, shared self.xxx
# ---------------------------------------------------------------------------

SOURCE_VISITOR = """\
import ast

BUILTIN_TYPES = {'list': '[]', 'dict': '{}'}


class Visitor(ast.NodeVisitor):
    ignored: set

    def __init__(self, ignore=None, allow_dict_kwargs=True):
        self.builtin_type_calls = []
        self.ignore = set(ignore) if ignore else set()
        self.allow_dict_kwargs = allow_dict_kwargs

    def _check_dict_call(self, node):
        return self.allow_dict_kwargs and bool(node.keywords)

    def visit_Call(self, node):
        if node.func.id not in set(BUILTIN_TYPES).difference(self.ignore):
            return
        if node.func.id == 'dict' and self._check_dict_call(node):
            return
        self.builtin_type_calls.append(node)
"""


def test_class_header_includes_base() -> None:
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert "class Visitor(ast.NodeVisitor):" in ctx


def test_class_level_var_included() -> None:
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert "ignored: set" in ctx


def test_init_always_included() -> None:
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert "def __init__" in ctx


def test_init_appears_before_target() -> None:
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert ctx.index("def __init__") < ctx.index("def visit_Call")


def test_shared_self_attr_method_included() -> None:
    """_check_dict_call 은 self.allow_dict_kwargs를 공유하므로 포함돼야 함."""
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert "def _check_dict_call" in ctx


def test_target_itself_not_duplicated() -> None:
    ctx = _make_context(SOURCE_VISITOR, "Visitor.visit_Call")
    assert ctx.count("def visit_Call") == 1


def test_target_is_class_method_of_different_class_excluded() -> None:
    """같은 파일의 다른 클래스 메서드는 body 없이 stub으로만 포함돼야 함."""
    source = """\
    class A:
        def __init__(self):
            self.x = 1
        def method_a(self):
            return self.x

    class B:
        def __init__(self):
            self.y = 2
        def method_b(self):
            return self.y
    """
    ctx = _make_context(source, "A.method_a")
    assert "class A" in ctx
    assert "def method_a" in ctx
    # B 클래스는 stub으로 포함되지만 body는 없어야 함
    assert "class B" in ctx
    assert "def method_b" in ctx  # stub signature 존재
    assert "return self.y" not in ctx  # body는 없어야 함


# ---------------------------------------------------------------------------
# Module-level global variables
# ---------------------------------------------------------------------------

SOURCE_GLOBALS = """\
BUILTIN_TYPES = {
    'list': '[]',
}
FIX_TO_LINE_ENDING = {'lf': b'\\n'}


def check_file(filename):
    for name in BUILTIN_TYPES:
        print(name)
"""


def test_global_vars_included() -> None:
    ctx = _make_context(SOURCE_GLOBALS, "check_file")
    assert "BUILTIN_TYPES" in ctx
    assert "FIX_TO_LINE_ENDING" in ctx


def test_global_vars_appear_before_function() -> None:
    ctx = _make_context(SOURCE_GLOBALS, "check_file")
    assert ctx.index("BUILTIN_TYPES") < ctx.index("def check_file")


# ---------------------------------------------------------------------------
# Caller/callee body vs stub
# ---------------------------------------------------------------------------

SOURCE_CALLER_CALLEE = """\
def helper(x: int) -> str:
    return str(x)

def consumer():
    result = helper(42)
    return result

def top_level():
    consumer()
"""


def test_fully_annotated_callee_shows_stub() -> None:
    """`helper` は fully annotated → top_level이 아닌 consumer 기준으로 callee이면 stub."""
    ctx = _make_context(SOURCE_CALLER_CALLEE, "consumer")
    # helper는 fully annotated callee → body 없이 sig만
    assert "def helper(x: int) -> str:" in ctx
    # stub이면 body의 `return str(x)` 없어야 함
    assert "return str(x)" not in ctx


def test_caller_shows_full_body() -> None:
    """`top_level`은 consumer를 호출하는 caller → body 포함돼야 함."""
    ctx = _make_context(SOURCE_CALLER_CALLEE, "consumer")
    assert "def top_level" in ctx
    assert "consumer()" in ctx  # body 내용


# ---------------------------------------------------------------------------
# __init__ excluded when target IS __init__
# ---------------------------------------------------------------------------

def test_init_target_does_not_duplicate_itself() -> None:
    source = """\
    class Foo:
        def __init__(self):
            self.x = 1
        def method(self):
            return self.x
    """
    ctx = _make_context(source, "Foo.__init__")
    assert ctx.count("def __init__") == 1


# ---------------------------------------------------------------------------
# Decorator (@property, @staticmethod, etc.) included in snippet
# ---------------------------------------------------------------------------

def test_property_decorator_included_in_target() -> None:
    source = """\
    class Foo:
        def __init__(self):
            self.val = 1

        @property
        def value(self):
            return self.val
    """
    ctx = _make_context(source, "Foo.value")
    assert "@property" in ctx


def test_property_decorator_included_in_related() -> None:
    """__init__이 target이고 @property 메서드가 shared-attr로 포함될 때 데코레이터 포함."""
    source = """\
    class Foo:
        def __init__(self):
            self.val = 1

        @property
        def value(self):
            return self.val
    """
    ctx = _make_context(source, "Foo.__init__")
    # value shares self.val with __init__ → included as extra method
    assert "@property" in ctx
    assert "def value" in ctx


# ---------------------------------------------------------------------------
# Instance-attribute provenance: module-level function returning obj.attr
# ---------------------------------------------------------------------------

SOURCE_INSTANCE_PROV = """\
from typing import NamedTuple

class Call(NamedTuple):
    name: str

class Visitor:
    def __init__(self):
        self.calls: list[Call] = []
        self.ignore: set = set()

    def visit_Call(self, node):
        self.calls.append(Call(node.name))

    def unrelated(self):
        pass

def check_file(filename):
    visitor = Visitor()
    visitor.visit()
    return visitor.calls
"""


def test_provenance_includes_visit_call() -> None:
    """check_file가 visitor.calls를 반환 → visit_Call이 context에 포함돼야 함."""
    ctx = _make_context(SOURCE_INSTANCE_PROV, "check_file")
    assert "def visit_Call" in ctx


def test_provenance_includes_init() -> None:
    """__init__도 self.calls에 접근하므로 포함돼야 함."""
    ctx = _make_context(SOURCE_INSTANCE_PROV, "check_file")
    assert "def __init__" in ctx


def test_provenance_excludes_unrelated_method() -> None:
    """self.calls에 접근 안 하는 unrelated는 body 없이 stub으로만 포함돼야 함."""
    ctx = _make_context(SOURCE_INSTANCE_PROV, "check_file")
    # unrelated는 stub으로 포함되지만 body(pass)는 표시되지 않음
    assert "def unrelated" in ctx
    assert "..." in ctx  # stub marker


def test_provenance_context_is_valid_python() -> None:
    ctx = _make_context(SOURCE_INSTANCE_PROV, "check_file")
    import ast as _ast
    _ast.parse(ctx)  # SyntaxError if invalid


def test_context_is_valid_python_for_property_class() -> None:
    """filtered context가 valid Python이어야 CST parse가 성공함."""
    import ast as _ast
    source = """\
    class Requirement:
        @property
        def name(self):
            return self._val

        def __lt__(self, other):
            return self.name < other.name
    """
    ctx = _make_context(source, "Requirement.__lt__")
    # Must be parseable — otherwise _apply_annotations_from_temp would fail
    _ast.parse(ctx)  # raises SyntaxError if invalid


# ---------------------------------------------------------------------------
# Fully-annotated callee class method sharing attr → show full body, not stub
# ---------------------------------------------------------------------------

SOURCE_ANNOTATED_CALLEE = """\
class Requirement:
    def __init__(self) -> None:
        self.value = None
        self.comments = []

    @property
    def name(self) -> bytes:
        return self.value.lower()

    def is_complete(self) -> bool:
        return self.value is not None

    def unrelated(self) -> int:
        return 42

    def __lt__(self, other: 'Requirement') -> bool:
        if self.value == b'\\n':
            return True
        if self.name == other.name:
            return bool(self.comments) > bool(other.comments)
        return self.name < other.name
"""


def test_annotated_callee_sharing_attr_shows_body() -> None:
    """__lt__ accesses self.name, self.value, self.comments.
    name and is_complete are fully annotated callees but share those attrs
    → body must be shown so LLM knows member variable types."""
    ctx = _make_context(SOURCE_ANNOTATED_CALLEE, "Requirement.__lt__")
    # name accesses self.value → body should be shown
    assert "return self.value.lower()" in ctx
    # is_complete accesses self.value → body should be shown
    assert "return self.value is not None" in ctx


def test_annotated_callee_unrelated_shows_stub() -> None:
    """unrelated() does not access self.value/name/comments → stub only."""
    ctx = _make_context(SOURCE_ANNOTATED_CALLEE, "Requirement.__lt__")
    # unrelated body must not appear
    assert "return 42" not in ctx


# ---------------------------------------------------------------------------
# Unannotated caller expansion: unannotated caller의 caller/callee도 포함
# ---------------------------------------------------------------------------

SOURCE_EXPANSION = """\
def main(argv=None):
    chars = argv[0] if argv else None
    _fix_file('foo', True, chars)

def _fix_file(filename, is_markdown, chars):
    lines = ['a', 'b']
    return [_process_line(l, is_markdown, chars) for l in lines]

def _process_line(line, is_markdown, chars):
    return line.rstrip(chars)
"""


def test_unannotated_caller_expands_to_its_caller() -> None:
    """`_fix_file`은 `_process_line`의 unannotated caller → 그 caller인 `main`도 포함."""
    ctx = _make_context(SOURCE_EXPANSION, "_process_line")
    # _fix_file: direct caller (unannotated, full body)
    assert "def _fix_file" in ctx
    assert "_process_line" in ctx  # _fix_file body가 보임
    # main: _fix_file의 caller → 2-hop이지만 포함돼야 함
    assert "def main" in ctx


def test_unannotated_caller_expansion_shows_call_site() -> None:
    """main의 body가 포함돼서 chars 인자 사용 패턴이 보여야 함."""
    ctx = _make_context(SOURCE_EXPANSION, "_process_line")
    # main의 body 내용 확인
    assert "chars" in ctx


def test_annotated_caller_not_expanded() -> None:
    """annotated caller는 stub이므로 그 caller까지 확장하지 않아야 함."""
    source = """\
def grandparent(argv: list[str] | None = None) -> int:
    parent('foo', True, None)
    return 0

def parent(filename: str, flag: bool, chars: bytes | None) -> bool:
    return child(filename, flag, chars)

def child(filename, flag, chars):
    return True
"""
    ctx = _make_context(source, "child")
    # parent: annotated caller → stub만 포함
    assert "def parent" in ctx
    # grandparent: parent가 annotated이므로 확장 안 함
    assert "def grandparent" not in ctx


# ---------------------------------------------------------------------------
# Caller with *args/**kwargs: even when return-annotated, caller shows full body
# ---------------------------------------------------------------------------

SOURCE_VARARG_CALLERS = """\
def _exhaust(gen):
    for _ in gen:
        pass

def _parse_unsafe(*args, **kwargs) -> None:
    _exhaust(None)

def _load_all(*args, **kwargs) -> None:
    _exhaust(None)
"""

SOURCE_VARARG_CALLERS_FULLY_ANNOTATED = """\
from typing import Any

def _exhaust(gen) -> None:
    for _ in gen:
        pass

def _parse_unsafe(*args: Any, **kwargs: Any) -> None:
    _exhaust(None)

def _load_all(*args: Any, **kwargs: Any) -> None:
    _exhaust(None)
"""


def test_vararg_caller_return_only_annotated_shows_body() -> None:
    """*args/**kwargs caller that only has -> None (pyrefly-added) shows full body."""
    ctx = _make_context(SOURCE_VARARG_CALLERS, "_exhaust")
    # Both are callers of _exhaust → full body, not stub
    assert "def _parse_unsafe(*args, **kwargs) -> None:" in ctx
    assert "def _load_all(*args, **kwargs) -> None:" in ctx
    # Body content must be present
    assert "_exhaust(None)" in ctx


def test_vararg_caller_fully_annotated_still_shows_body() -> None:
    """*args/**kwargs caller that is fully annotated still shows full body (is_caller=True)."""
    ctx = _make_context(SOURCE_VARARG_CALLERS_FULLY_ANNOTATED, "_exhaust")
    assert "def _parse_unsafe(*args: Any, **kwargs: Any) -> None:" in ctx
    assert "def _load_all(*args: Any, **kwargs: Any) -> None:" in ctx
    assert "_exhaust(None)" in ctx


# ---------------------------------------------------------------------------
# Annotated caller's callees (sibling functions) should be included
# ---------------------------------------------------------------------------

SOURCE_SIBLING_CALLEE = """\
from re import Pattern
import re

def _get_pattern(domain: str) -> Pattern[bytes]:
    return re.compile(domain.encode())

def _check_filename(filename, patterns):
    for p in patterns:
        p.search(b'x')

def main(argv: list[str] | None = None) -> int:
    patterns = [_get_pattern('github.com')]
    _check_filename('f', patterns)
    return 0
"""


def test_annotated_caller_sibling_callee_included() -> None:
    """main(annotated) calls both _get_pattern and _check_filename(target).
    _get_pattern의 반환 타입이 patterns 파라미터 타입 추론에 필요 → stub 포함."""
    ctx = _make_context(SOURCE_SIBLING_CALLEE, "_check_filename")
    # main은 annotated caller → full body 포함
    assert "def main" in ctx
    # _get_pattern은 main의 callee이자 _check_filename과 sibling → stub 포함
    assert "def _get_pattern" in ctx
    assert "Pattern[bytes]" in ctx  # return type annotation
    # body는 없어야 함 (stub)
    assert "re.compile" not in ctx


def test_annotated_caller_grandparent_not_included() -> None:
    """annotated caller의 caller(grandparent)는 포함 안 됨."""
    source = """\
def grandparent() -> int:
    return main()

def main(argv: list[str] | None = None) -> int:
    _check_filename('f', [])
    return 0

def _check_filename(filename, patterns):
    return 0
"""
    ctx = _make_context(source, "_check_filename")
    assert "def main" in ctx
    assert "def grandparent" not in ctx


SOURCE_ANNOTATED_HELPER = """\
from typing import Any, Generator

def _exhaust(gen: Generator[Any, Any, Any]) -> None:
    for _ in gen:
        pass

def _parse_unsafe(*args: Any, **kwargs: Any) -> None:
    _exhaust(None)
"""


def test_vararg_callee_fully_annotated_shows_stub() -> None:
    """When _parse_unsafe is the target, _exhaust is a fully-annotated callee → stub."""
    ctx = _make_context(SOURCE_ANNOTATED_HELPER, "_parse_unsafe")
    # _exhaust: callee of _parse_unsafe AND fully annotated (gen: Generator[...]) → stub
    assert "def _exhaust" in ctx
    assert "..." in ctx  # stub has ...
    # stub should not show the body
    assert "for _ in gen:" not in ctx
