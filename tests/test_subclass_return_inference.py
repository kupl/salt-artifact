"""
_is_stub_body / apply_subclass_return_inference / apply_subclass_return_to_file 테스트.

주요 케이스:
- stub 감지: @abstractmethod, pass, ..., docstring, raise NotImplementedError
- override 합의: 동일 타입 → 추론, 불일치 → 스킵
- 이미 annotated된 base → 스킵
- non-stub base → 스킵
- CST 파일 적용 / 기존 annotation 보호
"""
import textwrap
import tempfile
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import (
    TypeInferencePipeline,
    _is_stub_body,
)
from run_type_inference import (
    apply_subclass_return_to_file,
    repair_invalid_callable_annotations_in_text,
    _ReturnAnnotator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pipeline(sources: dict[str, str]) -> TypeInferencePipeline:
    modules = [
        PythonModule.from_cst(cst.parse_module(textwrap.dedent(src)), mname)
        for mname, src in sources.items()
    ]
    proj = PythonProject.from_modules(Path("."), modules)
    return TypeInferencePipeline(proj, initial_annotated={}, use_backward_inference=False)


def _make_stub_func(src: str) -> object:
    """단일 함수 정의를 담은 모듈에서 PythonFunction 꺼내기."""
    mod_src = textwrap.dedent(src)
    mod = PythonModule.from_cst(cst.parse_module(mod_src), "mymod")
    proj = PythonProject.from_modules(Path("."), [mod])
    ua = UsageAnalysis(proj)
    # 클래스 메서드거나 전역 함수 — path2elem에서 함수 꺼냄
    from usage_analysis import PythonFunction
    for elem in ua.path2elem.values():
        if isinstance(elem, PythonFunction):
            return elem
    raise AssertionError("function not found")


# ---------------------------------------------------------------------------
# _is_stub_body: stub 감지
# ---------------------------------------------------------------------------

def test_stub_abstractmethod() -> None:
    func = _make_stub_func("""
    class A:
        from abc import abstractmethod
        @abstractmethod
        def compute(self): ...
    """)
    # 데코레이터만 보므로 @abstractmethod면 바로 True
    # 위 소스는 class body 안이라 func가 compute
    # 그런데 _make_stub_func은 클래스 밖 함수도 잡음 — 직접 만들자
    import libcst as cst
    from dataclasses import dataclass
    from usage_analysis import PythonFunction

    src = textwrap.dedent("""
    @abstractmethod
    def compute(self): ...
    """)
    tree = cst.parse_module(src).body[0]

    @dataclass
    class FakeFunc:
        tree: cst.FunctionDef
        parent_class: object = "A"
        path: object = None
        name: str = "compute"
        in_class: bool = True

    assert _is_stub_body(FakeFunc(tree=tree))


def test_stub_pass() -> None:
    src = "def f(self):\n    pass\n"
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert _is_stub_body(F(tree=tree))


def test_stub_ellipsis() -> None:
    src = "def f(self):\n    ...\n"
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert _is_stub_body(F(tree=tree))


def test_stub_docstring_only() -> None:
    src = 'def f(self):\n    """docstring."""\n'
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert _is_stub_body(F(tree=tree))


def test_stub_raise_not_implemented() -> None:
    src = "def f(self):\n    raise NotImplementedError()\n"
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert _is_stub_body(F(tree=tree))


def test_stub_docstring_then_ellipsis() -> None:
    src = 'def f(self):\n    """doc."""\n    ...\n'
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert _is_stub_body(F(tree=tree))


def test_not_stub_real_body() -> None:
    src = "def f(self):\n    return 42\n"
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert not _is_stub_body(F(tree=tree))


def test_not_stub_raise_other_exception() -> None:
    src = "def f(self):\n    raise ValueError('bad')\n"
    tree = cst.parse_module(src).body[0]
    from dataclasses import dataclass

    @dataclass
    class F:
        tree: cst.FunctionDef
        parent_class: object = "C"
        path: object = None
        name: str = "f"
        in_class: bool = True

    assert not _is_stub_body(F(tree=tree))


# ---------------------------------------------------------------------------
# apply_subclass_return_inference: 기본 추론
# ---------------------------------------------------------------------------

def test_single_override_infers_return() -> None:
    """단일 override가 return annotation을 가지면 base에 전파."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                ...

        class Child(Base):
            def compute(self) -> int:
                return 42
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    path = ProjectPath("mymod", "Base.compute")
    assert path in results
    assert results[path] == "int"


def test_multiple_overrides_same_type_infers() -> None:
    """모든 override가 동일한 return type이면 추론."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                ...

        class Child1(Base):
            def compute(self) -> int:
                return 1

        class Child2(Base):
            def compute(self) -> int:
                return 2
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert results[ProjectPath("mymod", "Base.compute")] == "int"


def test_multiple_overrides_different_types_no_inference() -> None:
    """override들의 return type이 서로 다르면 추론 안 함."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                ...

        class Child1(Base):
            def compute(self) -> int:
                return 1

        class Child2(Base):
            def compute(self) -> str:
                return "hello"
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert ProjectPath("mymod", "Base.compute") not in results


def test_base_already_annotated_skipped() -> None:
    """base가 이미 return annotation을 가지면 스킵."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self) -> None:
                ...

        class Child(Base):
            def compute(self) -> int:
                return 42
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert ProjectPath("mymod", "Base.compute") not in results


def test_override_without_return_blocks_inference() -> None:
    """return annotation 없는 override가 있으면 추론 불가 — 그 override의 타입을 모르므로."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                ...

        class Child1(Base):
            def compute(self) -> int:
                return 1

        class Child2(Base):
            def compute(self):
                return 2
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    # Child2의 return type을 모르므로 Base.compute 추론 불가
    assert ProjectPath("mymod", "Base.compute") not in results


def test_non_stub_base_skipped() -> None:
    """base가 stub이 아니면(실제 구현이 있으면) 스킵."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                return 0

        class Child(Base):
            def compute(self) -> int:
                return 42
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert ProjectPath("mymod", "Base.compute") not in results


def test_no_overrides_returns_nothing() -> None:
    """override가 없는 stub은 후보 없음."""
    pipeline = _make_pipeline({
        "mymod": """
        class Base:
            def compute(self):
                ...
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert results == {}


def test_cross_module_override_inferred() -> None:
    """base와 override가 다른 모듈에 있을 때도 추론."""
    pipeline = _make_pipeline({
        "base_mod": """
        class Base:
            def process(self):
                ...
        """,
        "child_mod": """
        from base_mod import Base

        class Child(Base):
            def process(self) -> str:
                return "ok"
        """,
    })
    results = pipeline.apply_subclass_return_inference()
    assert results[ProjectPath("base_mod", "Base.process")] == "str"


# ---------------------------------------------------------------------------
# _ReturnAnnotator / apply_subclass_return_to_file
# ---------------------------------------------------------------------------

def test_return_annotator_adds_annotation() -> None:
    """기존 annotation 없는 함수에 return type 추가."""
    src = "def foo(self):\n    ...\n"
    module = cst.parse_module(src)
    annotator = _ReturnAnnotator("foo", "int")
    new_src = module.visit(annotator).code
    assert annotator.written
    assert "-> int" in new_src


def test_return_annotator_does_not_overwrite_existing() -> None:
    """이미 annotation이 있으면 덮어쓰지 않음."""
    src = "def foo(self) -> None:\n    ...\n"
    module = cst.parse_module(src)
    annotator = _ReturnAnnotator("foo", "int")
    new_src = module.visit(annotator).code
    assert not annotator.written
    assert "-> None" in new_src
    assert "-> int" not in new_src


def test_return_annotator_targets_correct_function() -> None:
    """이름이 다른 함수는 건드리지 않음."""
    src = "def foo(self):\n    ...\ndef bar(self):\n    ...\n"
    module = cst.parse_module(src)
    annotator = _ReturnAnnotator("foo", "int")
    new_src = module.visit(annotator).code
    assert annotator.written
    lines = new_src.splitlines()
    assert any("foo" in l and "-> int" in l for l in lines)
    assert not any("bar" in l and "-> int" in l for l in lines)


def test_apply_subclass_return_to_file_writes(tmp_path) -> None:
    """파일에 return type이 성공적으로 쓰임."""
    f = tmp_path / "mod.py"
    f.write_text("def foo(self):\n    ...\n")
    result = apply_subclass_return_to_file(f, "foo", "int")
    assert result is True
    assert "-> int" in f.read_text()


def test_apply_subclass_return_to_file_no_overwrite(tmp_path) -> None:
    """이미 annotated된 함수는 수정 안 함."""
    f = tmp_path / "mod.py"
    f.write_text("def foo(self) -> None:\n    ...\n")
    result = apply_subclass_return_to_file(f, "foo", "int")
    assert result is False
    assert "-> None" in f.read_text()


def test_apply_subclass_return_to_file_no_match(tmp_path) -> None:
    """함수 이름이 없으면 False 반환."""
    f = tmp_path / "mod.py"
    f.write_text("def bar(self):\n    ...\n")
    result = apply_subclass_return_to_file(f, "foo", "int")
    assert result is False


def test_repair_callable_arrow_return_annotation_with_argument() -> None:
    src = (
        "def get_route_handler(self) -> (Request) -> collections.abc.Awaitable[Response]:\n"
        "    return get_request_handler()\n"
    )
    fixed, changed = repair_invalid_callable_annotations_in_text(src)
    assert changed is True
    assert "Callable[[Request], collections.abc.Awaitable[Response]]" in fixed
    cst.parse_module(fixed)


def test_apply_subclass_return_repairs_existing_callable_arrow_before_parse(tmp_path) -> None:
    f = tmp_path / "mod.py"
    f.write_text(
        "def broken(self) -> (Request) -> Response:\n"
        "    return get_request_handler()\n"
        "\n"
        "def foo(self):\n"
        "    ...\n"
    )
    assert apply_subclass_return_to_file(f, "foo", "int") is True
    text = f.read_text()
    assert "Callable[[Request], Response]" in text
    assert "def foo(self) -> int:" in text
    cst.parse_module(text)
