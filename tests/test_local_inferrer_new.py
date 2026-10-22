"""
_LocalInferrer 개선 테스트.

다루는 케이스:
1. _jedi_infer_attr: sys.argv 등 모듈 속성 타입 추론
2. 슬라이스([1:]) vs 인덱스([0]) subscript 구분
3. _FUNC_PARAM_HEURISTICS: main(argv) → Sequence[str] | None 하드코딩
4. blocked param에서 known types + Unknown hint 보존
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import (
    BackwardInferenceEngine,
    BackwardInferenceResult,
    _jedi_infer_attr,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(source: str, module: str = "mymod") -> tuple[BackwardInferenceEngine, UsageAnalysis]:
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, module)
    proj = PythonProject.from_modules(Path("."), [pm])
    ua = UsageAnalysis(proj)
    return BackwardInferenceEngine(ua, annotated_sigs={}), ua


def _infer(source: str, func_path: str, module: str = "mymod") -> dict[str, str]:
    engine, ua = _make_engine(source, module)
    pp = ProjectPath(module, func_path)
    func = ua.path2elem.get(pp)
    assert func is not None, f"function not found: {func_path}"
    results = engine.infer(func)
    return {r.param_name: r.inferred_type for r in results if not r.hint_only}


def _infer_hints(source: str, func_path: str, module: str = "mymod") -> dict[str, str]:
    """hint_only=True 결과만 반환."""
    engine, ua = _make_engine(source, module)
    pp = ProjectPath(module, func_path)
    func = ua.path2elem.get(pp)
    assert func is not None, f"function not found: {func_path}"
    results = engine.infer(func)
    return {r.param_name: r.inferred_type for r in results if r.hint_only}


# ---------------------------------------------------------------------------
# 1. _jedi_infer_attr: 모듈 속성 타입 추론
# ---------------------------------------------------------------------------

class TestJediInferAttr:
    def test_sys_argv_type(self) -> None:
        """sys.argv → list[str]."""
        result = _jedi_infer_attr("sys", "argv")
        assert result is not None, "sys.argv 타입 추론 실패"
        assert "str" in result, f"expected str in type, got {result!r}"

    def test_sys_version_info(self) -> None:
        """sys.version_info → 타입이 None이 아님."""
        result = _jedi_infer_attr("sys", "version_info")
        assert result is not None, "sys.version_info 타입 추론 실패"

    def test_unknown_module_attr_returns_none(self) -> None:
        """존재하지 않는 속성은 None 반환."""
        result = _jedi_infer_attr("sys", "_nonexistent_attr_xyz")
        assert result is None


# ---------------------------------------------------------------------------
# 2. Subscript: 슬라이스 vs 인덱스 구분
# ---------------------------------------------------------------------------

class TestSubscriptSliceVsIndex:
    def test_index_gives_element_type(self) -> None:
        """data[0] → 원소 타입 (str from list[str])."""
        src = """
        def target(x):
            pass

        def caller(data: list[str]) -> None:
            target(data[0])
        """
        result = _infer(src, "target")
        assert result.get("x") == "str", f"got {result}"

    def test_slice_gives_container_type(self) -> None:
        """data[1:] → 컨테이너 타입 그대로 (list[str])."""
        src = """
        def target(x):
            pass

        def caller(data: list[str]) -> None:
            target(data[1:])
        """
        result = _infer(src, "target")
        assert result.get("x") == "list[str]", f"got {result}"

    def test_slice_with_step_gives_container_type(self) -> None:
        """data[::2] → 컨테이너 타입 그대로."""
        src = """
        def target(x):
            pass

        def caller(data: list[str]) -> None:
            target(data[::2])
        """
        result = _infer(src, "target")
        assert result.get("x") == "list[str]", f"got {result}"

    def test_dict_index_gives_value_type(self) -> None:
        """mapping[key] → value 타입 (int from dict[str, int])."""
        src = """
        def target(x):
            pass

        def caller(data: dict[str, int]) -> None:
            target(data["key"])
        """
        result = _infer(src, "target")
        assert result.get("x") == "int", f"got {result}"


# ---------------------------------------------------------------------------
# 3. _FUNC_PARAM_HEURISTICS: main(argv)
# ---------------------------------------------------------------------------

class TestFuncParamHeuristics:
    def test_main_argv_inferred(self) -> None:
        """main(argv) — 다른 추론이 없으면 Sequence[str] | None으로 추론."""
        src = """
        def main(argv):
            pass
        """
        result = _infer(src, "main")
        assert result.get("argv") == "Sequence[str] | None", f"got {result}"

    def test_main_argv_not_overridden_when_callsite_known(self) -> None:
        """main(argv)이지만 callsite 정보가 있으면 heuristic(Sequence[str]|None)이 적용되지 않음."""
        src = """
        def main(argv):
            pass

        def run(data: list[str]) -> None:
            main(data)
        """
        result = _infer(src, "main")
        hints = _infer_hints(src, "main")
        all_types = {**result, **hints}
        # callsite가 있으면 name_pattern heuristic이 covered로 인해 skip됨
        assert all_types.get("argv") != "Sequence[str] | None", \
            f"heuristic should not apply when callsite known, got {all_types}"
        # callsite에서 list[str]이 직접 추론되어야 함
        assert result.get("argv") == "list[str]", f"got {result}"

    def test_non_main_function_not_affected(self) -> None:
        """main이 아닌 함수의 argv는 heuristic 적용 안 됨."""
        src = """
        def process(argv):
            pass
        """
        result = _infer(src, "process")
        assert result.get("argv") is None, f"got {result}"


# ---------------------------------------------------------------------------
# 4. Blocked param: known types + Unknown hint 보존
# ---------------------------------------------------------------------------

class TestBlockedParamHint:
    def test_partial_annotated_callees_produce_hint(self) -> None:
        """goo(x: int), hoo(x: float), ioo(x) unannotated
        → x는 direct 불가, hint_only로 int | float | Unknown 보존."""
        src = """
        def goo(x: int): ...
        def hoo(x: float): ...
        def ioo(x): ...

        def foo(x):
            goo(x)
            hoo(x)
            ioo(x)
        """
        direct = _infer(src, "foo")
        hints = _infer_hints(src, "foo")
        assert "x" not in direct, f"x should not be direct-annotated, got {direct}"
        assert "x" in hints, f"x should have hint, got {hints}"
        hint_types = set(hints["x"].split(" | "))
        assert "int" in hint_types, f"int expected in hint, got {hints}"
        assert "float" in hint_types, f"float expected in hint, got {hints}"
        assert "Unknown" in hint_types, f"Unknown expected in hint, got {hints}"

    def test_all_unannotated_callees_no_hint(self) -> None:
        """모든 callee가 unannotated → known types 없음 → hint도 없음."""
        src = """
        def goo(x): ...
        def hoo(x): ...

        def foo(x):
            goo(x)
            hoo(x)
        """
        direct = _infer(src, "foo")
        hints = _infer_hints(src, "foo")
        assert "x" not in direct, f"got direct {direct}"
        assert "x" not in hints, f"got hint {hints}"

    def test_all_annotated_callees_direct(self) -> None:
        """모든 callee가 annotated → x가 직접 추론됨 (Unknown 없음)."""
        src = """
        def goo(x: int): ...
        def hoo(x: int): ...

        def foo(x):
            goo(x)
            hoo(x)
        """
        result = _infer(src, "foo")
        assert result.get("x") == "int", f"got {result}"


# ---------------------------------------------------------------------------
# 5. sys.argv[1:] → app.run() 전파 (실제 flake8/pre-commit 패턴)
# ---------------------------------------------------------------------------

class TestSysArgvPropagation:
    def test_sys_argv_slice_propagates_via_if_branch(self) -> None:
        """main(argv: Sequence[str] | None)에서 None이면 sys.argv[1:] 재할당.
        run(argv) 호출 시:
          - then: list[str] (sys.argv[1:])
          - else: Sequence[str] (None 제거)
          → LCA로 Sequence[str] 수렴.

        Note: 인스턴스 변수(app.run)를 통한 전파는 UsageAnalysis가 메서드 연결을
        못 하는 구조적 한계로 자유 함수로 테스트.
        """
        src = """
        import sys
        from typing import Sequence

        def run(argv):
            pass

        def main(argv: Sequence[str] | None = None):
            if argv is None:
                argv = sys.argv[1:]
            run(argv)
        """
        result = _infer(src, "run")
        hints = _infer_hints(src, "run")
        all_types = {**result, **hints}
        argv_type = all_types.get("argv")
        assert argv_type is not None, "run의 argv 타입이 추론되지 않음"
        # list[str] ⊆ Sequence[str] → LCA로 Sequence[str]으로 수렴해야 함
        assert "Sequence[str]" in argv_type, \
            f"Sequence[str]으로 수렴되어야 하는데 got {argv_type!r}"

    def test_sys_argv_slice_type_in_local_inferrer(self) -> None:
        """sys.argv[1:] 자체가 list[str]으로 추론되어 callee에 직접 전달될 때."""
        src = """
        import sys

        def process(items):
            pass

        def main():
            process(sys.argv[1:])
        """
        result = _infer(src, "process")
        assert result.get("items") == "list[str]", \
            f"sys.argv[1:] → list[str] 전파 실패, got {result}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
