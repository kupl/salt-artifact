"""
_EXTERNAL_PARAM_OVERRIDES / _EXTERNAL_RETURN_OVERRIDES / infer_from_external_callees 테스트.

주요 케이스:
- parse_args(argv) positional → Sequence[str] 추론
- parse_args(args=argv) keyword → Sequence[str] 추론
- default=None 있으면 | None이 stripped된 채로 direct annotation
- 오버라이드 미등록 메서드 → jedi 경로 사용 (오버라이드 미적용)
- _EXTERNAL_PARAM_OVERRIDES 직접 검증
- parse_args() return type → argparse.Namespace로 지역변수 추론
- 지역변수 타입이 이후 호출 연쇄에서 활용됨
"""
import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import (
    BackwardInferenceEngine,
    BackwardInferenceResult,
    _EXTERNAL_MODULE_PARAM_OVERRIDES,
    _EXTERNAL_PARAM_OVERRIDES,
    _EXTERNAL_RETURN_OVERRIDES,
    _LocalInferrer,
    FunctionSignature,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(source: str) -> tuple[BackwardInferenceEngine, UsageAnalysis]:
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, "mymod")
    proj = PythonProject.from_modules(Path("."), [pm])
    ua = UsageAnalysis(proj)
    return BackwardInferenceEngine(ua, annotated_sigs={}), ua


def _infer_external(source: str, func_name: str) -> list[BackwardInferenceResult]:
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine.infer_from_external_callees(func)


def _result_for(results: list[BackwardInferenceResult], param: str) -> BackwardInferenceResult | None:
    return next((r for r in results if r.param_name == param), None)


# ---------------------------------------------------------------------------
# _EXTERNAL_PARAM_OVERRIDES 직접 검증
# ---------------------------------------------------------------------------

def test_override_dict_has_parse_args() -> None:
    assert ("argparse.ArgumentParser", "parse_args") in _EXTERNAL_PARAM_OVERRIDES
    entry = _EXTERNAL_PARAM_OVERRIDES[("argparse.ArgumentParser", "parse_args")]
    assert entry["args"] == "Sequence[str] | None"


def test_typing_extensions_get_origin_param_override() -> None:
    assert _EXTERNAL_MODULE_PARAM_OVERRIDES[("typing_extensions", "get_origin")]["tp"] == "type"
    src = """
    from typing_extensions import get_origin

    def is_union_type(type_):
        return get_origin(type_) is None
    """
    results = _infer_external(src, "is_union_type")
    r = _result_for(results, "type_")
    assert r is not None
    assert r.inferred_type == "type"


def test_typing_extensions_get_args_return_type() -> None:
    src = """
    from typing_extensions import get_args

    def literal_values(type_):
        return get_args(type_)
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "literal_values")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)
    assert inferrer.concrete_return_type == "tuple[Any, ...]"


def test_typing_get_args_param_override() -> None:
    src = """
    from typing import get_args

    def literal_values(type_):
        return get_args(type_)
    """
    results = _infer_external(src, "literal_values")
    r = _result_for(results, "type_")
    assert r is not None
    assert r.inferred_type == "type"


def test_bare_imported_external_function_uses_qualified_name() -> None:
    src = """
    from packaging.utils import canonicalize_name

    def allows(package_name):
        return canonicalize_name(package_name)
    """
    results = _infer_external(src, "allows")
    r = _result_for(results, "package_name")
    assert r is not None
    assert r.inferred_type == "str"
    assert r.source == "from_external_callees"



def test_keyword_only_overload_does_not_shift_positional_arg_to_bool() -> None:
    src = """
    from asgiref.sync import async_to_sync

    def wrap(func):
        return async_to_sync(func)
    """
    results = _infer_external(src, "wrap")
    r = _result_for(results, "func")
    assert r is None or r.inferred_type != "bool"



def test_bare_imported_external_return_flows_to_internal_callee() -> None:
    src = """
    from packaging.utils import canonicalize_name

    class Repo:
        def get_release_info(self, name):
            pass

        def package(self, name: str):
            return self.get_release_info(canonicalize_name(name))
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "Repo.get_release_info")]
    results = engine.infer_from_callsites(func)
    r = _result_for(results, "name")
    assert r is not None
    assert r.inferred_type == "NormalizedName"

# ---------------------------------------------------------------------------
# 오버라이드 미등록 메서드: 결과 없거나 jedi 경로로 처리
# ---------------------------------------------------------------------------

def test_non_overridden_method_not_affected() -> None:
    """오버라이드 미등록 메서드(add_argument)는 _EXTERNAL_PARAM_OVERRIDES 경유 안 함."""
    # add_argument는 오버라이드 딕셔너리에 없으므로 jedi로 처리됨
    assert ("argparse.ArgumentParser", "add_argument") not in _EXTERNAL_PARAM_OVERRIDES


# ---------------------------------------------------------------------------
# Iterable 대신 Sequence가 반환되는지 (override 목적 핵심 검증)
# ---------------------------------------------------------------------------

def test_override_returns_sequence_not_iterable() -> None:
    """jedi 0.20+ 는 Iterable[str] | None을 반환하지만 override로 Sequence[str] | None이 와야 한다."""
    entry = _EXTERNAL_PARAM_OVERRIDES[("argparse.ArgumentParser", "parse_args")]
    assert "Iterable" not in entry["args"]
    assert "Sequence[str]" in entry["args"]


# ---------------------------------------------------------------------------
# 다른 파라미터는 영향 없음
# ---------------------------------------------------------------------------

def test_other_params_not_affected() -> None:
    """parse_args 오버라이드가 같은 함수의 다른 파라미터에 영향 안 줌."""
    src = """
    import argparse

    def main(argv=None, verbose=False):
        parser = argparse.ArgumentParser()
        args = parser.parse_args(argv)
    """
    results = _infer_external(src, "main")
    verbose_result = _result_for(results, "verbose")
    # verbose는 parse_args 호출과 무관 → external_callees에서 추론 안 됨
    assert verbose_result is None


# ---------------------------------------------------------------------------
# _EXTERNAL_RETURN_OVERRIDES 직접 검증
# ---------------------------------------------------------------------------

def test_return_override_dict_has_parse_args() -> None:
    assert ("argparse.ArgumentParser", "parse_args") in _EXTERNAL_RETURN_OVERRIDES
    assert _EXTERNAL_RETURN_OVERRIDES[("argparse.ArgumentParser", "parse_args")] == "argparse.Namespace"


# ---------------------------------------------------------------------------
# return type override → 지역변수 타입 전파 → infer_from_callsites
# ---------------------------------------------------------------------------

def test_parse_args_return_propagates_to_callee_param() -> None:
    """parse_args() return이 argparse.Namespace로 override되면
    그 값을 받는 함수의 파라미터도 argparse.Namespace로 추론된다."""
    src = """
    import argparse

    def process(ns):
        pass

    def main():
        parser = argparse.ArgumentParser()
        ns = parser.parse_args()
        process(ns)
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "process")]
    results = engine.infer_from_callsites(func)
    r = _result_for(results, "ns")
    assert r is not None, "ns 추론 결과 없음"
    assert r.inferred_type == "argparse.Namespace"


def test_parse_args_return_propagates_keyword_arg() -> None:
    """키워드 인자로 전달해도 argparse.Namespace가 전파된다."""
    src = """
    import argparse

    def process(ns):
        pass

    def main():
        parser = argparse.ArgumentParser()
        result = parser.parse_args()
        process(ns=result)
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "process")]
    results = engine.infer_from_callsites(func)
    r = _result_for(results, "ns")
    assert r is not None
    assert r.inferred_type == "argparse.Namespace"


def test_return_override_not_applied_to_unregistered_method() -> None:
    """오버라이드 미등록 메서드의 return type은 override 안 됨."""
    assert ("argparse.ArgumentParser", "add_argument") not in _EXTERNAL_RETURN_OVERRIDES


def test_get_origin_get_args_type_override_skipped_after_lenient_issubclass_guard() -> None:
    src = """
    from typing import Union, get_args, get_origin
    from types import UnionType

    class UploadFile: ...

    def lenient_issubclass(cls, class_or_tuple):
        return False

    def is_uploadfile_or_nonable_uploadfile_annotation(annotation):
        if lenient_issubclass(annotation, UploadFile):
            return True
        origin = get_origin(annotation)
        if origin is Union or origin is UnionType:
            for arg in get_args(annotation):
                if lenient_issubclass(arg, UploadFile):
                    return True
        return False
    """
    results = _infer_external(src, "is_uploadfile_or_nonable_uploadfile_annotation")

    assert _result_for(results, "annotation") is None


def test_typing_cast_string_type_flows_to_internal_callee() -> None:
    src = """
    from typing import cast

    class Dependency: ...
    class VCSDependency(Dependency): ...

    class Provider:
        def complete_package(self, dependency: Dependency):
            dependency = cast("VCSDependency", dependency)
            return self._search_for_vcs(dependency)

        def _search_for_vcs(self, dependency):
            pass
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "Provider._search_for_vcs")]
    results = engine.infer_from_callsites(func)
    r = _result_for(results, "dependency")
    assert r is not None
    assert r.inferred_type == "VCSDependency"


def test_bisect_supports_rich_comparison_typevar_is_filtered() -> None:
    src = """
    from bisect import bisect_left
    from bisect import bisect_right

    class MergeIntervals:
        def __init__(self):
            self._left = []
            self._right = []

        def minimal_intervals_covering(self, start, end):
            left = bisect_left(self._right, start)
            right = bisect_right(self._left, end)
            return left, right
    """
    results = _infer_external(src, "MergeIntervals.minimal_intervals_covering")
    assert _result_for(results, "start") is None
    assert _result_for(results, "end") is None


def test_unresolved_stub_generic_names_are_filtered_automatically() -> None:
    engine, _ = _make_engine("def f(x): pass")
    results = engine._build_results(
        {"x": ["Iterator[_KT]", "SupportsRichComparisonT"]},
        source="from_external_callees",
        context_module="mymod",
    )
    assert results == []


def test_local_type_alias_with_t_suffix_is_not_filtered_as_stub_generic() -> None:
    src = """
    PatchesT = tuple[tuple[str, object], ...]

    def f(x):
        pass
    """
    engine, _ = _make_engine(src)
    results = engine._build_results(
        {"x": ["PatchesT"]},
        source="from_external_callees",
        context_module="mymod",
    )
    r = _result_for(results, "x")
    assert r is not None
    assert r.inferred_type == "PatchesT"


def test_pipeline_workers_preserve_bare_imported_external_return_cache() -> None:
    src = """
    from packaging.utils import canonicalize_name

    class Repo:
        def get_release_info(self, name):
            pass

        def package(self, name: str):
            return self.get_release_info(canonicalize_name(name))

    def other(x):
        return x
    """
    mod = cst.parse_module(textwrap.dedent(src))
    pm = PythonModule.from_cst(mod, "mymod")
    proj = PythonProject.from_modules(Path("."), [pm])
    engine, ua = _make_engine(src)
    from type_inference_pipeline import TypeInferencePipeline

    pipe = TypeInferencePipeline(proj, ua=ua, backward_engine=engine)
    target = ProjectPath("mymod", "Repo.get_release_info")
    other = ProjectPath("mymod", "other")
    results = pipe.apply_backward_inference(workers=2, focus={target, other})

    r = _result_for(results[target], "name")
    assert r is not None
    assert r.inferred_type == "NormalizedName"


def test_empty_dict_callsite_blocks_mixed_concrete_annotation() -> None:
    src = """
    class InlineTable: ...

    def inline_table() -> InlineTable:
        return InlineTable()

    def target(specification):
        pass

    def from_empty_dict():
        specification = {}
        target(specification)

    def from_inline_table():
        target(inline_table())
    """
    engine, ua = _make_engine(src)
    func = ua.path2elem[ProjectPath("mymod", "target")]
    results = engine.infer_from_callsites(func)
    direct = [r for r in results if r.param_name == "specification" and not r.hint_only]
    assert direct == []
    hint = _result_for(results, "specification")
    assert hint is not None
    assert hint.hint_only
    assert hint.inferred_type == "dict | InlineTable"
