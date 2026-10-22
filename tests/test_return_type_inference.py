"""
BackwardInferenceEngine.infer_return_type / TypeInferencePipeline.apply_return_type_inference 테스트.

Known module calls and conservative structured tuple return inference만 검증.
"""
import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import (
    BackwardInferenceEngine,
    TypeInferencePipeline,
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


def _infer_ret(source: str, func_name: str) -> str | None:
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine.infer_return_type(func)


def _make_pipeline(sources: dict[str, str]) -> TypeInferencePipeline:
    modules = [
        PythonModule.from_cst(cst.parse_module(textwrap.dedent(src)), mname)
        for mname, src in sources.items()
    ]
    proj = PythonProject.from_modules(Path("."), modules)
    return TypeInferencePipeline(proj, initial_annotated={}, use_backward_inference=True)


# ---------------------------------------------------------------------------
# 스킵 케이스
# ---------------------------------------------------------------------------

def test_already_annotated_skipped() -> None:
    """이미 return annotation 있으면 None."""
    src = """
    def f() -> str:
        return "x"
    """
    assert _infer_ret(src, "f") is None


def test_non_generator_skipped() -> None:
    """yield 없는 일반 return → None (pyrefly가 처리)."""
    src = """
    def f():
        return 42
    """
    assert _infer_ret(src, "f") is None

def test_generator_skipped() -> None:
    """generator return은 정적분석에서 annotate하지 않음."""
    src = """
    def f():
        yield 1
    """
    assert _infer_ret(src, "f") is None


def test_stub_body_skipped() -> None:
    """stub body → None."""
    src = """
    def f():
        ...
    """
    assert _infer_ret(src, "f") is None


def test_tuple_return_from_known_calls_and_locals() -> None:
    src = """
    import configparser
    import os.path

    def load_config(config, isolated=False):
        pwd = os.path.abspath(".")
        if isolated:
            return configparser.RawConfigParser(), pwd
        cfg = configparser.RawConfigParser()
        if config is not None:
            cfg_dir = os.path.dirname(config)
        else:
            cfg_dir = pwd
        return cfg, cfg_dir
    """
    assert _infer_ret(src, "load_config") == "tuple[configparser.RawConfigParser, str]"

def test_tuple_return_with_never_skipped() -> None:
    src = """
    def f():
        xs = []
        ys = []
        return xs, ys
    """
    assert _infer_ret(src, "f") is None


# ---------------------------------------------------------------------------
# apply_return_type_inference (TypeInferencePipeline)
# ---------------------------------------------------------------------------

def test_pipeline_infers_known_calls_and_skips_generators() -> None:
    """known-call return은 추론하고 generator / 일반 scalar return은 스킵."""
    pipeline = _make_pipeline({
        "mymod": """
        import ast
        def gen():
            yield 1

        def regular():
            return "ok"

        def parse_src(src):
            return ast.parse(src)
        """,
    })
    results = pipeline.apply_return_type_inference()
    assert ProjectPath("mymod", "gen") not in results
    assert ProjectPath("mymod", "regular") not in results
    assert results[ProjectPath("mymod", "parse_src")] == "ast.AST"


def test_pipeline_skips_already_annotated() -> None:
    """이미 annotation 있는 함수는 결과에 없음."""
    pipeline = _make_pipeline({
        "mymod": """
        def foo() -> str:
            yield 1
        """,
    })
    results = pipeline.apply_return_type_inference()
    assert ProjectPath("mymod", "foo") not in results


def test_project_subtype_union_simplification_for_internal_classes() -> None:
    pipeline = _make_pipeline({
        "pkg.grammar": """
        class Grammar:
            pass
        """,
        "pkg.pgen": """
        from pkg import grammar

        class PgenGrammar(grammar.Grammar):
            pass
        """,
        "pkg.driver": """
        from pkg.grammar import Grammar
        from pkg.pgen import PgenGrammar
        """,
    })

    assert (
        pipeline._backward._simplify_project_subtype_union(
            "Grammar | PgenGrammar", "pkg.driver"
        )
        == "Grammar"
    )
    assert (
        pipeline._backward._simplify_project_subtype_union(
            "pkg.grammar.Grammar | pkg.pgen.PgenGrammar", "pkg.driver"
        )
        == "pkg.grammar.Grammar"
    )
