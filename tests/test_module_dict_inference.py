"""
Module dict tracking 테스트.

{'key': module, ...} 형태의 dict에서:
- sentinel 감지
- subscript 타입 전파 (forward inference)
- infer_from_callsites backward propagation (동일 모듈 / cross-module import)
"""
import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import (
    BackwardInferenceEngine,
    BackwardInferenceResult,
    _MODULE_DICT_SENTINEL,
    _LocalInferrer,
    _scan_module_dict_assignments,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine_multi(sources: dict[str, str]) -> tuple[BackwardInferenceEngine, UsageAnalysis]:
    modules = [
        PythonModule.from_cst(cst.parse_module(textwrap.dedent(src)), mname)
        for mname, src in sources.items()
    ]
    proj = PythonProject.from_modules(Path("."), modules)
    ua = UsageAnalysis(proj)
    return BackwardInferenceEngine(ua, annotated_sigs={}), ua


def _infer_callsites_multi(
    sources: dict[str, str], module: str, func_name: str
) -> list[BackwardInferenceResult]:
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath(module, func_name)]
    return engine.infer_from_callsites(func)


# ---------------------------------------------------------------------------
# 1. Sentinel 감지
# ---------------------------------------------------------------------------

def test_module_dict_sentinel_detected() -> None:
    """모든 value가 project 모듈인 dict → sentinel 감지."""
    sources = {
        "langs.mod_a": "def install(prefix, version): ...",
        "langs.mod_b": "def install(prefix, version): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a, mod_b
            handlers = {'a': mod_a, 'b': mod_b}
        """),
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["registry"]
    assert "handlers" in ma.module_dict_map
    sentinel = ma.module_dict_map["handlers"]
    assert sentinel.startswith(_MODULE_DICT_SENTINEL)
    assert "langs.mod_a" in sentinel
    assert "langs.mod_b" in sentinel


def test_module_dict_sentinel_not_detected_for_mixed_values() -> None:
    """value 중 모듈이 아닌 것이 하나라도 있으면 sentinel 없음 → 일반 dict."""
    sources = {
        "langs.mod_a": "def install(prefix): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a
            handlers = {'a': mod_a, 'b': 'not_a_module'}
        """),
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["registry"]
    assert "handlers" not in ma.module_dict_map


def test_module_dict_sentinel_not_detected_for_empty_dict() -> None:
    """빈 dict → sentinel 없음."""
    sources = {
        "registry": "handlers = {}",
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["registry"]
    assert "handlers" not in ma.module_dict_map


# ---------------------------------------------------------------------------
# 2. Forward inference (subscript 타입 전파)
# ---------------------------------------------------------------------------

def test_module_dict_forward_subscript_gives_sentinel() -> None:
    """`lang = handlers[x]` → lang의 타입이 sentinel."""
    sources = {
        "langs.mod_a": "def install(prefix, version): ...",
        "langs.mod_b": "def install(prefix, version): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a, mod_b
            handlers = {'a': mod_a, 'b': mod_b}
        """),
        "caller": textwrap.dedent("""\
            from registry import handlers

            def run(name, prefix, version):
                lang = handlers[name]
                lang.install(prefix, version)
        """),
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["caller"]
    func = ua.path2elem[ProjectPath("caller", "run")]
    inferrer = _LocalInferrer(func, {}, ua, ma, "caller", engine._resolve_call_expr)
    lang_type = inferrer._vars.get("lang")
    assert lang_type is not None
    assert lang_type.startswith(_MODULE_DICT_SENTINEL)
    assert "langs.mod_a" in lang_type
    assert "langs.mod_b" in lang_type


def test_module_dict_local_definition_forward() -> None:
    """같은 모듈에서 정의된 module dict도 forward inference에 반영."""
    sources = {
        "langs.mod_a": "def process(data): ...",
        "langs.mod_b": "def process(data): ...",
        "mymod": textwrap.dedent("""\
            from langs import mod_a, mod_b

            handlers = {'a': mod_a, 'b': mod_b}

            def run(key, data):
                h = handlers[key]
                h.process(data)
        """),
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["mymod"]
    func = ua.path2elem[ProjectPath("mymod", "run")]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)
    h_type = inferrer._vars.get("h")
    assert h_type is not None and h_type.startswith(_MODULE_DICT_SENTINEL)


# ---------------------------------------------------------------------------
# 3. Backward inference — 동일 모듈 caller
# ---------------------------------------------------------------------------

def test_module_dict_callsites_same_module() -> None:
    """`lang = handlers[x]; lang.install(prefix, version)` → install 파라미터 추론."""
    sources = {
        "langs.mod_a": "def install(prefix, version): ...",
        "langs.mod_b": "def install(prefix, version): ...",
        "mymod": textwrap.dedent("""\
            from langs import mod_a, mod_b

            handlers = {'a': mod_a, 'b': mod_b}

            def run(name, prefix: str, version: str):
                lang = handlers[name]
                lang.install(prefix, version)
        """),
    }
    # mod_a.install의 prefix, version이 str로 추론돼야 함
    results_a = _infer_callsites_multi(sources, "langs.mod_a", "install")
    types_a = {r.param_name: r.inferred_type for r in results_a}
    assert types_a.get("prefix") == "str"
    assert types_a.get("version") == "str"

    # mod_b.install도 동일
    results_b = _infer_callsites_multi(sources, "langs.mod_b", "install")
    types_b = {r.param_name: r.inferred_type for r in results_b}
    assert types_b.get("prefix") == "str"
    assert types_b.get("version") == "str"


def test_module_dict_callsites_all_modules_get_same_type() -> None:
    """dict에 속한 모든 모듈의 같은 메서드에 동일한 타입이 전파됨."""
    sources = {
        f"langs.mod_{c}": f"def run(path): ..."
        for c in "abcd"
    }
    sources["registry"] = textwrap.dedent("""\
        from langs import mod_a, mod_b, mod_c, mod_d
        handlers = {'a': mod_a, 'b': mod_b, 'c': mod_c, 'd': mod_d}
    """)
    sources["caller"] = textwrap.dedent("""\
        from registry import handlers

        def dispatch(name, path: str):
            h = handlers[name]
            h.run(path)
    """)
    for c in "abcd":
        results = _infer_callsites_multi(sources, f"langs.mod_{c}", "run")
        types = {r.param_name: r.inferred_type for r in results}
        assert types.get("path") == "str", f"mod_{c}.run.path should be str"


# ---------------------------------------------------------------------------
# 4. Backward inference — cross-module import
# ---------------------------------------------------------------------------

def test_module_dict_callsites_cross_module_import() -> None:
    """registry에서 정의된 dict를 caller에서 import해 쓰는 경우."""
    sources = {
        "langs.mod_a": "def install(prefix, version): ...",
        "langs.mod_b": "def install(prefix, version): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a, mod_b
            handlers = {'a': mod_a, 'b': mod_b}
        """),
        "caller": textwrap.dedent("""\
            from registry import handlers

            def run(name, prefix: str, version: str):
                lang = handlers[name]
                lang.install(prefix, version)
        """),
    }
    results = _infer_callsites_multi(sources, "langs.mod_a", "install")
    types = {r.param_name: r.inferred_type for r in results}
    assert types.get("prefix") == "str"
    assert types.get("version") == "str"


def test_module_dict_callsites_keyword_args() -> None:
    """keyword argument로 전달되는 경우도 추론됨."""
    sources = {
        "langs.mod_a": "def install(prefix, version, extra=None): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a
            handlers = {'a': mod_a}
        """),
        "caller": textwrap.dedent("""\
            from registry import handlers

            def run(name, p: str, v: str):
                lang = handlers[name]
                lang.install(prefix=p, version=v)
        """),
    }
    results = _infer_callsites_multi(sources, "langs.mod_a", "install")
    types = {r.param_name: r.inferred_type for r in results}
    assert types.get("prefix") == "str"
    assert types.get("version") == "str"


# ---------------------------------------------------------------------------
# 5. Edge case: module dict 아닌 경우 기존 동작 유지
# ---------------------------------------------------------------------------

def test_regular_dict_subscript_unchanged() -> None:
    """일반 dict는 module dict로 감지되지 않고 기존 동작 유지."""
    sources = {
        "mymod": textwrap.dedent("""\
            def run(key):
                d = {'a': 1, 'b': 2}
                return d[key]
        """),
    }
    engine, ua = _make_engine_multi(sources)
    ma = ua.mod2analysis["mymod"]
    assert "d" not in ma.module_dict_map


def test_effective_dict_map_includes_imported_dicts() -> None:
    """_effective_dict_maps에 import된 module dict도 포함됨."""
    sources = {
        "langs.mod_a": "def install(prefix): ...",
        "registry": textwrap.dedent("""\
            from langs import mod_a
            handlers = {'a': mod_a}
        """),
        "caller": textwrap.dedent("""\
            from registry import handlers

            def run(name, prefix: str):
                lang = handlers[name]
                lang.install(prefix)
        """),
    }
    engine, ua = _make_engine_multi(sources)
    # caller의 effective dict map에 handlers가 포함돼야 함
    eff = engine._effective_dict_maps.get("caller", {})
    assert "handlers" in eff
    assert eff["handlers"].startswith(_MODULE_DICT_SENTINEL)
