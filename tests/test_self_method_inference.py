"""
self.method() 호출에 대한 backward inference 테스트.

수정 전: _resolve_call_expr가 <attr>.method_name 을 resolve 못해 self.method() 호출 무시.
수정 후: class_path를 이용해 ClassName.method_name 으로 재시도.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import BackwardInferenceEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(source: str, module: str = "mymod") -> tuple[UsageAnalysis, BackwardInferenceEngine]:
    tmp = Path("/tmp/_test_self_infer.py")
    tmp.write_text(textwrap.dedent(source), encoding="utf-8")
    import libcst as cst
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, module)
    proj = PythonProject.from_modules(tmp.parent, [pm])
    ua = UsageAnalysis(proj)
    engine = BackwardInferenceEngine(ua, annotated_sigs={})
    return ua, engine


def _infer(source: str, func_path: str, module: str = "mymod") -> dict[str, str]:
    """func_path에 대해 backward inference를 실행하고 {param: inferred_type} 반환."""
    ua, engine = _make_engine(source, module)
    pp = ProjectPath(module, func_path)
    func = ua.path2elem.get(pp)
    assert func is not None, f"function not found: {func_path}"
    results = engine.infer(func)
    return {r.param_name: r.inferred_type for r in results if not r.hint_only}


# ---------------------------------------------------------------------------
# 1. infer_from_callees: self.method(param) — callee가 annotated
# ---------------------------------------------------------------------------

class TestInferFromCalleesViaSelf:
    def test_basic_self_method_callee(self) -> None:
        """self._check(x: int) 를 호출하면 x의 타입이 int로 추론되어야 함."""
        src = """
        class Foo:
            def _check(self, value: int) -> bool: ...

            def process(self, x):
                self._check(x)
        """
        result = _infer(src, "Foo.process")
        assert result.get("x") == "int", f"got {result}"

    def test_self_method_callee_multiple_params(self) -> None:
        """self._validate(a, b) — 여러 파라미터 동시 추론."""
        src = """
        class Bar:
            def _validate(self, name: str, count: int) -> None: ...

            def run(self, a, b):
                self._validate(a, b)
        """
        result = _infer(src, "Bar.run")
        assert result.get("a") == "str", f"got {result}"
        assert result.get("b") == "int", f"got {result}"

    def test_self_method_callee_with_known_param(self) -> None:
        """callee의 파라미터 중 하나만 추론 대상인 경우."""
        src = """
        class Retry:
            def _is_error(self, error: Exception) -> bool: ...

            def increment(self, error):
                if self._is_error(error):
                    pass
        """
        result = _infer(src, "Retry.increment")
        assert result.get("error") == "Exception", f"got {result}"

    def test_self_method_unannotated_callee_not_used(self) -> None:
        """callee에 annotation이 없으면 추론하지 않아야 함."""
        src = """
        class Baz:
            def _helper(self, x): ...

            def work(self, val):
                self._helper(val)
        """
        result = _infer(src, "Baz.work")
        assert "val" not in result, f"should not infer from unannotated callee, got {result}"


# ---------------------------------------------------------------------------
# 2. infer_from_callsites: self.method(arg)를 호출하는 쪽에서 추론
# ---------------------------------------------------------------------------

class TestInferFromCallsitesViaSelf:
    def test_callsite_passes_typed_param(self) -> None:
        """caller가 self.target(typed_val)을 호출 → target의 파라미터 타입 추론."""
        src = """
        class Engine:
            def _process(self, data):
                pass

            def run(self, items: list) -> None:
                for item in items:
                    self._process(item)
        """
        ua, engine = _make_engine(src)
        pp = ProjectPath("mymod", "Engine._process")
        func = ua.path2elem.get(pp)
        assert func is not None
        results = engine.infer(func)
        # callsite에서 item (list element) → Any에 가까우므로 결과 없을 수 있음
        # 핵심: resolve 자체가 되어야 함 (오류 없이 실행)

    def test_callsite_direct_typed_arg(self) -> None:
        """caller에서 typed param을 직접 self.target에 전달."""
        src = """
        class Handler:
            def _handle(self, msg):
                pass

            def dispatch(self, msg: str) -> None:
                self._handle(msg)
        """
        ua, engine = _make_engine(src)
        pp = ProjectPath("mymod", "Handler._handle")
        func = ua.path2elem.get(pp)
        assert func is not None
        results = engine.infer(func)
        param_map = {r.param_name: r.inferred_type for r in results if not r.hint_only}
        assert param_map.get("msg") == "str", f"got {param_map}"


# ---------------------------------------------------------------------------
# 3. _compute_blocked_params: self.method()가 unannotated → blocked 처리
# ---------------------------------------------------------------------------

class TestBlockedParamsViaSelf:
    def test_self_unannotated_callee_blocks_param(self) -> None:
        """unannotated self.method(param)으로 param이 흘러가면 차단되어야 함 (public func)."""
        src = """
        class Processor:
            def _sink(self, val): ...  # unannotated

            def transform(self, x):   # public
                self._sink(x)
        """
        result = _infer(src, "Processor.transform")
        # public + param이 unannotated callee로 흘러감 → 차단 → LLM으로 넘어가야 함
        assert "x" not in result, f"should be blocked, got {result}"

    def test_self_annotated_callee_not_blocked(self) -> None:
        """annotated self.method(param) → 차단 안 되고 타입 달려야 함."""
        src = """
        class Processor:
            def _sink(self, val: bytes) -> None: ...

            def transform(self, x):
                self._sink(x)
        """
        result = _infer(src, "Processor.transform")
        assert result.get("x") == "bytes", f"got {result}"


# ---------------------------------------------------------------------------
# 4. 클래스 생성자 호출 ClassName(args): __init__ 파라미터로부터 추론
# ---------------------------------------------------------------------------

class TestInferFromConstructorCall:
    def test_constructor_call_infers_param(self) -> None:
        """ClassName(x) 호출 시 __init__ annotation으로부터 x 타입 추론."""
        src = """
        class Connection:
            def __init__(self, sock: bytes, timeout: int) -> None: ...

        def make_conn(sock, timeout):
            return Connection(sock, timeout)
        """
        result = _infer(src, "make_conn")
        assert result.get("sock") == "bytes", f"got {result}"
        assert result.get("timeout") == "int", f"got {result}"

    def test_constructor_call_keyword_arg(self) -> None:
        """ClassName(param=x) 키워드 인자도 추론."""
        src = """
        class Request:
            def __init__(self, url: str, timeout: float = 30.0) -> None: ...

        def send(endpoint):
            return Request(url=endpoint)
        """
        result = _infer(src, "send")
        assert result.get("endpoint") == "str", f"got {result}"

    def test_constructor_unannotated_init_not_inferred(self) -> None:
        """__init__에 annotation이 없으면 추론하지 않아야 함."""
        src = """
        class Raw:
            def __init__(self, val): ...

        def wrap(x):
            return Raw(x)
        """
        result = _infer(src, "wrap")
        assert "x" not in result, f"should not infer from unannotated __init__, got {result}"

    def test_constructor_blocked_when_unannotated(self) -> None:
        """unannotated __init__ + public func → param 차단."""
        src = """
        class Sink:
            def __init__(self, data): ...

        def process(data):
            Sink(data)
        """
        result = _infer(src, "process")
        assert "data" not in result, f"should be blocked by unannotated __init__, got {result}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_member_type_heuristic_keeps_single_callee_type() -> None:
    src = """
    class Credential:
        username: str | None = None

    class Keyring:
        def _store(self, username: str) -> None: ...

        def set_password(self, username):
            self._store(username)
    """
    result = _infer(src, "Keyring.set_password")
    assert result.get("username") == "str", f"got {result}"


def test_member_type_heuristic_keeps_single_external_callee_type() -> None:
    src = """
    import dataclasses

    @dataclasses.dataclass
    class Credential:
        username: str | None = None

    class Keyring:
        def get_password(self, name, username):
            import keyring
            return keyring.get_password(name, username)
    """
    result = _infer(src, "Keyring.get_password")
    assert result.get("username") == "str", f"got {result}"

def test_member_type_heuristic_skips_classmethod() -> None:
    src = """
    class ColorTriplet: ...

    class Color:
        triplet: ColorTriplet | None = None

        @classmethod
        def from_triplet(cls, triplet):
            return cls()

    def caller(value: ColorTriplet) -> None:
        Color.from_triplet(value)
    """
    result = _infer(src, "Color.from_triplet")
    assert result.get("triplet") == "ColorTriplet", f"got {result}"
