"""
BackwardInferenceEngine.infer_from_callees 테스트.

주요 케이스:
- annotation 없는 callee에 파라미터가 넘어가면 해당 파라미터 추론 차단
- 모든 callee가 known이면 정상 추론
- 모든 callee가 known이고 타입이 다르면 union
"""
import textwrap
from pathlib import Path

import libcst as cst
import pytest

from usage_analysis import ProjectPath, PythonModule, PythonProject, UsageAnalysis
from type_inference_pipeline import BackwardInferenceEngine, BackwardInferenceResult, TypeInferencePipeline, _LocalInferrer, _intersect_callee_constraints, _is_complex_tuple_return, _is_useless_tuple_return, _merge_results, _simplify_union
from run_type_inference import _is_complex_pyrefly_return


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(source: str) -> tuple[BackwardInferenceEngine, "UsageAnalysis"]:
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, "mymod")
    proj = PythonProject.from_modules(Path("."), [pm])
    ua = UsageAnalysis(proj)
    return BackwardInferenceEngine(ua, annotated_sigs={}), ua


def _infer_callees(source: str, func_name: str) -> list[BackwardInferenceResult]:
    """단일 모듈 소스에서 func_name 함수의 infer_from_callees 결과 반환."""
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine.infer_from_callees(func)


def _make_engine_multi(sources: dict[str, str]) -> tuple[BackwardInferenceEngine, "UsageAnalysis"]:
    """여러 모듈로 이루어진 프로젝트 엔진 생성."""
    modules = [
        PythonModule.from_cst(cst.parse_module(textwrap.dedent(src)), mname)
        for mname, src in sources.items()
    ]
    proj = PythonProject.from_modules(Path("."), modules)
    ua = UsageAnalysis(proj)
    return BackwardInferenceEngine(ua, annotated_sigs={}), ua


def _infer_callsites(source: str, func_name: str) -> list[BackwardInferenceResult]:
    """단일 모듈 소스에서 func_name 함수의 infer_from_callsites 결과 반환."""
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine.infer_from_callsites(func)


def _none_defaults(source: str, func_name: str) -> set[str]:
    """_none_default_params 결과 반환 (default=None인 파라미터 집합)."""
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine._none_default_params(func)


def _infer_all(source: str, func_name: str) -> list[BackwardInferenceResult]:
    """infer() 전체 결과 반환 (callees + callsites + defaults 병합)."""
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", func_name)]
    return engine.infer(func)


def _param_map(results: list[BackwardInferenceResult]) -> dict[str, BackwardInferenceResult]:
    return {r.param_name: r for r in results if not r.hint_only}


def test_complex_tuple_filter_ignores_pure_none_elements() -> None:
    assert not _is_complex_tuple_return("tuple[int, bytes, None]")
    assert not _is_complex_tuple_return("tuple[int, bytes, NoneType]")
    assert _is_complex_tuple_return("tuple[int, bytes, str]")


def test_unknown_intersection_keeps_opposite_concrete_type() -> None:
    assert _intersect_callee_constraints([{"Unknown"}, {"B"}]) == {"B"}
    assert _intersect_callee_constraints([{"A", "Unknown"}, {"A", "B"}]) == {"A", "B"}


def test_self_mapping_key_lower_infers_param_from_mapping_key_type() -> None:
    source = """
        from typing import MutableMapping

        class HTTPHeaderDict:
            _container: MutableMapping[str, list[str]]

            def __getitem__(self, key):
                val = self._container[key.lower()]
                return ", ".join(val[1:])

            def __delitem__(self, key):
                del self._container[key.lower()]
    """
    get_results = _param_map(_infer_all(source, "HTTPHeaderDict.__getitem__"))
    del_results = _param_map(_infer_all(source, "HTTPHeaderDict.__delitem__"))

    assert get_results["key"].inferred_type == "str"
    assert "from_self_mapping_key" in get_results["key"].source
    assert del_results["key"].inferred_type == "str"
    assert "from_self_mapping_key" in del_results["key"].source


def test_lower_without_mapping_key_annotation_does_not_infer_str() -> None:
    source = """
        class C:
            def f(self, key):
                return key.lower()
    """
    assert "key" not in _param_map(_infer_all(source, "C.f"))


def test_useless_tuple_filter_rejects_all_none_elements_from_three_slots() -> None:
    assert _is_useless_tuple_return("tuple[None, None, None]")
    assert _is_useless_tuple_return("tuple[None, None, None, None]")
    assert not _is_useless_tuple_return("tuple[NoneType, type(None)]")
    assert not _is_useless_tuple_return("tuple[int, bytes, None]")
    assert not _is_useless_tuple_return("tuple[None, ...]")


def test_backward_results_drop_top_level_self_type() -> None:
    engine, _ = _make_engine("")
    assert engine._build_results(
        {"style": ["Self"]}, source="from_callsites"
    ) == []
    results = engine._build_results(
        {"style": ["str | Self"]}, source="from_callsites"
    )
    assert len(results) == 1
    assert results[0].inferred_type == "str"


def test_build_results_rerenders_dotted_alias_to_target_local_alias() -> None:
    engine, _ = _make_engine("""
    import typing

    _TYPE_SOCKET_OPTIONS = typing.List[typing.Tuple[int, int, typing.Union[int, bytes]]]

    def create_connection(socket_options=None):
        pass
    """)
    results = engine._build_results(
        {"socket_options": ["connection._TYPE_SOCKET_OPTIONS | None"]},
        source="from_callsites",
        context_module="mymod",
    )
    assert len(results) == 1
    assert results[0].inferred_type == "_TYPE_SOCKET_OPTIONS | None"


def test_concrete_classmethod_self_return_becomes_class_name_for_callsite() -> None:
    source = """
    from typing import Self

    class Style:
        @classmethod
        def from_meta(cls, meta) -> Self:
            return cls()

    class Text:
        def stylize(self, style):
            pass

        def on(self, meta):
            self.stylize(Style.from_meta(meta))
    """
    pm = _param_map(_infer_callsites(source, "Text.stylize"))
    assert pm["style"].inferred_type == "Style"


def test_classmethod_cls_constructor_enables_callee_flow_to_param() -> None:
    source = """
    class Style:
        pass

    StyleType = str | Style

    class Text:
        @classmethod
        def styled(cls, style=""):
            styled_text = cls()
            styled_text.stylize(style)
            return styled_text

        def stylize(self, style: StyleType):
            pass
    """
    pm = _param_map(_infer_all(source, "Text.styled"))
    assert pm["style"].inferred_type == "StyleType"


def test_try_except_constructor_branches_merge_and_collapse_to_common_executor() -> None:
    source = """
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    def target(executor):
        pass

    def caller(workers):
        try:
            executor = ProcessPoolExecutor(max_workers=workers)
        except OSError:
            executor = ThreadPoolExecutor(max_workers=1)
        target(executor)
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert pm["executor"].inferred_type == "concurrent.futures.Executor"


def test_pyrefly_complex_return_filter_ignores_pure_none_elements() -> None:
    assert not _is_complex_pyrefly_return("tuple[int, bytes, None]")
    assert not _is_complex_pyrefly_return("tuple[int, bytes, NoneType]")
    assert _is_complex_pyrefly_return("tuple[int, bytes, str]")


def test_simplify_union_collapses_sibling_exceptions_to_exception() -> None:
    assert _simplify_union("SyntaxError | tokenize.TokenError") == "Exception"
    assert _simplify_union("Union[SyntaxError, tokenize.TokenError]") == "Exception"


def test_simplify_union_collapses_bytearray_into_bytes() -> None:
    assert _simplify_union("bytearray | bytes | str") == "bytes | str"
    assert _simplify_union("Union[bytearray, bytes, str]") == "bytes | str"
    assert _simplify_union("builtins.bytearray | builtins.bytes | str") == "builtins.bytes | str"


def test_simplify_union_collapses_int_into_float_recursively() -> None:
    assert _simplify_union("int | float") == "float"
    assert _simplify_union("Union[int, float, None]") == "float | None"
    assert (
        _simplify_union("tuple[list[int | float | None], None]")
        == "tuple[list[float | None], None]"
    )


# ---------------------------------------------------------------------------
# 기본 케이스: callee 하나, annotation 있음
# ---------------------------------------------------------------------------


def test_function_dispatch_dict_callsite_flows_to_candidate_function() -> None:
    source = """
    from typing import NamedTuple

    class Pattern:
        pass

    class Choice(NamedTuple):
        negate: bool

    def process(pattern: Pattern, filename):
        pass

    def process_negated(pattern: Pattern, filename):
        write_line(filename)

    def write_line(s: str | None = None):
        pass

    FNS = {
        Choice(negate=False): process,
        Choice(negate=True): process_negated,
    }

    def main(filenames: list[str], pattern: Pattern, negate: bool):
        process_fn = FNS[Choice(negate=negate)]
        for filename in filenames:
            process_fn(pattern, filename)
    """
    pm = _param_map(_infer_callsites(source, "process_negated"))
    assert pm["filename"].inferred_type == "str"


def test_dict_comp_subscript_preserves_value_type_for_callsite() -> None:
    source = """
    class Store:
        def select_all_repos(self) -> list[tuple[str, str, str]]:
            return []

        def delete_repo(self, db_repo_name: str, ref: str, path):
            pass

    def gc(store: Store) -> int:
        repos = store.select_all_repos()
        all_repos = {(repo, ref): path for repo, ref, path in repos}
        unused_repos = set(all_repos)
        for db_repo_name, ref in unused_repos:
            store.delete_repo(db_repo_name, ref, all_repos[(db_repo_name, ref)])
        return 0
    """
    pm = _param_map(_infer_callsites(source, "Store.delete_repo"))
    assert pm["path"].inferred_type == "str"


def test_self_attr_from_staticmethod_alias_or_flows_through_tuple_loop() -> None:
    source = """
    def _get_default_directory() -> str:
        return "x"

    class Store:
        get_default_directory = staticmethod(_get_default_directory)

        def __init__(self, directory: str | None = None) -> None:
            self.directory = directory or Store.get_default_directory()

    def rmtree(path):
        pass

    def clean(store: Store) -> int:
        legacy_path = "~/.pre-commit"
        for directory in (store.directory, legacy_path):
            rmtree(directory)
        return 0
    """
    pm = _param_map(_infer_callsites(source, "rmtree"))
    assert pm["path"].inferred_type == "str"


def test_temporary_directory_with_as_infers_str_local() -> None:
    source = """
    import tempfile

    def sink(path: str): ...

    def use_tempdir():
        with tempfile.TemporaryDirectory() as tmp:
            sink(tmp)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "use_tempdir")]
    inferrer = engine._get_local_inferrer(func, ua.mod2analysis["mymod"], "mymod")
    assert any(snapshot.get("tmp") == "str" for snapshot in inferrer._call_vars.values())



def test_default_callable_wrapper_uses_wrapped_function_signature() -> None:
    source = """
    from typing import Any

    class DefaultPlaceholder:
        def __init__(self, value: Any) -> None:
            self.value = value

    def Default(value: Any) -> DefaultPlaceholder:
        return DefaultPlaceholder(value)

    class APIRoute:
        pass

    def generate_unique_id(route: APIRoute) -> str:
        return "id"

    def add_route(generate_unique_id_function=Default(generate_unique_id)):
        return generate_unique_id_function
    """
    pm = _param_map(_infer_all(source, "add_route"))
    assert pm["generate_unique_id_function"].inferred_type == "Callable[[APIRoute], str]"
    assert pm["generate_unique_id_function"].source == "from_default_callable"


def test_default_placeholder_is_preserved_when_body_checks_it() -> None:
    source = """
    from typing import Any

    class DefaultPlaceholder:
        def __init__(self, value: Any) -> None:
            self.value = value

    def Default(value: Any) -> DefaultPlaceholder:
        return DefaultPlaceholder(value)

    class APIRoute:
        pass

    def generate_unique_id(route: APIRoute) -> str:
        return "id"

    def add_route(generate_unique_id_function=Default(generate_unique_id)):
        if isinstance(generate_unique_id_function, DefaultPlaceholder):
            generate_unique_id_function = generate_unique_id_function.value
        return generate_unique_id_function
    """
    pm = _param_map(_infer_all(source, "add_route"))
    assert set(pm["generate_unique_id_function"].inferred_type.split(" | ")) == {
        "Callable[[APIRoute], str]",
        "DefaultPlaceholder",
    }


def test_class_object_default_infers_type_of_class() -> None:
    source = """
    class BaseConfig:
        pass

    def create_response_field(model_config=BaseConfig):
        return model_config
    """
    results = _infer_all(source, "create_response_field")
    pm = _param_map(results)
    assert pm["model_config"].inferred_type == "type[BaseConfig]"


def test_imported_class_object_default_infers_type_of_class() -> None:
    sources = {
        "compat": """
        class BaseConfig:
            pass
        """,
        "utils": """
        from compat import BaseConfig

        def create_response_field(model_config=BaseConfig):
            return model_config
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("utils", "create_response_field")]
    results = engine.infer(func)
    pm = _param_map(results)
    assert pm["model_config"].inferred_type == "type[BaseConfig]"

def test_single_known_callee_infers_type() -> None:
    source = """
    def foo(x: int): ...
    def goo(z):
        foo(z)
    """
    results = _infer_callees(source, "goo")
    pm = _param_map(results)
    assert "z" in pm
    assert pm["z"].inferred_type == "int"
    assert not pm["z"].is_union


def test_super_init_callee_annotation_flows_to_child_init_param() -> None:
    source = """
    class Scaffold:
        def __init__(self, import_name: str, root_path: str | None = None) -> None:
            self.import_name = import_name
            self.root_path = root_path

    class App(Scaffold):
        def __init__(self, import_name, root_path=None):
            super().__init__(import_name=import_name, root_path=root_path)
    """
    results = _infer_all(source, "App.__init__")
    pm = _param_map(results)

    assert pm["import_name"].inferred_type == "str"
    assert set(pm["root_path"].inferred_type.split(" | ")) == {"str", "None"}


def test_external_super_method_drops_unbound_self_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    source = """
    from starlette.applications import Starlette

    class FastAPI(Starlette):
        async def __call__(self, scope, receive, send):
            await super().__call__(scope, receive, send)
    """

    def fake_jedi_get_params(src: str, line: int, col: int, n_args: int = 0):
        return {
            "self": "starlette.applications.Starlette",
            "scope": "starlette.types.Scope",
            "receive": "starlette.types.Receive",
            "send": "starlette.types.Send",
        }

    import type_inference_pipeline as tip

    monkeypatch.setattr(tip, "_jedi_get_params", fake_jedi_get_params)
    results = _infer_all(source, "FastAPI.__call__")
    pm = _param_map(results)

    assert pm["scope"].inferred_type == "starlette.types.Scope"
    assert pm["receive"].inferred_type == "starlette.types.Receive"
    assert pm["send"].inferred_type == "starlette.types.Send"


def test_return_to_self_attr_reader_and_callee_become_neighbors() -> None:
    source = """
    def make_field() -> str | None:
        return None

    def consume(body_field):
        pass

    class Route:
        def __init__(self):
            self.body_field = make_field()
            self.app = self.get_route_handler()

        def get_route_handler(self):
            return consume(body_field=self.body_field)
    """
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, "mymod")
    proj = PythonProject.from_modules(Path("."), [pm])
    ua = UsageAnalysis(proj)
    pipeline = TypeInferencePipeline(proj, {}, use_backward_inference=True, ua=ua)

    neighbors = pipeline.get_call_neighbors({ProjectPath("mymod", "make_field")})

    assert ProjectPath("mymod", "Route.get_route_handler") in neighbors
    assert ProjectPath("mymod", "consume") in neighbors


def test_base_init_change_focuses_subclass_init() -> None:
    source = """
    class Scaffold:
        def __init__(self, import_name: str, root_path: str | None = None) -> None:
            pass

    class App(Scaffold):
        def __init__(self, import_name, root_path=None):
            super().__init__(import_name=import_name, root_path=root_path)
    """
    mod = cst.parse_module(textwrap.dedent(source))
    pm = PythonModule.from_cst(mod, "mymod")
    proj = PythonProject.from_modules(Path("."), [pm])
    ua = UsageAnalysis(proj)
    pipeline = TypeInferencePipeline(proj, {}, use_backward_inference=True, ua=ua)

    neighbors = pipeline.get_subclass_init_neighbors({ProjectPath("mymod", "Scaffold.__init__")})

    assert ProjectPath("mymod", "App.__init__") in neighbors


# ---------------------------------------------------------------------------
# 핵심 케이스: callee 중 하나가 unknown → 파라미터 추론 차단
# ---------------------------------------------------------------------------

def test_simple_bool_if_unassigned_branch_preserves_callee_constraint() -> None:
    source = """
    from collections.abc import Sequence

    def normalize(xs: Sequence[str] | None) -> list[str]:
        return list(xs)

    def consume(xs: Sequence[str]) -> None:
        pass

    def run(xs, flag: bool):
        if flag:
            jobs = 1
        else:
            xs = normalize(xs)
            jobs = 2
        consume(xs)
    """
    results = _infer_callees(source, "run")
    pm = _param_map(results)

    assert pm["xs"].inferred_type == "Sequence[str]"


def test_unknown_callee_blocks_param_inference() -> None:
    """
    foo는 annotation 있고, hoo는 없을 때:
    z가 hoo에도 넘어가므로 z 추론 불가.
    """
    source = """
    def foo(x: int): ...
    def hoo(x): ...
    def goo(z):
        if b:
            foo(z)
        else:
            hoo(z)
    """
    results = _infer_callees(source, "goo")
    pm = _param_map(results)
    assert "z" not in pm, "hoo annotation 없으므로 z는 추론 불가여야 함"


def test_unknown_callee_blocks_only_affected_param() -> None:
    """
    a는 unknown callee에 넘어가고, b는 known callee에만 넘어갈 때:
    a만 차단되고 b는 정상 추론.
    """
    source = """
    def foo(x: int, y: str): ...
    def hoo(x): ...
    def goo(a, b):
        foo(a, b)
        hoo(a)
    """
    results = _infer_callees(source, "goo")
    pm = _param_map(results)
    assert "a" not in pm, "a는 hoo(unknown)에 넘어가므로 차단"
    assert "b" in pm, "b는 foo(known)에만 넘어가므로 추론 가능"
    assert pm["b"].inferred_type == "str"


# ---------------------------------------------------------------------------
# union 케이스: callee 모두 known, 타입이 다름
# ---------------------------------------------------------------------------


def test_with_open_text_read_tracks_str_local_and_callsite() -> None:
    source = """
    def consume(contents: str): ...

    def main(filename):
        with open(filename, encoding='UTF-8') as f:
            contents = f.read()
        consume(contents)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["f"] == "typing.IO[str]"
    assert inferrer._vars["contents"] == "str"

    target = ua.path2elem[ProjectPath("mymod", "consume")]
    pm = _param_map(engine.infer_from_callsites(target))
    assert pm["contents"].inferred_type == "str"


def test_with_open_binary_read_tracks_bytes_local() -> None:
    source = """
    def main(filename):
        with open(filename, 'rb') as f:
            contents = f.read()
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["f"] == "typing.IO[bytes]"
    assert inferrer._vars["contents"] == "bytes"


def test_sys_stdout_tracks_io_str_local() -> None:
    source = """
    import sys

    def consume(file): ...

    def main():
        stream = sys.stdout
        consume(stream)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["stream"] == "typing.IO[str]"


def test_argparse_store_const_unknown_is_not_inferred() -> None:
    source = """
    import argparse

    def main(argv=None):
        parser = argparse.ArgumentParser()
        parser.add_argument("--ignore-case", action="store_const", const=bytes.lower, default=None)
        args = parser.parse_args(argv)
        return args.ignore_case
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert "ignore_case" not in inferrer._argparse_namespace_attrs["args"]


def test_argparse_type_callable_return_flows_to_namespace_attr() -> None:
    source = """
    import argparse

    def normalize(value: str) -> bytes:
        return value.encode()

    def consume(value: bytes) -> None:
        pass

    def main(argv=None):
        parser = argparse.ArgumentParser()
        parser.add_argument("--pragma", type=normalize)
        args = parser.parse_args(argv)
        consume(args.pragma)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._argparse_namespace_attrs["args"]["pragma"] == "bytes"


def test_argparse_unknown_type_callable_does_not_fallback_to_str() -> None:
    source = """
    import argparse

    def normalize(value):
        return value.encode()

    def main(argv=None):
        parser = argparse.ArgumentParser()
        parser.add_argument("--pragma", type=normalize)
        args = parser.parse_args(argv)
        return args.pragma
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert "pragma" not in inferrer._argparse_namespace_attrs["args"]


def test_argparse_parse_known_args_required_argv_is_sequence_str() -> None:
    source = """
    class options:
        @staticmethod
        def stage1_arg_parser():
            pass

    def parse_args(argv):
        prelim_parser = options.stage1_arg_parser()
        args0, rest = prelim_parser.parse_known_args(argv)
        return rest
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "parse_args")]
    pm = _param_map(engine.infer_from_external_callees(func))

    assert pm["argv"].inferred_type == "Sequence[str]"


def test_argparse_parse_args_none_default_argv_stays_optional_sequence() -> None:
    source = """
    import argparse

    def main(argv=None):
        parser = argparse.ArgumentParser()
        parser.parse_args(argv)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    pm = _param_map(engine.infer_from_external_callees(func))

    assert set(pm["argv"].inferred_type.split(" | ")) == {"Sequence[str]", "None"}


def test_argparse_nargs_star_namespace_attr_flows_to_for_loop_item() -> None:
    source = """
    import argparse

    def fix_filename(filename: str, fix: str) -> bool:
        return True

    def main(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument(
            '-f', '--fix',
            choices=('auto', 'no'),
            default='auto',
        )
        parser.add_argument('filenames', nargs='*')
        args = parser.parse_args(argv)
        for filename in args.filenames:
            fix_filename(filename, args.fix)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    pm = _param_map(engine.infer_from_external_callees(func))

    assert pm["argv"].inferred_type == "Sequence[str]"

    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["args"] == "argparse.Namespace"
    assert inferrer._vars["filename"] == "str"
    assert inferrer.expr(cst.parse_expression("args.filenames")) == "list[str]"
    assert inferrer.expr(cst.parse_expression("args.fix")) == "str"


def test_argparse_nargs_star_with_default_namespace_attr_is_sequence_str() -> None:
    source = """
    import argparse

    def main(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument('--files', nargs='*', default=[])
        args = parser.parse_args(argv)
        return args.files
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.files")) == "Sequence[str]"


def test_all_known_callees_same_type_no_union() -> None:
    source = """
    def foo(x: int): ...
    def hoo(x: int): ...
    def goo(z):
        if b:
            foo(z)
        else:
            hoo(z)
    """
    results = _infer_callees(source, "goo")
    pm = _param_map(results)
    assert "z" in pm
    assert pm["z"].inferred_type == "int"
    assert not pm["z"].is_union


# ---------------------------------------------------------------------------
# 경계 케이스
# ---------------------------------------------------------------------------

def test_no_callees_returns_empty() -> None:
    source = """
    def goo(z):
        x = z + 1
    """
    results = _infer_callees(source, "goo")
    assert _param_map(results) == {}


def test_callee_with_no_params_does_not_block() -> None:
    """파라미터가 아예 없는 callee는 z를 받지 않으므로 차단 대상 아님."""
    source = """
    def foo(x: int): ...
    def side_effect(): ...
    def goo(z):
        foo(z)
        side_effect()
    """
    results = _infer_callees(source, "goo")
    pm = _param_map(results)
    assert "z" in pm
    assert pm["z"].inferred_type == "int"


# ---------------------------------------------------------------------------
# default value 추론
# ---------------------------------------------------------------------------

def test_classmethod_keeps_wider_callee_type_over_narrow_callsite() -> None:
    source = """
    from typing import Union

    class Style:
        pass

    StyleType = Union[str, Style]

    class Text:
        def __init__(self, text):
            pass

        def stylize(self, style: StyleType) -> None:
            pass

        @classmethod
        def styled(cls, text, style=""):
            styled_text = cls(text)
            styled_text.stylize(style)
            return styled_text

    def caller():
        Text.styled("hello", "red")
    """
    pm = _param_map(_infer_all(source, "Text.styled"))
    assert pm["style"].inferred_type == "StyleType"
    assert "from_callees" in pm["style"].source


def test_receiver_encode_alone_does_not_infer_str_param() -> None:
    source = """
    def normalize(pragma):
        return pragma.encode().rstrip()
    """
    pm = _param_map(_infer_all(source, "normalize"))
    assert "pragma" not in pm


def test_receiver_decode_alone_does_not_infer_bytes_param() -> None:
    source = """
    def normalize(raw):
        return raw.decode().rstrip()
    """
    pm = _param_map(_infer_all(source, "normalize"))
    assert "raw" not in pm


def test_receiver_encode_narrows_existing_str_bytes_union() -> None:
    source = """
    def accept(x: str | bytes): ...
    def normalize(pragma):
        accept(pragma)
        return pragma.encode().rstrip()
    """
    pm = _param_map(_infer_all(source, "normalize"))
    assert pm["pragma"].inferred_type == "str"
    assert "from_receiver_method" in pm["pragma"].source


def test_receiver_decode_narrows_existing_str_bytes_union() -> None:
    source = """
    def accept(x: str | bytes): ...
    def normalize(raw):
        accept(raw)
        return raw.decode().rstrip()
    """
    pm = _param_map(_infer_all(source, "normalize"))
    assert pm["raw"].inferred_type == "bytes"
    assert "from_receiver_method" in pm["raw"].source


def test_receiver_translate_narrows_existing_str_unknown_union() -> None:
    source = """
    def strip_control_codes(text, table):
        return text.translate(table)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "strip_control_codes")]
    narrowed = engine._apply_receiver_method_narrowing(
        func,
        [
            BackwardInferenceResult(
                param_name="text",
                inferred_type="str | Unknown",
                is_union=True,
                call_site_count=2,
                source="from_callsites",
                hint_only=True,
            )
        ],
    )
    pm = _param_map(narrowed)
    assert pm["text"].inferred_type == "str"
    assert pm["text"].hint_only is False
    assert "from_receiver_method" in pm["text"].source


def test_explicit_none_guard_widens_merged_direct_type() -> None:
    source = """
    def consume(color_system: str) -> None:
        pass

    class Console:
        def __init__(self, *, color_system="auto"):
            if color_system is None:
                self._color_system = None
            else:
                consume(color_system)
    """
    pm = _param_map(_infer_all(source, "Console.__init__"))
    assert pm["color_system"].inferred_type == "str | None"


def test_keyword_only_none_defaults_are_widened() -> None:
    source = """
    def consume_width(width: int) -> None:
        pass

    class Console:
        def __init__(self, *, width=None):
            consume_width(width)
    """
    pm = _param_map(_infer_all(source, "Console.__init__"))
    assert pm["width"].inferred_type == "int | None"


def test_keyword_only_call_default_blocks_static_inference() -> None:
    source = """
    def consume(highlighter: str) -> None:
        pass

    def make_highlighter():
        return "h"

    class Console:
        def __init__(self, *, highlighter=make_highlighter()):
            consume(highlighter)
    """
    pm = _param_map(_infer_all(source, "Console.__init__"))
    assert "highlighter" not in pm


def test_default_alone_no_annotation() -> None:
    """default value만 있는 파라미터는 annotate하지 않음."""
    source = """
    def goo(z=0): ...
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert "z" not in pm


def test_default_none_alone_no_annotation() -> None:
    """default=None만 있으면 None으로 annotate하지 않음."""
    source = """
    def goo(z=None): ...
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert "z" not in pm



# ---------------------------------------------------------------------------
# None-widening (default=None + callee/callsite 결합)
# ---------------------------------------------------------------------------

def test_callee_with_none_default_widens_to_optional() -> None:
    """callee가 str을 요구하고 default=None이면 str | None으로 widening."""
    source = """
    def foo(x: str): ...
    def goo(z=None):
        foo(z)
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert pm["z"].inferred_type == "str | None"
    assert pm["z"].is_union



def test_callee_no_default_none_no_widening() -> None:
    """default가 None이 아니면 widening 안 함."""
    source = """
    def foo(x: str): ...
    def goo(z=0):
        foo(z)
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert pm["z"].inferred_type == "str"
    assert not pm["z"].is_union


def test_default_blocked_when_callee_unknown() -> None:
    """unknown callee에 z가 넘어가면 default=None이어도 추론 차단."""
    source = """
    def hoo(x): ...
    def goo(z=None):
        hoo(z)
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert "z" not in pm


# ---------------------------------------------------------------------------
# infer_from_callsites: 타입 불명 callsite 차단
# ---------------------------------------------------------------------------

def test_callsite_all_known_infers_type() -> None:
    """모든 callsite에서 타입을 알 수 있으면 정상 추론."""
    source = """
    def foo(x: int):
        goo(x)
    def goo(y): ...
    """
    pm = _param_map(_infer_callsites(source, "goo"))
    assert pm["y"].inferred_type == "int"


def test_callsite_none_widens_concrete_callee_type() -> None:
    source = """
    def accepts_optional_width(width: int | None):
        pass

    class LogRender:
        def __init__(self, level_width=8):
            accepts_optional_width(level_width)

    def caller():
        LogRender(level_width=None)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "LogRender.__init__")]
    pm = _param_map(engine.infer(func))
    assert set(pm["level_width"].inferred_type.split(" | ")) == {"int", "None"}


def test_callsite_except_handler_variable_infers_exception_type() -> None:
    source = """
    def target(e):
        pass

    def caller():
        try:
            risky()
        except OSError as e:
            target(e)
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert pm["e"].inferred_type == "OSError"


def test_callsite_except_handler_inside_try_else_is_seen() -> None:
    source = """
    def target(e):
        pass

    def caller():
        try:
            setup()
        except RuntimeError:
            pass
        else:
            try:
                risky()
            except OSError as e:
                target(e)
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert pm["e"].inferred_type == "OSError"


def test_callsite_exception_type_narrows_broad_callee_constraint() -> None:
    source = """
    def force_bytes(exc: BaseException) -> bytes:
        return b''

    def target(e):
        return force_bytes(e)

    def caller():
        try:
            risky()
        except OSError as e:
            target(e)
    """
    pm = _param_map(_infer_all(source, "target"))
    assert pm["e"].inferred_type == "OSError"


def test_callsite_tuple_addition_preserves_homogeneous_tuple_type() -> None:
    source = """
    def left() -> tuple[str, ...]:
        return ()

    def right() -> tuple[str, ...]:
        return ()

    def target(cmd):
        pass

    def caller():
        cmd = left() + right()
        target(cmd)
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert pm["cmd"].inferred_type == "tuple[str, ...]"


def test_callsite_unknown_arg_blocks_param() -> None:
    """타입을 알 수 없는 callsite가 있으면 해당 파라미터 차단."""
    source = """
    def foo(x: int):
        goo(x)
    def bar(x):
        goo(x)   # x 타입 불명
    def goo(y): ...
    """
    pm = _param_map(_infer_callsites(source, "goo"))
    assert "y" not in pm


def test_callsite_unknown_blocks_only_affected_param() -> None:
    """타입 불명 callsite가 y에만 영향을 주고 z는 정상 추론."""
    source = """
    def foo(x: int, s: str):
        goo(x, s)
    def bar(x):
        goo(x, "hello")   # 첫 번째 인자 타입 불명
    def goo(y, z): ...
    """
    pm = _param_map(_infer_callsites(source, "goo"))
    assert "y" not in pm
    assert pm["z"].inferred_type == "str"


def test_callsite_cross_file_infers_type() -> None:
    """cross-file callsite에서도 타입 추론."""
    sources = {
        "mod_a": """
        from mod_b import goo
        def foo(x: int):
            goo(x)
        """,
        "mod_b": """
        def goo(y): ...
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("mod_b", "goo")]
    pm = _param_map(engine.infer_from_callsites(func))
    assert pm["y"].inferred_type == "int"


def test_callsite_cross_file_unknown_blocks() -> None:
    """cross-file에서 타입 불명 callsite가 있으면 차단."""
    sources = {
        "mod_a": """
        from mod_b import goo
        def foo(x: int):
            goo(x)
        """,
        "mod_c": """
        from mod_b import goo
        def bar(x):
            goo(x)
        """,
        "mod_b": """
        def goo(y): ...
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("mod_b", "goo")]
    pm = _param_map(engine.infer_from_callsites(func))
    assert "y" not in pm


# ---------------------------------------------------------------------------
# infer() 통합: unknown callee가 있으면 callsites 결과도 차단
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# infer() 통합: public vs private 차단 정책
# ---------------------------------------------------------------------------

def test_private_allows_callsite_when_unknown_callee() -> None:
    """private 함수: callsites 결과 있으면 unknown callee가 있어도 annotation."""
    source = """
    def foo(x): ...
    def bar(x: int):
        _goo(x)
    def _goo(y):
        foo(y)
    """
    pm = _param_map(_infer_all(source, "_goo"))
    assert pm["y"].inferred_type == "int"


def test_private_blocks_when_no_callsite_and_unknown_callee() -> None:
    """private 함수라도 callsites 정보 없고 unknown callee면 차단."""
    source = """
    def foo(x): ...
    def _goo(y):
        foo(y)
    """
    pm = _param_map(_infer_all(source, "_goo"))
    assert "y" not in pm


def test_public_annotates_when_all_callees_known() -> None:
    """public 함수: callees 모두 known이면 정상 annotation."""
    source = """
    def foo(x: int): ...
    def bar(x: int):
        goo(x)
    def goo(y):
        foo(y)
    """
    pm = _param_map(_infer_all(source, "goo"))
    assert pm["y"].inferred_type == "int"


# ---------------------------------------------------------------------------
# isinstance 체크에서 타입 추론
# ---------------------------------------------------------------------------

def test_isinstance_infers_param_type() -> None:
    """isinstance(x, int) → x: int 추론."""
    source = """
    def foo(x):
        if isinstance(x, int): ...
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert pm["x"].inferred_type == "int"
    assert pm["x"].source == "from_isinstance"


def test_isinstance_tuple_produces_union() -> None:
    """isinstance(x, (int, str)) → x: int | str 추론."""
    source = """
    def foo(x):
        if isinstance(x, (int, str)): ...
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert set(pm["x"].inferred_type.split(" | ")) == {"int", "str"}


def test_validation_guard_typeerror_reject_infers_input_union() -> None:
    source = """
    def to_bytes(x):
        if isinstance(x, bytes):
            return x
        elif not isinstance(x, str):
            raise TypeError(f"not expecting type {type(x).__name__}")
        return x.encode()
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "to_bytes")]
    pm = _param_map(engine.infer(func))
    assert set(pm["x"].inferred_type.split(" | ")) == {"bytes", "str"}
    assert not pm["x"].hint_only
    assert "from_validation_guard" in pm["x"].source


def test_validation_guard_plain_raise_does_not_infer_negative_reject() -> None:
    source = """
    def foo(x):
        if isinstance(x, bytes):
            return x
        elif not isinstance(x, str):
            raise ValueError("bad")
        return x
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer(func))
    assert "x" not in pm or "str" not in pm["x"].inferred_type.split(" | ")



def test_or_accept_guard_preserves_none_and_isinstance_types() -> None:
    source = """
    from datetime import timedelta

    def make(value):
        if value is None or isinstance(value, timedelta):
            return value
        return timedelta(seconds=value)
    """
    pm = _param_map(_infer_all(source, "make"))
    parts = set(pm["value"].inferred_type.split(" | "))
    assert "None" in parts
    assert "timedelta" in parts
    assert "float" in parts
    assert "from_validation_guard" in pm["value"].source


def test_ifexp_accept_guard_preserves_isinstance_type_with_callsite_type() -> None:
    source = """
    class Splitter:
        pass

    def target(splitter):
        return splitter if isinstance(splitter, Splitter) else str(splitter)

    def caller():
        target("column")
    """
    pm = _param_map(_infer_all(source, "target"))
    parts = set(pm["splitter"].inferred_type.split(" | "))
    assert parts == {"str", "Splitter"}
    assert "from_validation_guard" in pm["splitter"].source


def test_open_return_guard_uses_callsite_remainder_type_when_known() -> None:
    source = """
    def target(x):
        if x is None:
            return 0
        if isinstance(x, str):
            return 1
        return x

    def caller():
        target(3)
    """
    pm = _param_map(_infer_all(source, "target"))
    assert set(pm["x"].inferred_type.split(" | ")) == {"None", "str", "int"}
    assert "from_open_return_guard" in pm["x"].source


def test_open_return_guard_keeps_guard_types_when_callsites_match_guards() -> None:
    source = """
    def target(x):
        if x is None:
            return 0
        if isinstance(x, str):
            return 1
        return x

    def caller():
        target("a")
        target(None)
    """
    pm = _param_map(_infer_all(source, "target"))
    assert set(pm["x"].inferred_type.split(" | ")) == {"None", "str"}
    assert not pm["x"].hint_only


def test_open_return_guard_without_callsite_is_hint_only() -> None:
    source = """
    def target(x):
        if x is None:
            return 0
        if isinstance(x, str):
            return 1
        return x
    """
    results = _infer_all(source, "target")
    hints = {r.param_name: r for r in results if r.hint_only}
    assert set(hints["x"].inferred_type.split(" | ")) == {"None", "str"}


def test_compound_boolean_isinstance_is_not_param_domain_evidence() -> None:
    source = """
    import errno

    def handle(exc):
        if isinstance(exc, OSError) and exc.errno in {errno.EACCES, errno.EPERM}:
            return None
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "handle")]
    pm = _param_map(engine.infer(func))
    assert "exc" not in pm


def test_override_first_assert_uses_parent_param_type() -> None:
    source = """
    class MarkdownContext:
        pass

    class MarkdownElement:
        def on_child_close(self, context: MarkdownContext, child: MarkdownElement) -> bool:
            return False

    class ListItem(MarkdownElement):
        pass

    class ListElement(MarkdownElement):
        def on_child_close(self, context, child):
            assert isinstance(child, ListItem)
            self.items.append(child)
            return False
    """
    pm = _param_map(_infer_all(source, "ListElement.on_child_close"))
    assert pm["child"].inferred_type == "MarkdownElement"
    assert pm["child"].source == "from_override_assert_parent"


def test_static_inference_excludes_node_and_leaf_param_names() -> None:
    source = """
    class Node:
        pass

    def visit(node, leaf):
        assert isinstance(node, Node)
        assert isinstance(leaf, Node)
        return node
    """
    results = _infer_all(source, "visit")
    assert not any(r.param_name in {"node", "leaf"} for r in results)



def test_assert_issubclass_narrows_type_object_constructor() -> None:
    source = """
    class TyperGroup:
        pass

    def make_group(cls):
        assert issubclass(cls, TyperGroup)
        group = cls()
        return group
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "make_group")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["cls"] == "type[TyperGroup]"
    assert inferrer._vars["group"] == "TyperGroup"
    assert inferrer.concrete_return_type == "TyperGroup"
    assert engine.infer_return_type(func) == "TyperGroup"


def test_ordinary_object_return_is_still_not_static_concrete_return() -> None:
    source = """
    class TyperGroup:
        pass

    def make_group():
        group = TyperGroup()
        return group
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "make_group")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer._vars["group"] == "TyperGroup"
    assert inferrer.concrete_return_type is None
    assert engine.infer_return_type(func) is None


def test_literal_default_promotes_to_imported_literal_alias() -> None:
    sources = {
        "rich.console": """
        from typing import Literal
        JustifyMethod = Literal["left", "center", "right", "full"]
        """,
        "rich.progress": """
        from rich.console import JustifyMethod

        def make_column(justify="left"):
            return justify
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.progress", "make_column")]
    pm = _param_map(engine.infer(func))

    assert pm["justify"].inferred_type == "JustifyMethod"
    assert pm["justify"].source == "from_user_alias"


def test_literal_default_uses_param_name_to_disambiguate_aliases() -> None:
    sources = {
        "rich.console": """
        from typing import Literal
        JustifyMethod = Literal["left", "right"]
        AlignMethod = Literal["left", "center"]
        """,
        "rich.progress": """
        from rich.console import JustifyMethod, AlignMethod

        def make_column(justify="left"):
            return justify
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.progress", "make_column")]
    pm = _param_map(engine.infer(func))

    assert pm["justify"].inferred_type == "JustifyMethod"


def test_literal_default_does_not_promote_when_alias_match_remains_ambiguous() -> None:
    sources = {
        "rich.console": """
        from typing import Literal
        JustifyMethod = Literal["left", "right"]
        AlignMethod = Literal["left", "center"]
        """,
        "rich.progress": """
        from rich.console import JustifyMethod, AlignMethod

        def make_column(value="left"):
            return value
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.progress", "make_column")]
    pm = _param_map(engine.infer(func))

    assert "value" not in pm


def test_init_default_promotes_to_imported_type_alias() -> None:
    sources = {
        "rich.style": """
        from typing import Union
        class Style:
            pass
        StyleType = Union[str, "Style"]
        """,
        "rich.console": """
        from rich.style import StyleType

        class ScreenContext:
            def __init__(self, style=""):
                self.style = style
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.console", "ScreenContext.__init__")]
    pm = _param_map(engine.infer(func))

    assert pm["style"].inferred_type == "StyleType"
    assert pm["style"].source == "from_init_default_alias"


def test_init_default_type_alias_does_not_apply_to_non_init() -> None:
    sources = {
        "rich.style": """
        from typing import Union
        class Style:
            pass
        StyleType = Union[str, "Style"]
        """,
        "rich.console": """
        from rich.style import StyleType

        def screen(style=""):
            return style
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.console", "screen")]
    pm = _param_map(engine.infer(func))

    assert "style" not in pm


def test_init_default_type_alias_accepts_matching_callsite_and_default() -> None:
    sources = {
        "rich.style": """
        from typing import Union
        class Style:
            pass
        StyleType = Union[str, "Style"]
        """,
        "rich.progress": """
        from rich.style import StyleType

        class BarColumn:
            def __init__(self, style="bar.back"):
                self.style = style

        def caller():
            BarColumn(style="bar.back")
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("rich.progress", "BarColumn.__init__")]
    pm = _param_map(engine.infer(func))

    assert pm["style"].inferred_type == "StyleType"
    assert pm["style"].source == "from_init_default_alias"


def test_container_union_collapses_to_imported_user_alias() -> None:
    sources = {
        "fastapi.types": """
        from typing import Any, Dict, Set, Union

        IncEx = Union[Set[int], Set[str], Dict[int, Any], Dict[str, Any]]
        """,
        "fastapi.encoders": """
        from fastapi.types import IncEx

        def jsonable_encoder(include=None, exclude=None):
            if include is not None and not isinstance(include, (set, dict)):
                include = set(include)
            if exclude is not None and not isinstance(exclude, (set, dict)):
                exclude = set(exclude)
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("fastapi.encoders", "jsonable_encoder")]
    pm = {r.param_name: r for r in engine.infer(func)}

    assert pm["include"].inferred_type == "IncEx | None"
    assert pm["exclude"].inferred_type == "IncEx | None"
    assert pm["include"].hint_only
    assert pm["include"].source.endswith("+from_user_alias")



def test_runtime_value_union_is_not_treated_as_type_alias() -> None:
    sources = {
        "black.nodes": """
        BRACKET = {1: 2, 3: 4}
        OPENING_BRACKETS = set(BRACKET.keys())
        CLOSING_BRACKETS = set(BRACKET.values())
        BRACKETS = OPENING_BRACKETS | CLOSING_BRACKETS

        class Leaf:
            pass
        """,
        "black.linegen": """
        from black.nodes import BRACKETS
        from black.nodes import Leaf
        """,
    }
    engine, ua = _make_engine_multi(sources)

    assert engine._resolve_type_alias_value("BRACKETS", "black.linegen") is None
    assert engine._collapse_type_to_user_alias("Leaf", "black.linegen") is None


def test_pep604_alias_can_reference_another_alias() -> None:
    sources = {
        "mod.aliases": """
        Y = str
        X = int | Y
        """,
        "mod.user": """
        from mod.aliases import X
        """,
    }
    engine, ua = _make_engine_multi(sources)

    assert engine._resolve_type_alias_value("X", "mod.user") == (
        "mod.aliases",
        "int | Y",
    )


def test_alias_union_member_absorbs_redundant_member() -> None:
    sources = {
        "rich.console": """
        from typing import Protocol, Union

        class ConsoleRenderable(Protocol):
            pass

        class RichCast(Protocol):
            pass

        RenderableType = Union[ConsoleRenderable, RichCast, str]
        """,
        "rich.measure": """
        from rich.console import RenderableType
        """,
    }
    engine, ua = _make_engine_multi(sources)

    assert (
        engine._collapse_type_to_user_alias(
            "rich.console.RenderableType | str",
            "rich.measure",
        )
        == "RenderableType"
    )
    assert (
        engine._collapse_type_to_user_alias(
            "Sequence[Union[rich.console.RenderableType, str]]",
            "rich.measure",
        )
        == "Sequence[RenderableType]"
    )


def test_isinstance_blocked_by_unknown_callee_for_public() -> None:
    """public 함수: unknown callee가 있으면 isinstance 결과도 차단."""
    source = """
    def hoo(x): ...
    def foo(x):
        hoo(x)
        if isinstance(x, int): ...
    """
    pm = _param_map(_infer_all(source, "foo"))
    assert "x" not in pm


def test_isinstance_not_blocked_for_private() -> None:
    """private 함수: unknown callee 있어도 isinstance + callsites 결과 활용."""
    source = """
    def hoo(x): ...
    def caller(v: int):
        _foo(v)
    def _foo(x):
        hoo(x)
        if isinstance(x, int): ...
    """
    pm = _param_map(_infer_all(source, "_foo"))
    assert pm["x"].inferred_type == "int"


# ---------------------------------------------------------------------------
# isinstance + else 분기: else가 있으면 파라미터 추론 제외
# ---------------------------------------------------------------------------

def test_isinstance_with_else_does_not_infer() -> None:
    """else 분기가 있는 if isinstance → x가 T가 아닐 수 있으므로 추론 제외."""
    source = """
    def foo(x):
        if isinstance(x, str):
            pass
        else:
            pass
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert "x" not in pm, "else 분기가 있으므로 x는 str이 아닐 수 있어 추론 불가"


def test_isinstance_with_else_receiver_method_forms_union() -> None:
    source = """
    def foo(slice):
        if isinstance(slice, int):
            return slice
        else:
            start, stop, step = slice.indices(10)
            return start
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert pm["slice"].inferred_type == "int | slice"


def test_isinstance_without_else_still_infers() -> None:
    """else 분기 없는 if isinstance → 기존대로 추론 가능."""
    source = """
    def foo(x):
        if isinstance(x, str):
            pass
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert pm["x"].inferred_type == "str"


def test_isinstance_with_else_skipped_without_else_inferred() -> None:
    """같은 함수에서 else 있는 것은 skip, else 없는 것은 추론."""
    source = """
    def foo(x, y):
        if isinstance(x, str):       # else 없음 → 추론
            pass
        if isinstance(y, int):       # else 있음 → 추론 제외
            pass
        else:
            pass
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert pm["x"].inferred_type == "str"
    assert "y" not in pm


def test_isinstance_nested_without_else_infers() -> None:
    """중첩 if 안에서도 else 없는 isinstance는 추론 가능."""
    source = """
    def foo(x):
        if condition:
            if isinstance(x, int):
                pass
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "foo")]
    pm = _param_map(engine.infer_from_isinstance(func))
    assert pm["x"].inferred_type == "int"


# ---------------------------------------------------------------------------
# _LocalInferrer: else 분기 isinstance un-narrowing
# (infer_from_callsites를 통해 간접 검증)
# ---------------------------------------------------------------------------

def test_callsite_isinstance_else_not_narrowed() -> None:
    """
    caller 안에서 isinstance(x, str) else 분기에 target(x)가 있을 때,
    x는 str이 아니므로 target.a를 str로 추론하지 않아야 함.
    """
    source = """
    def target(a): ...

    def caller(x: str):
        if isinstance(x, str):
            pass
        else:
            target(x)   # x는 str이 아닌 분기
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert "a" not in pm, "else 분기에서 x는 str이 아니므로 target.a를 str로 추론 불가"


def test_callsite_isinstance_else_union_minus_type() -> None:
    """
    ret가 str | list일 때 isinstance(ret, str) else 분기에서
    ret는 list → target.a: list 추론.
    """
    source = """
    def target(a): ...

    def caller(flag: bool):
        if flag:
            x = "hello"    # str
        else:
            x = [1, 2]     # list
        # x: str | list
        if isinstance(x, str):
            pass
        else:
            target(x)      # x는 list
    """
    pm = _param_map(_infer_callsites(source, "target"))
    assert pm["a"].inferred_type == "list"


def test_callsite_flake8_normalize_like() -> None:
    """
    _flake8_normalize 패턴:
    ret = value (str)
    if isinstance(ret, str): ret = something_else
    else: target(ret)   ← ret는 str이 아닌 분기

    target.a를 str로 잘못 추론하지 않아야 함.
    """
    source = """
    def target(a): ...

    def caller(value: str, flag: bool):
        ret = value         # ret: str
        if flag:
            ret = [1, 2]    # ret: list
        # ret: str | list
        if isinstance(ret, str):
            pass
        else:
            target(ret)     # ret는 list
    """
    pm = _param_map(_infer_callsites(source, "target"))
    # str이 아닌 list로 추론돼야 함 (또는 str로 잘못 추론되면 안 됨)
    assert pm.get("a", {}) != "str" if pm else True
    if "a" in pm:
        assert pm["a"].inferred_type == "list"


# ---------------------------------------------------------------------------
# 로컬 변수 통한 같은 모듈 내 클래스 메서드 callsite 추론
# ---------------------------------------------------------------------------

def test_callsite_local_class_instance_method() -> None:
    """
    caller 안에서 local_var = LocalClass() 후 local_var.method(str_arg) 패턴.
    같은 모듈 내 클래스의 메서드를 callsite로 올바르게 추론해야 함.
    (MarkdownContext.enter_style / Markdown.__rich_console__ 케이스)
    """
    source = """
    class Context:
        def process(self, style): ...

    class Renderer:
        def __rich_console__(self, console, options):
            ctx = Context()
            ctx.process("bold")
            ctx.process("italic")
    """
    pm = _param_map(_infer_callsites(source, "Context.process"))
    assert "style" in pm, "local var instance method call이 callsite로 잡혀야 함"
    assert pm["style"].inferred_type == "str"


def test_callsite_local_class_mixed_known_unknown() -> None:
    """
    callsite 중 일부만 타입을 알 수 있는 경우: 차단되어 hint_only로 남아야 함.
    """
    source = """
    class Context:
        def process(self, style): ...

    class Renderer:
        def __rich_console__(self, console, options):
            ctx = Context()
            link_style = console.get_style("link")  # unknown
            ctx.process(link_style)   # blocked
            ctx.process("bold")       # str
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "Context.process")]
    results = engine.infer_from_callsites(func)
    # style은 blocked이지만 str 수집됨 → hint_only=True
    hints = [r for r in results if r.hint_only and r.param_name == "style"]
    assert hints, "style 파라미터가 hint_only로 수집돼야 함"
    assert hints[0].inferred_type == "str"



def test_select_next_tie_breaks_same_pool_callee_before_caller() -> None:
    source = """
    def run_xargs(cmd):
        return xargs(cmd)

    def xargs(cmd):
        return cmd
    """
    engine, ua = _make_engine(source)
    pipeline = TypeInferencePipeline(ua.project, {}, use_backward_inference=True, ua=ua)

    selected = pipeline.select_next(top_k=None)
    order = [s.path.path for s in selected]

    assert order.index("xargs") < order.index("run_xargs")
    xargs_score = next(s for s in selected if s.path.path == "xargs")
    run_score = next(s for s in selected if s.path.path == "run_xargs")
    assert xargs_score.candidate_caller_reach > run_score.candidate_caller_reach


def test_select_next_prioritizes_single_delegated_callee() -> None:
    source = """
    class Router:
        def add_api_route(self, path, endpoint, *, response_model=None, status_code=None):
            route = (path, endpoint, response_model, status_code)
            return None

    class App:
        def __init__(self):
            self.router = Router()

        def api_route(self, path, *, response_model=None, status_code=None):
            def decorator(func):
                self.router.add_api_route(
                    path,
                    func,
                    response_model=response_model,
                    status_code=status_code,
                )
                return func
            return decorator
    """
    engine, ua = _make_engine(source)
    pipeline = TypeInferencePipeline(ua.project, {}, use_backward_inference=True, ua=ua)

    selected = pipeline.select_next(top_k=None, richness_top_n=0)
    order = [s.path.path for s in selected]

    assert order.index("Router.add_api_route") < order.index("App.api_route")
    add_route_score = next(s for s in selected if s.path.path == "Router.add_api_route")
    assert add_route_score.delegating_caller_reach == 1


def test_select_next_prioritizes_nested_self_delegated_callee() -> None:
    source = """
    class Router:
        def add_api_route(self, path, endpoint, *, response_model=None, status_code=None):
            route = (path, endpoint, response_model, status_code)
            return None

        def api_route(self, path, *, response_model=None, status_code=None):
            def decorator(func):
                self.add_api_route(
                    path,
                    func,
                    response_model=response_model,
                    status_code=status_code,
                )
                return func
            return decorator
    """
    engine, ua = _make_engine(source)
    pipeline = TypeInferencePipeline(ua.project, {}, use_backward_inference=True, ua=ua)

    selected = pipeline.select_next(top_k=None, richness_top_n=0)
    order = [s.path.path for s in selected]

    assert order.index("Router.add_api_route") < order.index("Router.api_route")
    add_route_score = next(s for s in selected if s.path.path == "Router.add_api_route")
    assert add_route_score.delegating_caller_reach == 1


def test_select_next_richness_window_extends_to_full_impact_tie_group() -> None:
    source = """
    def first(x):
        return x

    def second(y):
        return y

    def third(z):
        return z
    """
    engine, ua = _make_engine(source)
    pipeline = TypeInferencePipeline(ua.project, {}, use_backward_inference=True, ua=ua)

    pipeline.select_next(top_k=None, richness_top_n=1)

    assert pipeline._last_select_hint_stats["window"] == 3


def test_nested_identity_decorator_factory_return_uses_callee_param_type() -> None:
    sources = {
        "fastapi.types": """
        from typing import Any, Callable
        DecoratedCallable = Callable[..., Any]
        """,
        "fastapi.routing": """
        from typing import Callable
        from fastapi.types import DecoratedCallable

        class APIRouter:
            def add_api_route(self, path: str, endpoint: DecoratedCallable) -> None:
                pass

            def api_route(self, path: str):
                def decorator(func):
                    self.add_api_route(path, func)
                    return func

                return decorator
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("fastapi.routing", "APIRouter.api_route")]

    assert engine.infer_return_type(func) == (
        "Callable[[DecoratedCallable], DecoratedCallable]"
    )


def test_structural_return_alias_collapses_to_imported_nested_alias() -> None:
    sources = {
        "pre_commit.envcontext": """
        from typing import NamedTuple, Union

        class _Unset:
            pass

        class Var(NamedTuple):
            name: str
            default: str = ''

        SubstitutionT = tuple[Union[str, Var], ...]
        ValueT = Union[str, _Unset, SubstitutionT]
        PatchesT = tuple[tuple[str, ValueT], ...]
        """,
        "pre_commit.languages.dart": """
        from pre_commit.envcontext import PatchesT
        from pre_commit.envcontext import Var

        def get_env_patch(venv: str):
            return (
                ('PATH', (venv, ':', Var('PATH'))),
            )
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("pre_commit.languages.dart", "get_env_patch")]

    assert engine.infer_return_type(func) == "PatchesT"


def test_structural_alias_shape_treats_nested_alias_as_slot() -> None:
    sources = {
        "pre_commit.envcontext": """
        from typing import NamedTuple, Union

        class _Unset:
            pass

        class Var(NamedTuple):
            name: str

        SubstitutionT = tuple[Union[str, Var], ...]
        ValueT = Union[str, _Unset, SubstitutionT]
        PatchesT = tuple[tuple[str, ValueT], ...]
        """,
        "pre_commit.languages.ruby": """
        from pre_commit.envcontext import PatchesT

        def get_env_patch(venv: str):
            return (('GEM_HOME', object()),)
        """,
    }
    engine, ua = _make_engine_multi(sources)

    assert (
        engine._collapse_type_to_user_alias(
            "tuple[tuple[str, object], ...]",
            "pre_commit.languages.ruby",
        )
        == "PatchesT"
    )


def test_init_none_normalization_to_str_return_infers_optional_input() -> None:
    sources = {
        "flask.helpers": """
        def get_root_path(import_name: str) -> str:
            return import_name
        """,
        "flask.sansio.scaffold": """
        from flask.helpers import get_root_path

        class Scaffold:
            def __init__(self, import_name, root_path=None):
                self.import_name = import_name
                if root_path is None:
                    root_path = get_root_path(self.import_name)
                self.root_path = root_path
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("flask.sansio.scaffold", "Scaffold.__init__")]
    pm = _param_map(engine.infer(func))

    assert pm["root_path"].inferred_type == "str | None"
    assert pm["root_path"].source == "from_init_none_normalization"


def test_init_none_normalization_requires_self_storage() -> None:
    sources = {
        "helpers": """
        def get_value() -> str:
            return "x"
        """,
        "mymod": """
        from helpers import get_value

        class Thing:
            def __init__(self, value=None):
                if value is None:
                    value = get_value()
                print(value)
        """,
    }
    engine, ua = _make_engine_multi(sources)
    func = ua.path2elem[ProjectPath("mymod", "Thing.__init__")]
    pm = _param_map(engine.infer(func))

    assert "value" not in pm

# ---------------------------------------------------------------------------
# explicit is None / is not None guard + callee 추론 → widening
# ---------------------------------------------------------------------------

def test_validation_guard_union_preserved_against_narrow_callsites() -> None:
    source = """
    def to_bytes(x):
        if isinstance(x, bytes):
            return x
        elif not isinstance(x, str):
            raise TypeError()
        return x.encode()

    def caller(s: str):
        return to_bytes(s)
    """
    pm = _param_map(_infer_all(source, "to_bytes"))
    assert "x" in pm
    assert set(pm["x"].inferred_type.split(" | ")) == {"bytes", "str"}


def test_explicit_is_not_none_guard_widens_with_callee() -> None:
    """x is not None guard + callee str 추론 → str | None.

    validate_regex(value) 같은 click callback 패턴:
    callee가 str을 추론하지만 body에서 value is not None을 명시적으로 체크함.
    """
    source = """
    def compile(s: str): ...
    def validate(value):
        return compile(value) if value is not None else None
    """
    pm = _param_map(_infer_all(source, "validate"))
    assert "value" in pm
    assert pm["value"].inferred_type == "str | None"


def test_click_path_option_callback_value_is_str_or_none() -> None:
    source = """
    import click

    def _env_file_callback(ctx, param, value):
        return value

    _env_file_option = click.Option(
        ["-e", "--env-file"],
        type=click.Path(exists=True, dir_okay=False),
        expose_value=False,
        callback=_env_file_callback,
    )
    """
    pm = _param_map(_infer_all(source, "_env_file_callback"))
    assert "value" in pm
    assert pm["value"].inferred_type == "str | None"
    assert "ctx" not in pm
    assert "param" not in pm


def test_click_path_option_callback_intersects_broader_callee_type() -> None:
    source = """
    import click
    from os import PathLike

    def load_dotenv(path: str | PathLike[str] | None): ...

    def _env_file_callback(ctx, param, value):
        if value is None:
            return None
        return load_dotenv(value)

    _env_file_option = click.Option(
        ["-e", "--env-file"],
        type=click.Path(exists=True, dir_okay=False),
        expose_value=False,
        callback=_env_file_callback,
    )
    """
    pm = _param_map(_infer_all(source, "_env_file_callback"))
    assert "value" in pm
    assert set(pm["value"].inferred_type.split(" | ")) == {"str", "None"}


def test_explicit_is_none_guard_widens_with_callee() -> None:
    """x is None guard도 동일하게 widening."""
    source = """
    def use(s: str): ...
    def process(x):
        if x is None:
            return None
        use(x)
    """
    pm = _param_map(_infer_all(source, "process"))
    assert "x" in pm
    assert pm["x"].inferred_type == "str | None"


def test_truthy_guard_does_not_widen_without_callsite() -> None:
    """if x: 패턴은 명시적 None guard가 아니므로 callsite 증거 없으면 widening 안 함."""
    source = """
    def use(s: str): ...
    def process(x):
        if x:
            use(x)
    """
    pm = _param_map(_infer_all(source, "process"))
    assert "x" in pm
    assert pm["x"].inferred_type == "str"  # widening 없음


def test_explicit_guard_no_widening_without_callee() -> None:
    """x is not None guard만 있고 callee 추론이 없으면 widening 안 함."""
    source = """
    def process(x):
        if x is not None:
            print(x)
    """
    results = _infer_all(source, "process")
    # callee 추론 없으므로 결과 자체가 없어야 함
    assert not any(r.param_name == "x" and not r.hint_only for r in results)


def test_init_param_stored_attr_name_getattr_infers_callable_optional() -> None:
    source = """
    class Depends:
        def __init__(self, dependency=None, *, use_cache: bool = True) -> None:
            self.dependency = dependency
            self.use_cache = use_cache

        def __repr__(self) -> str:
            attr = getattr(self.dependency, "__name__", type(self.dependency).__name__)
            return attr
    """
    pm = _param_map(_infer_all(source, "Depends.__init__"))

    assert "dependency" in pm
    assert set(pm["dependency"].inferred_type.split(" | ")) == {"Callable[..., Any]", "None"}


def test_init_param_stored_attr_getattr_other_name_does_not_infer_callable() -> None:
    source = """
    class Box:
        def __init__(self, value=None) -> None:
            self.value = value

        def __repr__(self) -> str:
            return getattr(self.value, "label", "")
    """
    results = _infer_all(source, "Box.__init__")

    assert not any(r.param_name == "value" and "Callable" in r.inferred_type for r in results)


def test_init_param_stored_attr_other_self_attr_use_blocks_callable_heuristic() -> None:
    source = """
    class Depends:
        def __init__(self, dependency=None) -> None:
            self.dependency = dependency

        def __repr__(self) -> str:
            attr = getattr(self.dependency, "__name__", type(self.dependency).__name__)
            if self.dependency is None:
                return "None"
            return attr
    """
    results = _infer_all(source, "Depends.__init__")

    assert not any(r.param_name == "dependency" and "Callable" in r.inferred_type for r in results)


def test_inspect_callable_predicates_infer_callable() -> None:
    source = """
    import inspect

    def is_async_gen_callable(call):
        if inspect.isasyncgenfunction(call):
            return True
        dunder_call = getattr(call, "__call__", None)
        return inspect.isasyncgenfunction(dunder_call)
    """
    pm = _param_map(_infer_all(source, "is_async_gen_callable"))

    assert "call" in pm
    assert pm["call"].inferred_type == "Callable[..., Any]"


def test_inspect_isclass_alone_does_not_infer_callable() -> None:
    source = """
    import inspect

    def is_class_like(obj):
        return inspect.isclass(obj)
    """
    results = _infer_all(source, "is_class_like")

    assert not any(r.param_name == "obj" and "Callable" in r.inferred_type for r in results)


def test_boolean_operation_return_infers_bool() -> None:
    source = """
    import os
    import sys

    COLOR_CHOICES = ('auto', 'always', 'never')
    terminal_supports_color = True

    def use_color(setting):
        if setting not in COLOR_CHOICES:
            raise ValueError(setting)
        return (
            setting == 'always' or (
                setting == 'auto' and
                sys.stderr.isatty() and
                terminal_supports_color and
                os.getenv('TERM') != 'dumb'
            )
        )
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "use_color")]

    assert engine.infer_return_type(func) == "bool"


def test_value_returning_boolean_operation_is_not_inferred_as_bool() -> None:
    source = """
    def choose(x, y):
        return x or y
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "choose")]

    assert engine.infer_return_type(func) is None


def test_argparse_helper_add_color_option_attr_is_bool() -> None:
    source = """
    import argparse

    def hook_impl(*, color: bool) -> int:
        return 0

    def add_color_option(parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--color', default='auto')

    def main(argv):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='command')
        def _add_cmd(name, *, help) -> argparse.ArgumentParser:
            return subparsers.add_parser(name, help=help)
        hook_impl_parser = _add_cmd('hook-impl', help='hook impl')
        add_color_option(hook_impl_parser)
        args = parser.parse_args(argv)
        if args.command == 'hook-impl':
            return hook_impl(color=args.color)
        return 0
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.color")) == "bool"
    pm = _param_map(engine.infer_from_callsites(ua.path2elem[ProjectPath("mymod", "hook_impl")]))
    assert pm["color"].inferred_type == "bool"


def test_getattr_dunder_call_alone_does_not_infer_callable() -> None:
    source = """
    def has_call(call):
        dunder_call = getattr(call, "__call__", None)
        return dunder_call is not None
    """
    results = _infer_all(source, "has_call")

    assert not any(r.param_name == "call" and "Callable" in r.inferred_type for r in results)


def test_argparse_subparser_nargs_star_namespace_attr_is_sequence_str() -> None:
    source = """
    import argparse

    def main(argv):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='command')
        validate_manifest_parser = subparsers.add_parser('validate-manifest')
        validate_manifest_parser.add_argument('filenames', nargs='*')
        args = parser.parse_args(argv)
        return args.filenames
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.filenames")) == "Sequence[str]"


def test_argparse_remainder_attr_and_slice_are_sequence_str() -> None:
    source = """
    import argparse
    from typing import Sequence

    def consume(args: Sequence[str]) -> int:
        return 0

    def main(argv):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='command')
        hook_impl_parser = subparsers.add_parser('hook-impl')
        hook_impl_parser.add_argument(dest='rest', nargs=argparse.REMAINDER)
        args = parser.parse_args(argv)
        if args.command == 'hook-impl':
            return consume(args.rest[2:])
        return 0
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.rest")) == "Sequence[str]"
    assert inferrer.expr(cst.parse_expression("args.rest[2:]")) == "Sequence[str]"
    pm = _param_map(engine.infer_from_callsites(ua.path2elem[ProjectPath("mymod", "consume")]))
    assert pm["args"].inferred_type == "Sequence[str]"


def test_argparse_unknown_nargs_does_not_fallback_to_str() -> None:
    source = """
    import argparse

    CUSTOM_NARGS = object()

    def main(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument('items', nargs=CUSTOM_NARGS)
        args = parser.parse_args(argv)
        return args.items
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.items")) is None


def test_argparse_helper_hook_type_option_attr_is_sequence_str_optional() -> None:
    source = """
    import argparse
    from typing import Sequence

    def install(*, hook_types: list[str] | None) -> int:
        return 0

    def _add_hook_type_option(parser: argparse.ArgumentParser) -> None:
        parser.add_argument('-t', '--hook-type', action='append', dest='hook_types')

    def main(argv):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='command')
        install_parser = subparsers.add_parser('install')
        _add_hook_type_option(install_parser)
        args = parser.parse_args(argv)
        if args.command == 'install':
            return install(hook_types=args.hook_types)
        return 0
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.hook_types")) == "list[str] | None"
    pm = _param_map(engine.infer_from_callsites(ua.path2elem[ProjectPath("mymod", "install")]))
    assert pm["hook_types"].inferred_type == "list[str] | None"


def test_argparse_helper_config_and_subparser_directory_attrs_are_str() -> None:
    source = """
    import argparse

    def init_templatedir(config_file: str, directory: str) -> int:
        return 0

    def _add_config_option(parser: argparse.ArgumentParser) -> None:
        parser.add_argument('-c', '--config', default='.pre-commit-config.yaml')

    def main(argv):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='command')
        def _add_cmd(name, *, help) -> argparse.ArgumentParser:
            return subparsers.add_parser(name, help=help)
        init_templatedir_parser = _add_cmd('init-templatedir', help='install hooks')
        _add_config_option(init_templatedir_parser)
        init_templatedir_parser.add_argument('directory')
        args = parser.parse_args(argv)
        if args.command == 'init-templatedir':
            return init_templatedir(args.config, args.directory)
        return 0
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "main")]
    ma = ua.mod2analysis["mymod"]
    inferrer = _LocalInferrer(func, {}, ua, ma, "mymod", engine._resolve_call_expr)

    assert inferrer.expr(cst.parse_expression("args.config")) == "str"
    assert inferrer.expr(cst.parse_expression("args.directory")) == "str"


def test_merge_results_drops_embedded_null_type_parts() -> None:
    results = _merge_results(
        [
            BackwardInferenceResult(
                param_name="buffer",
                inferred_type="Iterable[Segment] | \x00? | Unknown",
                is_union=True,
                call_site_count=1,
                source="from_callsites",
                hint_only=True,
            )
        ],
        [],
    )

    assert len(results) == 1
    assert results[0].inferred_type == "Iterable[Segment] | Unknown"
    assert "\x00" not in results[0].inferred_type



def test_simplify_union_collapses_typer_argument_option_to_click_parameter() -> None:
    assert (
        _simplify_union("typer.core.TyperArgument | typer.core.TyperOption")
        == "click.Parameter"
    )
    assert (
        _simplify_union(
            "tuple[Union[typer.core.TyperArgument, typer.core.TyperOption], "
            "Union[typer.core.TyperArgument, typer.core.TyperOption]]"
        )
        == "tuple[click.Parameter, click.Parameter]"
    )


def test_recursive_same_param_callsite_does_not_block_wrapper_self_types() -> None:
    source = """
    class TyperArgument:
        def _get_default_string(self, *, ctx, show_default_is_str, default_value) -> str:
            return _get_default_string(
                self,
                ctx=ctx,
                show_default_is_str=show_default_is_str,
                default_value=default_value,
            )

    class TyperOption:
        def _get_default_string(self, *, ctx, show_default_is_str, default_value) -> str:
            return _get_default_string(
                self,
                ctx=ctx,
                show_default_is_str=show_default_is_str,
                default_value=default_value,
            )

    def _get_default_string(obj, *, ctx, show_default_is_str, default_value) -> str:
        if show_default_is_str:
            return str(obj.show_default)
        return _get_default_string(
            obj,
            ctx=ctx,
            show_default_is_str=show_default_is_str,
            default_value=default_value,
        )
    """
    results = _infer_callsites(source, "_get_default_string")
    pm = _param_map(results)
    assert "obj" in pm
    assert set(pm["obj"].inferred_type.split(" | ")) == {"TyperArgument", "TyperOption"}


def test_external_get_origin_uses_call_time_provenance_before_reassignment() -> None:
    source = """
    from typing_extensions import Annotated, get_args, get_origin

    class ParameterInfo: pass

    def split_annotation(base_annotation):
        if get_origin(base_annotation) is not Annotated:
            return base_annotation, []
        base_annotation, *maybe_typer_annotations = get_args(base_annotation)
        return base_annotation, [
            annotation
            for annotation in maybe_typer_annotations
            if isinstance(annotation, ParameterInfo)
        ]
    """
    results = _infer_all(source, "split_annotation")
    pm = _param_map(results)
    assert pm["base_annotation"].inferred_type == "type"


def test_decorator_factory_outer_call_does_not_flow_returned_decorator_arg() -> None:
    source = """
    class CommandInfo:
        def __init__(self, name: str | None = None) -> None:
            self.name = name

    class Typer:
        def __init__(self) -> None:
            self.registered_commands = []

        def command(self, name=None):
            def decorator(f):
                self.registered_commands.append(CommandInfo(name=name))
                return f
            return decorator

    def run(function):
        app = Typer()
        app.command()(function)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "Typer.command")]

    callsite_pm = _param_map(engine.infer_from_callsites(func))
    assert "name" not in callsite_pm

    all_pm = _param_map(engine.infer(func))
    assert set(all_pm["name"].inferred_type.split(" | ")) == {"str", "None"}


def test_external_super_init_signature_flows_to_subclass_init_param() -> None:
    source = """
    import click.core

    class TyperCommand(click.core.Command):
        def __init__(self, name):
            super().__init__(name=name)
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "TyperCommand.__init__")]

    pm = _param_map(engine.infer_from_external_callees(func))

    assert pm["name"].inferred_type == "str | None"


def test_self_method_callsite_uses_caller_class_not_target_class() -> None:
    source = r"""
    class Span:
        def split(self, offset):
            return offset

    class Text:
        def split(self, separator: str = "\n", *, include_separator: bool = False):
            return []

        def expand_tabs(self):
            return self.split("\t", include_separator=True)
    """
    pm = _param_map(_infer_callsites(source, "Span.split"))
    assert "offset" not in pm

    pm = _param_map(_infer_callsites(source, "Text.split"))
    assert pm["separator"].inferred_type == "str"
    assert pm["include_separator"].inferred_type == "bool"



def test_parse_target_param_strips_none_without_explicit_none_evidence() -> None:
    source = """
    def parse_url(url):
        if not url:
            return None
        return url
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "parse_url")]
    results = [BackwardInferenceResult("url", "str | None", True, 1, "test")]

    stripped = engine._strip_name_based_spurious_none(func, results, set())

    assert stripped[0].inferred_type == "str"


def test_parse_target_param_keeps_none_with_explicit_none_evidence() -> None:
    source = """
    def parse_url(url):
        if url is None:
            return None
        return url
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "parse_url")]
    results = [BackwardInferenceResult("url", "str | None", True, 1, "test")]

    stripped = engine._strip_name_based_spurious_none(func, results, set())

    assert stripped[0].inferred_type == "str | None"


def test_decompress_single_payload_strips_none_without_explicit_none_evidence() -> None:
    source = """
    class Decoder:
        def decompress(self, data):
            if not data:
                return b""
            return data
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "Decoder.decompress")]
    results = [BackwardInferenceResult("data", "bytes | None", True, 1, "test")]

    stripped = engine._strip_name_based_spurious_none(func, results, set())

    assert stripped[0].inferred_type == "bytes"


def test_decompress_keeps_none_with_default_none() -> None:
    source = """
    class Decoder:
        def decompress(self, data=None):
            return b"" if data is None else data
    """
    engine, ua = _make_engine(source)
    func = ua.path2elem[ProjectPath("mymod", "Decoder.decompress")]
    results = [BackwardInferenceResult("data", "bytes | None", True, 1, "test")]

    stripped = engine._strip_name_based_spurious_none(func, results, set())

    assert stripped[0].inferred_type == "bytes | None"



def test_static_apply_does_not_narrow_existing_alias_annotation(tmp_path: Path) -> None:
    from run_type_inference import apply_backward_inference_to_file

    pkg = tmp_path / "rich"
    pkg.mkdir()
    (pkg / "style.py").write_text(
        "from typing import Union\nclass Style: pass\nStyleType = Union[str, Style]\n",
        encoding="utf-8",
    )
    table = pkg / "table.py"
    table.write_text(
        "from .style import StyleType\n\n"
        "class Table:\n"
        "    def __init__(self, style: StyleType = \"none\") -> None:\n"
        "        self.style = style\n",
        encoding="utf-8",
    )

    written = apply_backward_inference_to_file(
        table,
        "Table.__init__",
        [BackwardInferenceResult("style", "str", False, 1, "test")],
        allow_overwrite={"style"},
    )

    assert written == set()
    assert "style: StyleType" in table.read_text(encoding="utf-8")
    assert "style: str" not in table.read_text(encoding="utf-8")
