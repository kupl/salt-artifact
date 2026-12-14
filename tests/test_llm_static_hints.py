from type_inference_pipeline import BackwardInferenceResult, FunctionScore
from usage_analysis import ProjectPath
from run_type_inference import NO_HINTS_MSG, _format_static_hints


def test_format_static_hints_includes_direct_and_hint_only_results() -> None:
    score = FunctionScore(
        path=ProjectPath("fastapi.encoders", "jsonable_encoder"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="include",
                inferred_type="IncEx | None",
                is_union=True,
                call_site_count=0,
                source="from_isinstance+from_user_alias",
                hint_only=True,
            ),
            BackwardInferenceResult(
                param_name="obj",
                inferred_type="Any",
                is_union=False,
                call_site_count=2,
                source="from_callsites",
                hint_only=False,
            ),
        ],
    )

    rendered = _format_static_hints(score)

    assert "Static analysis candidate hints" in rendered
    assert "include: candidate type IncEx | None" in rendered
    assert "[source=isinstance+user_alias, Unknown present, 0 call site(s)]" in rendered
    assert "obj: candidate type Any" in rendered
    assert "[source=callsite, 2 call site(s)]" in rendered
    assert "partial" not in rendered
    assert "direct" not in rendered


def test_format_static_hints_can_disable_hint_only_results() -> None:
    score = FunctionScore(
        path=ProjectPath("mymod", "func"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="x",
                inferred_type="set | dict",
                is_union=True,
                call_site_count=0,
                source="from_isinstance",
                hint_only=True,
            ),
        ],
    )

    assert _format_static_hints(score, include_hints=False) == NO_HINTS_MSG


def test_format_static_hints_skips_already_annotated_params() -> None:
    score = FunctionScore(
        path=ProjectPath("mymod", "func"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="x",
                inferred_type="str",
                is_union=False,
                call_site_count=1,
                source="from_callees",
                hint_only=False,
            ),
            BackwardInferenceResult(
                param_name="y",
                inferred_type="int",
                is_union=False,
                call_site_count=1,
                source="from_callees",
                hint_only=False,
            ),
        ],
    )

    rendered = _format_static_hints(score, annotated_params={"x"})

    assert "x: candidate type" not in rendered
    assert "y: candidate type int" in rendered


def test_format_static_hints_excludes_static_excluded_node_param() -> None:
    score = FunctionScore(
        path=ProjectPath("black.nodes", "Visitor.visit"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="node",
                inferred_type="Node",
                is_union=False,
                call_site_count=1,
                source="from_callsites",
                hint_only=False,
            ),
            BackwardInferenceResult(
                param_name="mode",
                inferred_type="Mode",
                is_union=False,
                call_site_count=1,
                source="from_callsites",
                hint_only=False,
            ),
        ],
    )

    rendered = _format_static_hints(score)

    assert "node: candidate type Node" not in rendered
    assert "mode: candidate type Mode" in rendered


def test_format_static_hints_marks_literal_unknown_in_direct_hint() -> None:
    score = FunctionScore(
        path=ProjectPath("mymod", "func"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="x",
                inferred_type="str | Unknown",
                is_union=True,
                call_site_count=3,
                source="from_callees+from_callsites",
                hint_only=False,
            ),
        ],
    )

    rendered = _format_static_hints(score)

    assert "source=callee+callsite" in rendered
    assert "Unknown present" in rendered


def test_format_static_hints_skips_embedded_null_type_hint() -> None:
    score = FunctionScore(
        path=ProjectPath("mymod", "func"),
        cascade_count=0,
        backward_hints=[
            BackwardInferenceResult(
                param_name="buffer",
                inferred_type="Iterable[Segment] | \x00? | Unknown",
                is_union=True,
                call_site_count=1,
                source="from_callsites",
                hint_only=True,
            ),
        ],
    )

    rendered = _format_static_hints(score)

    assert rendered == NO_HINTS_MSG
    assert "\x00" not in rendered

