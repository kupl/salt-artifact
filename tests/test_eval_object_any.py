
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from python_type import parse_type_str
from type_compare_utils import normalize
from evaluate_typybench import _apply_alias_expand, _build_alias_expand_map, _collect_file, _compare_slot


def test_python_type_normalizes_object_to_any() -> None:
    assert str(parse_type_str("object").normalized()) == "Any"
    assert str(parse_type_str("builtins.object").normalized()) == "Any"
    assert str(parse_type_str("typing.Any").normalized()) == "Any"


def test_type_compare_normalizes_object_to_any() -> None:
    assert normalize("object") == normalize("Any")
    assert normalize("builtins.object") == normalize("typing.Any")


def test_evaluate_treats_style_type_alias_as_style_or_str(tmp_path: Path) -> None:
    rich = tmp_path / "rich"
    rich.mkdir()
    (rich / "style.py").write_text(
        'from typing import Union\n'
        'class Style: pass\n'
        'StyleType = Union[str, "Style"]\n',
        encoding="utf-8",
    )

    expand_map, short_map = _build_alias_expand_map(tmp_path)

    expanded = _apply_alias_expand("rich.style.StyleType", expand_map, short_map)
    assert expanded in {
        "Union[str, rich.style.Style]",
        "Union[rich.style.Style, str]",
    }
    assert _compare_slot(
        "Union[rich.style.Style, str]",
        "rich.style.StyleType",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map=expand_map,
        typevar_short_map=short_map,
        self_class=None,
    ) == (True, True)


def test_evaluate_treats_annotated_alias_and_expanded_alias_as_equivalent() -> None:
    alias_expand_map = {
        "fastapi.types.IncEx": "Union[set[int], set[str], dict[int, Any], dict[str, Any]]",
    }
    assert _compare_slot(
        "Annotated[Union[None, fastapi.types.IncEx], _FuncCall_]",
        "Union[dict[int, Any], dict[str, Any], None, set[int], set[str]]",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map=alias_expand_map,
        typevar_short_map={},
        self_class=None,
    ) == (True, True)


def test_evaluate_treats_literal_order_as_equivalent() -> None:
    assert normalize("Literal['head', 'row', 'foot', 'mid']") == normalize(
        "Literal['head', 'row', 'mid', 'foot']"
    )
    assert _compare_slot(
        "Literal['head', 'row', 'foot', 'mid']",
        "Literal['head', 'row', 'mid', 'foot']",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class=None,
    ) == (True, True)


def test_evaluate_treats_literal_values_as_alias_equivalent(tmp_path: Path) -> None:
    rich = tmp_path / "rich"
    rich.mkdir()
    (rich / "console.py").write_text(
        'from typing import Literal\n'
        'JustifyMethod = Literal["default", "left", "center", "right", "full"]\n',
        encoding="utf-8",
    )

    expand_map, short_map = _build_alias_expand_map(tmp_path)

    assert _compare_slot(
        "rich.console.JustifyMethod",
        "Literal['default', 'left', 'center', 'right', 'full']",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map=expand_map,
        typevar_short_map=short_map,
        self_class=None,
    ) == (True, True)


def test_evaluate_treats_wintypes_handle_as_c_void_p() -> None:
    assert _compare_slot(
        "ctypes.wintypes.HANDLE",
        "ctypes.c_void_p",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class=None,
    ) == (True, True)


def test_evaluate_treats_mapping_pred_as_dict_gt() -> None:
    for pred in (
        "Mapping[str, Any]",
        "typing.MutableMapping[str, Any]",
        "collections.abc.Mapping[str, Any]",
    ):
        assert _compare_slot(
            "dict[str, Any]",
            pred,
            {},
            {},
            reexport_sorted=[],
            alias_expand_map={},
            typevar_short_map={},
            self_class=None,
        ) == (True, True)


def test_evaluate_treats_pydantic_error_details_as_dict_str_any() -> None:
    for pred in (
        "pydantic_core.ErrorDetails",
        "ErrorDetails",
        "list[pydantic_core.ErrorDetails]",
        "list[ErrorDetails]",
    ):
        gt = "dict[str, Any]" if not pred.startswith("list") else "list[dict[str, Any]]"
        assert _compare_slot(
            gt,
            pred,
            {},
            {},
            reexport_sorted=[],
            alias_expand_map={},
            typevar_short_map={},
            self_class=None,
        ) == (True, True)

def test_evaluate_treats_tuple_of_union_as_union_of_tuples_with_any_wildcard() -> None:
    assert _compare_slot(
        "tuple[Any, Union[None, list[dict[str, Any]]]]",
        "Union[tuple[Any, None], tuple[None, list[pydantic_core.ErrorDetails]]]",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class=None,
    ) == (True, True)

def test_evaluate_does_not_treat_any_as_wildcard_in_tuple_slot() -> None:
    assert _compare_slot(
        "tuple[Any, list[dict[str, Any]]]",
        "tuple[None, list[dict[str, Any]]]",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class=None,
    ) == (False, True)



def test_evaluate_treats_self_as_parent_class_return() -> None:
    assert _compare_slot(
        "MarkdownElement",
        "Self",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class="Link",
        self_base_classes={"MarkdownElement"},
    ) == (True, True)


def test_evaluate_treats_self_as_own_class_return() -> None:
    assert _compare_slot(
        "Link",
        "Self",
        {},
        {},
        reexport_sorted=[],
        alias_expand_map={},
        typevar_short_map={},
        self_class="Link",
        self_base_classes={"MarkdownElement"},
    ) == (True, True)


def test_evaluate_collects_keyword_only_parameters(tmp_path: Path) -> None:
    src = tmp_path / "mod.py"
    src.write_text(
        "def resolve_files(*, items: list[str], files: int, config: str) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    anns, _, _ = _collect_file(src, [tmp_path])
    assert anns["resolve_files"]["args"] == [
        ("items", "list[str]"),
        ("files", "int"),
        ("config", "str"),
    ]
