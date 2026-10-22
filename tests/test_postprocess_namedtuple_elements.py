from pathlib import Path

from experiments.postprocess_type_aliases import _apply_union_simplification


def test_namedtuple_replacement_skips_collection_elements(tmp_path: Path) -> None:
    source = tmp_path / "colors.py"
    source.write_text(
        "from typing import NamedTuple, Optional, Sequence, Tuple, Union\n"
        "class ColorTriplet(NamedTuple):\n"
        "    red: int\n"
        "    green: int\n"
        "    blue: int\n"
        "def palette(colors: Sequence[Tuple[int, int, int]]) -> None: ...\n"
        "def terminal(normal: list[tuple[int, int, int]]) -> None: ...\n"
        "def nested(values: Optional[list[Tuple[int, int, int]]]) -> None: ...\n"
        "def direct(color: Tuple[int, int, int]) -> Optional[Tuple[int, int, int]]: ...\n"
        "def union(color: Union[Tuple[int, int, int], None]) -> None: ...\n",
        encoding="utf-8",
    )

    _apply_union_simplification(source)
    result = source.read_text(encoding="utf-8")

    assert "colors: Sequence[Tuple[int, int, int]]" in result
    assert "normal: list[tuple[int, int, int]]" in result
    assert "values: Optional[list[Tuple[int, int, int]]]" in result
    assert "color: ColorTriplet" in result
    assert "-> Optional[ColorTriplet]" in result
    assert "color: Union[ColorTriplet, None]" in result
