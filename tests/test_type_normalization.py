from run_type_inference import _unwrap_annotated_type


def test_unwrap_top_level_annotated_type() -> None:
    assert _unwrap_annotated_type('Annotated[str, Doc("x")]') == 'str'


def test_unwrap_annotated_type_inside_union() -> None:
    assert (
        _unwrap_annotated_type('Annotated[Dict[str, str | Any] | None, Doc("x")] | None')
        == 'Dict[str, str | Any] | None | None'
    )


def test_unwrap_annotated_type_inside_container() -> None:
    assert _unwrap_annotated_type('list[Annotated[str, Doc("x")]] | None') == 'list[str] | None'
