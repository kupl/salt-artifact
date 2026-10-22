from pathlib import Path

from run_type_inference import PyreflyError, _is_ignored_pyrefly_error


def test_no_matching_overload_pyrefly_error_is_ignored() -> None:
    error = PyreflyError(
        file_path=Path("pkg/mod.py"),
        line=10,
        message="ERROR No matching overload found for function `foo` [no-matching-overload]",
    )

    assert _is_ignored_pyrefly_error(error)


def test_bad_typed_dict_key_pyrefly_error_is_ignored() -> None:
    error = PyreflyError(
        file_path=Path("pkg/mod.py"),
        line=10,
        message="ERROR `dict[str, str | Any]` is not assignable to TypedDict key `contact` with type `str` [bad-typed-dict-key]",
    )

    assert _is_ignored_pyrefly_error(error)


def test_other_pyrefly_error_is_not_ignored() -> None:
    error = PyreflyError(
        file_path=Path("pkg/mod.py"),
        line=10,
        message="ERROR Argument `str` is not assignable [bad-argument-type]",
    )

    assert not _is_ignored_pyrefly_error(error)
