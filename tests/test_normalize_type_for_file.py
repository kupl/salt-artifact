"""
_normalize_type_for_file 테스트.

파일의 import 맵을 보고 타입 이름을 정규화:
  - 첫 컴포넌트(모듈)가 import 안 된 경우 → 마지막 컴포넌트(bare name)로 교체
  - 첫 컴포넌트가 import 된 경우 → 그대로
  - 이미 bare name인 경우 → 그대로
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from run_type_inference import _normalize_type_for_file


def _make_file(src: str, tmp_path: Path) -> Path:
    f = tmp_path / "mod.py"
    f.write_text(textwrap.dedent(src), encoding="utf-8")
    return f


# ---------------------------------------------------------------------------
# 1. 기본 케이스: 첫 컴포넌트 미 import → bare name 교체
# ---------------------------------------------------------------------------

class TestFirstComponentNotImported:
    def test_simple_attr_to_bare(self, tmp_path) -> None:
        """manager.OptionManager → OptionManager (manager 없고 OptionManager 직접 import)."""
        src = """
        from flake8.options.manager import OptionManager
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("manager.OptionManager", f) == "OptionManager"

    def test_inside_generic(self, tmp_path) -> None:
        """list[manager.OptionManager] → list[OptionManager]."""
        src = """
        from flake8.options.manager import OptionManager
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("list[manager.OptionManager]", f) == "list[OptionManager]"

    def test_inside_tuple(self, tmp_path) -> None:
        """tuple[manager.OptionManager, str] → tuple[OptionManager, str]."""
        src = """
        from flake8.options.manager import OptionManager
        """
        f = _make_file(src, tmp_path)
        result = _normalize_type_for_file("tuple[manager.OptionManager, str]", f)
        assert result == "tuple[OptionManager, str]"

    def test_deep_qualified_to_bare(self, tmp_path) -> None:
        """a.b.c.Foo → Foo (a 없고 Foo 직접 import)."""
        src = """
        from some.deep.module import Foo
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("a.b.c.Foo", f) == "Foo"


# ---------------------------------------------------------------------------
# 2. 첫 컴포넌트가 import된 경우 → 그대로
# ---------------------------------------------------------------------------

class TestFirstComponentImported:
    def test_module_import_kept(self, tmp_path) -> None:
        """import argparse → argparse.Namespace 그대로."""
        src = """
        import argparse
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("argparse.Namespace", f) == "argparse.Namespace"

    def test_from_import_module_kept(self, tmp_path) -> None:
        """from flake8.options import manager → manager.OptionManager 그대로."""
        src = """
        from flake8.options import manager
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("manager.OptionManager", f) == "manager.OptionManager"


# ---------------------------------------------------------------------------
# 3. 이미 bare name → 그대로
# ---------------------------------------------------------------------------

class TestAlreadyBare:
    def test_bare_name_unchanged(self, tmp_path) -> None:
        src = """
        from flake8.options.manager import OptionManager
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("OptionManager", f) == "OptionManager"

    def test_primitive_unchanged(self, tmp_path) -> None:
        src = ""
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("str", f) == "str"
        assert _normalize_type_for_file("list[str]", f) == "list[str]"

    def test_union_unchanged(self, tmp_path) -> None:
        src = ""
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("str | None", f) == "str | None"


# ---------------------------------------------------------------------------
# 4. 둘 다 없는 경우 → 그대로 (안전하게 유지)
# ---------------------------------------------------------------------------

class TestNeitherImported:
    def test_unknown_module_kept(self, tmp_path) -> None:
        """import도 없고 bare name도 없으면 그대로."""
        src = """
        import argparse
        """
        f = _make_file(src, tmp_path)
        # 'checker'도 'Results'도 없음 → 그대로
        assert _normalize_type_for_file("checker.Results", f) == "checker.Results"


# ---------------------------------------------------------------------------
# 5. 복합 케이스
# ---------------------------------------------------------------------------

class TestComplex:
    def test_multiple_replacements(self, tmp_path) -> None:
        """타입 문자열 내 여러 교체."""
        src = """
        from a.b import Foo
        from c.d import Bar
        """
        f = _make_file(src, tmp_path)
        result = _normalize_type_for_file("tuple[x.Foo, y.Bar]", f)
        assert result == "tuple[Foo, Bar]"

    def test_asname_import(self, tmp_path) -> None:
        """from a.b import Foo as F → bare name은 F."""
        src = """
        from a.b import Foo as F
        """
        f = _make_file(src, tmp_path)
        assert _normalize_type_for_file("x.F", f) == "F"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
