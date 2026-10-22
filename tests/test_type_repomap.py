import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from aider.type_repomap import TypeRepoMap


class _Model:
    def token_count(self, text: str) -> int:
        return max(1, len(text) // 4)


class _IO:
    def tool_output(self, *args, **kwargs) -> None:
        pass

    def tool_error(self, *args, **kwargs) -> None:
        pass

    def read_text(self, fname) -> str:
        return Path(fname).read_text(encoding="utf-8")


def _repo_map(root: Path, target_file: str = "target.py", target: str = "foo") -> str:
    chat = [str(root / target_file)]
    other = [str(path) for path in root.rglob("*.py") if str(path) not in chat]
    rm = TypeRepoMap(
        root=str(root),
        main_model=_Model(),
        io=_IO(),
        map_tokens=12000,
        refresh="always",
    )
    return rm.get_ranked_tags_map(
        chat,
        other,
        mentioned_target_functions={target},
        force_refresh=True,
    ) or ""


def _special_tag_names(root: Path, target_file: str = "target.py", target: str = "foo") -> set[str]:
    chat = [str(root / target_file)]
    other = [str(path) for path in root.rglob("*.py") if str(path) not in chat]
    rm = TypeRepoMap(
        root=str(root),
        main_model=_Model(),
        io=_IO(),
        map_tokens=12000,
        refresh="always",
    )
    tags = rm._get_type_inference_ranked_tags(chat, other, {target})
    return {getattr(tag, "name", "") for tag in tags}


def test_duck_typing_includes_unique_class_for_param_and_return_attrs(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
def foo(x):
    x.y + x.z
    g.h(x)
    if True:
        return t.y
    return d()
""",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        """
class Thing:
    y: int
    z: str
    def h(self, value):
        pass

class Other:
    q: int

def d():
    return 1
""",
        encoding="utf-8",
    )

    repo_map = _repo_map(tmp_path)

    assert "class Thing" in repo_map or "Type summary for class Thing" in repo_map
    assert "def d" in repo_map


def test_duck_typing_skips_ambiguous_class_candidates(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
def foo(x):
    x.y + x.z
""",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        """
class Thing:
    y: int
    z: str

class AlsoThing:
    y: int
    z: str
""",
        encoding="utf-8",
    )

    special_names = _special_tag_names(tmp_path)

    assert "Thing" not in special_names
    assert "AlsoThing" not in special_names


def test_typed_function_renders_signature_untyped_function_renders_body(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
def foo(a):
    g(a)
    return d()
""",
        encoding="utf-8",
    )
    (tmp_path / "defs.py").write_text(
        """
def g(x: int) -> str:
    secret_g_body = 1
    return str(x)

def d():
    secret_d_body = 2
    return secret_d_body
""",
        encoding="utf-8",
    )

    repo_map = _repo_map(tmp_path)

    assert "def g(x: int) -> str" in repo_map
    assert "secret_g_body" not in repo_map
    assert "def d" in repo_map
    assert "secret_d_body" in repo_map


def test_same_file_candidates_are_not_added_to_type_repomap(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
class LocalThing:
    y: int
    z: str


def local_d():
    secret_local_body = 1
    return secret_local_body


def foo(x):
    x.y + x.z
    return local_d()
""",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        """
class Irrelevant:
    q: int
""",
        encoding="utf-8",
    )

    repo_map = _repo_map(tmp_path)

    assert "class LocalThing" not in repo_map
    assert "Type summary for class LocalThing" not in repo_map
    assert "def local_d" not in repo_map
    assert "secret_local_body" not in repo_map


def test_same_file_candidates_count_for_ambiguity_but_are_not_rendered(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
class LocalThing:
    y: int
    z: str


def d():
    secret_local_body = 1
    return secret_local_body


def foo(x):
    x.y + x.z
    return d()
""",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        """
class RemoteThing:
    y: int
    z: str


def d():
    secret_remote_body = 2
    return secret_remote_body
""",
        encoding="utf-8",
    )

    special_names = _special_tag_names(tmp_path)

    assert "LocalThing" not in special_names
    assert "RemoteThing" not in special_names
    assert "d" not in special_names


def test_falls_back_to_base_repo_map_when_no_special_tags(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text(
        """
def foo(x):
    return x
""",
        encoding="utf-8",
    )
    (tmp_path / "helpers.py").write_text(
        """
def helper():
    return 1
""",
        encoding="utf-8",
    )

    chat = [str(tmp_path / "target.py")]
    other = [str(tmp_path / "helpers.py")]
    rm = TypeRepoMap(
        root=str(tmp_path),
        main_model=_Model(),
        io=_IO(),
        map_tokens=12000,
        refresh="always",
    )
    repo_map = rm.get_ranked_tags_map(
        chat,
        other,
        mentioned_idents={"helper"},
        mentioned_target_functions={"foo"},
        force_refresh=True,
    ) or ""

    assert "def helper" in repo_map

