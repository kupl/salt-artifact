class String:
    def kind(self, name: str) -> str:
        return name.upper()


class Bytes:
    def kind(self, name: bytes) -> bytes:
        return name.upper()


def get_paths() -> list[str]:
    return ["a.py", "b.py"]


def external_func() -> list[str]:
    return []


def internal(name: str) -> list[tuple[str, str]]:
    x = get_paths()
    paths = pack(x, name, "i-str")
    return paths


def external(name: str) -> list[tuple[str, str]]:
    x = external_func()
    paths = pack(x, name, "e-str")
    return paths


def pack(paths: list[str], name: str, msg: str) -> list[tuple[str, str]]:
    print_log(name, msg)
    k = String()
    return [(norm(p), k.kind(name)) for p in paths]


def norm(path: str) -> str:
    return path.rstrip()


def print_log(name: str, msg: str) -> None:
    print(f"{name}: {msg}")
