"""Launch the installed/pinned Aider with an independently selected repo map."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_repo_map(mode: str):
    from aider.coders.type_annotation_coder import TypeAnnotationCoder
    from aider.repomap import RepoMap
    from aider.type_repomap import TypeRepoMap

    if mode not in {"type", "default"}:
        raise ValueError(f"Unknown SALT_REPO_MAP_MODE: {mode}")
    selected = TypeRepoMap if mode == "type" else RepoMap
    # Only this subprocess is changed. Annotation prompts and edit handling
    # stay TypeAnnotationCoder's in both conditions.
    TypeAnnotationCoder.get_repo_map_class = lambda self: selected
    return selected


def main():
    source = os.environ.get("SALT_AIDER_SOURCE")
    if source:
        source_path = Path(source).expanduser().resolve()
        if not (source_path / "aider" / "__init__.py").is_file():
            raise ValueError(f"Aider source package not found: {source_path}")
        sys.path.insert(0, str(source_path))
    selected = configure_repo_map(os.environ.get("SALT_REPO_MAP_MODE", "type"))
    import aider
    from aider.main import main as aider_main

    print(f"[SALT context] repo_map={selected.__name__} aider_source={aider.__file__}", flush=True)
    return aider_main()


if __name__ == "__main__":
    sys.exit(main())
