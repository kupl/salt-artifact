#!/usr/bin/env python3
"""Create partial TypyBench repos by stripping annotations from sampled files.

Copies typybenchdata/<project>/original_repo to repo_<suffix>, then removes type
annotations only from a deterministic sample of Python files. A manifest is
written next to the repo so evaluation can restrict itself to the sampled files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

from strip_annotations import DATA_ROOT, EXCLUDE_DIRS, strip_source

DEFAULT_PROJECTS = [
    "pre-commit-hooks", "flake8", "typer", "flask", "pre-commit", "fastapi",
    "urllib3", "black", "rich", "private-gpt", "vnpy", "poetry",
]


def _is_excluded(path: Path) -> bool:
    return any(part in EXCLUDE_DIRS for part in path.parts)


def _py_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.py")
        if p.is_file() and not _is_excluded(p.relative_to(root))
    )


def _strip_changes_file(path: Path) -> tuple[bool, str | None]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        stripped = strip_source(text)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return stripped != text, None


def _stable_sample(files: list[Path], root: Path, ratio: float, seed: int) -> list[Path]:
    if not files:
        return []
    n = max(1, math.ceil(len(files) * ratio))

    def key(path: Path) -> str:
        rel = path.relative_to(root).as_posix()
        return hashlib.sha256(f"{seed}:{rel}".encode("utf-8")).hexdigest()

    return sorted(sorted(files, key=key)[:n])


def _copy_original(project: str, suffix: str, force: bool) -> tuple[Path, Path] | None:
    project_dir = DATA_ROOT / project
    src_root = project_dir / "original_repo"
    dst_root = project_dir / f"repo_{suffix}"
    if not src_root.exists():
        print(f"  [skip] {project}: original_repo not found")
        return None
    if dst_root.exists():
        if not force:
            print(f"  [~] {project}: {dst_root.name} exists, skipping (use --force)")
            return None
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root, ignore_dangling_symlinks=True)
    return src_root, dst_root


def process_project(project: str, suffix: str, ratio: float, seed: int, force: bool) -> None:
    roots = _copy_original(project, suffix, force)
    if roots is None:
        return
    src_root, dst_root = roots

    parse_failures: dict[str, str] = {}
    eligible: list[Path] = []
    for src_file in _py_files(src_root):
        changed, err = _strip_changes_file(src_file)
        rel = src_file.relative_to(src_root).as_posix()
        if err:
            parse_failures[rel] = err
        elif changed:
            eligible.append(src_file)

    selected = _stable_sample(eligible, src_root, ratio, seed)
    stripped_ok: list[str] = []
    strip_failures: dict[str, str] = {}
    for src_file in selected:
        rel = src_file.relative_to(src_root)
        dst_file = dst_root / rel
        try:
            dst_file.write_text(
                strip_source(src_file.read_text(encoding="utf-8", errors="ignore")),
                encoding="utf-8",
            )
            stripped_ok.append(rel.as_posix())
        except Exception as exc:
            strip_failures[rel.as_posix()] = f"{type(exc).__name__}: {exc}"

    manifest = {
        "project": project,
        "source": "original_repo",
        "repo_suffix": suffix,
        "ratio": ratio,
        "seed": seed,
        "python_files_total": len(_py_files(src_root)),
        "eligible_files_total": len(eligible),
        "selected_files_total": len(selected),
        "stripped_files_total": len(stripped_ok),
        "selected_files": stripped_ok,
        "parse_failures": parse_failures,
        "strip_failures": strip_failures,
    }
    manifest_path = DATA_ROOT / project / f"repo_{suffix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    if not (dst_root / ".git").exists():
        subprocess.run(["git", "init"], cwd=dst_root, capture_output=True)
    subprocess.run(["git", "-C", str(dst_root), "add", "-A"], capture_output=True)

    print(
        f"  [ok] {project}: stripped {len(stripped_ok)}/{len(eligible)} eligible files "
        f"({len(_py_files(src_root))} py total) -> {dst_root.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create partial TypyBench sampled-detyped repos")
    parser.add_argument("--projects", nargs="+", default=DEFAULT_PROJECTS)
    parser.add_argument("--ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suffix", default="sample10_seed42")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not 0 < args.ratio <= 1:
        raise SystemExit("--ratio must be in (0, 1]")

    print(f"[*] Creating repo_{args.suffix} from original_repo, ratio={args.ratio}, seed={args.seed}")
    for project in args.projects:
        process_project(project, args.suffix, args.ratio, args.seed, args.force)
    print("[*] Done.")


if __name__ == "__main__":
    main()
