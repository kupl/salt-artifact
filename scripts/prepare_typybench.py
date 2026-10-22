#!/usr/bin/env python3
"""Prepare and verify the paper's 12 TypyBench inputs without model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import strip_annotations as strip
import make_partial_typybench as partial
from strip_docstring_sections import strip_docstring_sections


def verify(folder: Path, expected: dict[str, str]) -> None:
    actual = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*.py") if p.is_file()
        and not any(part in strip.EXCLUDE_DIRS for part in p.relative_to(folder).parts)
    }
    different = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if different:
        raise ValueError(f"{folder}: {len(different)} input hash mismatches; first: {different[:5]}")


def extract_original(archive: Path, data: Path, project: str) -> None:
    prefix = f"typybenchdata/{project}/original_repo/"
    with zipfile.ZipFile(archive) as bundle:
        members = [m for m in bundle.infolist() if m.filename.startswith(prefix) and not m.is_dir()]
        if not members:
            raise ValueError(f"No {prefix} in {archive}")
        for member in members:
            relative = PurePosixPath(member.filename[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if any(part in strip.EXCLUDE_DIRS for part in relative.parts):
                continue
            target = data / project / "original_repo" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official typybenchdata.zip; needed for missing original repos")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("TYPYBENCH_ROOT", ROOT / "data/typybenchdata")))
    parser.add_argument("--projects", nargs="+")
    parser.add_argument("--sample", action="store_true", help="Also prepare the seed-42 10%% file sample for RQ2")
    parser.add_argument("--verify-only", action="store_true", help="Check existing inputs without writing")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "reproduce/benchmark.json").read_text())
    projects = args.projects or list(manifest["projects"])
    unknown = set(projects) - manifest["projects"].keys()
    if unknown:
        parser.error(f"Unknown paper projects: {sorted(unknown)}")
    data = args.data_root.expanduser().resolve()
    strip.DATA_ROOT = partial.DATA_ROOT = data
    adjustments = json.loads((ROOT / "reproduce/input_adjustments.json").read_text())["projects"]
    for project in projects:
        expected = manifest["projects"][project]
        original = data / project / "original_repo"
        if not original.exists() and not args.verify_only:
            if not args.archive:
                parser.error("--archive is required to prepare missing original repositories")
            extract_original(args.archive, data, project)
        verify(original, expected["original_repo"])
        if not args.verify_only:
            existed = (data / project / "repo_stripped").exists()
            strip.process_project(project)
            if not existed:
                if project == "rich":
                    for relative in expected["repo_stripped"]:
                        if not relative.startswith("rich/"):
                            continue
                        path = data / project / "repo_stripped" / relative
                        source = path.read_text()
                        cleaned = strip_docstring_sections(source)
                        if cleaned != source:
                            path.write_text(cleaned)
                for relative, replacements in adjustments.get(project, {}).items():
                    path = data / project / "repo_stripped" / relative
                    source = path.read_text()
                    for before, after in replacements:
                        if source.count(before) != 1:
                            raise ValueError(f"Cannot apply recorded input adjustment to {path}: {before}")
                        source = source.replace(before, after, 1)
                    path.write_text(source)
        verify(data / project / "repo_stripped", expected["repo_stripped"])
        if args.sample:
            if not args.verify_only:
                partial.process_project(project, "sample10_seed42", 0.1, 42, False)
            sample_path = data / project / "repo_sample10_seed42_manifest.json"
            saved = ROOT / "results/rq2/sample_manifests" / f"{project}.json"
            sample = json.loads(sample_path.read_text())
            if sample["selected_files"] != json.loads(saved.read_text())["selected_files"]:
                raise ValueError(f"Sample selection differs from the paper: {project}")
            # Verify the actual sampled sources too, not only the manifest.
            selected = set(sample["selected_files"])
            sample_hashes = {}
            for relative in expected["original_repo"]:
                source = (original / relative).read_text(encoding="utf-8", errors="ignore")
                content = strip.strip_source(source).encode("utf-8") if relative in selected else (original / relative).read_bytes()
                sample_hashes[relative] = hashlib.sha256(content).hexdigest()
            verify(data / project / "repo_sample10_seed42", sample_hashes)
        print(f"[verified] {project}: original, stripped" + (", sampled" if args.sample else ""))
    if not args.verify_only and not (data / "split.json").exists():
        (data / "split.json").write_text(json.dumps({"test1": list(manifest["projects"])}, indent=2) + "\n")
    print(f"Verified {len(projects)} project(s) in {data}")


if __name__ == "__main__":
    main()
