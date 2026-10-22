#!/usr/bin/env python3
"""Verify only the selected public RQ artifacts; never read local backup data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="Optionally copy the rebuilt Table VI here")
    args = parser.parse_args()
    count = 0
    assert {p.name for p in (ROOT / "results").iterdir()} == {"README.md", "rq1", "rq2", "rq3"}
    for rq in ("rq1", "rq2", "rq3"):
        directory = ROOT / "results" / rq
        manifest = json.loads((directory / "manifest.json").read_text())
        actual_files = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
                        if p.is_file() and p.name != "README.md" and p != directory / "manifest.json"}
        assert actual_files == set(manifest["files_sha256"]), f"Unexpected/missing {rq} evidence files"
        for relative, expected in manifest["files_sha256"].items():
            path = directory / relative
            assert path.resolve().is_relative_to(directory.resolve()), relative
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed evidence: {rq}/{relative}"
            count += 1
        for path in (directory / "predictions").glob("*.manifest.json"):
            snapshot = json.loads(path.read_text())
            archive = path.parent / snapshot["archive"]
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == snapshot["sha256"]
            with tarfile.open(archive, "r:gz") as tar:
                files = {}
                for member in tar:
                    assert member.isfile() and not member.name.startswith("/") and ".." not in Path(member.name).parts
                    assert member.name not in files, member.name
                    files[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                assert files == snapshot["files_sha256"], archive
    for script in ("build_rq1_tables.py", "build_paper_tables.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_rq1_logs.py"), "--verify"], cwd=ROOT, check=True)
    if args.output_root:
        args.output_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "results/rq3/table_vi.csv", args.output_root / "table_vi_all_conditions.csv")
    print(f"Verified selected RQ1-RQ3 artifacts: {count} evidence files.")


if __name__ == "__main__":
    main()
