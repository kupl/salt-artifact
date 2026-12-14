#!/usr/bin/env python3
"""Reproduce Section V-A (Type-Checker Results) from the bundled RQ1 prediction snapshots.

Computes:
  1. Standalone `Any` usage and mismatch rates across the 6 RQ1 Aider/SALT runs
     (exact reproduction of Paper Section V-A: +82.3% Aider vs SALT, 66.7% vs 49.0% mismatch).
  2. Pyrefly type-related alarms over the 6 RQ1 prediction snapshots after excluding
     alarms already present in the original repositories.
  3. Optional mismatch-to-`Any` relaxation check (`--mismatch-relaxation`) on selected
     projects to test whether mismatching predictions trigger Pyrefly alarms.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import libcst as cst

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_typybench as ev

RQ1_RUNS = (
    ("Gemma 4", "Aider", "gemma_aider"),
    ("Gemma 4", "SALT", "gemma_salt"),
    ("gpt-oss", "Aider", "gptoss_aider"),
    ("gpt-oss", "SALT", "gptoss_salt"),
    ("GLM-4.7", "Aider", "glm_aider"),
    ("GLM-4.7", "SALT", "glm_salt"),
)

# Non-type/environment diagnostics excluded when counting type-related alarms.
NON_TYPE_ERROR_CODES = frozenset({
    "missing-import",
    "missing-source-for-stubs",
    "unknown-name",
    "missing-module-attribute",
    "parse-error",
})


def _find_pyrefly() -> str:
    candidate = Path(sys.executable).parent / "pyrefly"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("pyrefly")
    if not found:
        raise RuntimeError("pyrefly executable not found in active environment")
    return found


def _rel_path(proj_dir: Path, raw: str) -> str:
    p = Path(raw)
    if not p.is_absolute():
        p = (proj_dir / p).resolve()
    try:
        return p.relative_to(proj_dir.resolve()).as_posix()
    except ValueError:
        return raw


def _run_pyrefly_errors(pyrefly_bin: str, proj_dir: Path) -> list[dict]:
    proj_dir = proj_dir.resolve()
    src = proj_dir / "src" if (proj_dir / "src").is_dir() else proj_dir
    res = subprocess.run(
        [pyrefly_bin, "check", "--output-format=json", str(src)],
        cwd=proj_dir,
        capture_output=True,
        text=True,
    )
    if not res.stdout.strip():
        return []
    return json.loads(res.stdout).get("errors", [])


def _extract_predictions(run_name: str, dest: Path) -> None:
    archive = ROOT / "results/rq1/predictions" / f"{run_name}.tar.gz"
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter="data")


def _overlay_predictions(base_repo: Path, pred_repo: Path, work_dir: Path) -> None:
    shutil.copytree(base_repo, work_dir)
    for py_file in pred_repo.rglob("*.py"):
        rel = py_file.relative_to(pred_repo)
        dst = work_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(py_file, dst)


def compute_standalone_any(data_root: Path, projects: list[str], extracted: dict[str, Path]) -> dict:
    per_run = {}
    for model, system, run in RQ1_RUNS:
        wrong_data = json.loads((ROOT / f"results/rq1/errors/{run}.json").read_text(encoding="utf-8"))
        wrong_set = {
            proj: {(it["file"], it["function"], it["param"]) for it in items}
            for proj, items in wrong_data.items()
        }
        total_any = 0
        wrong_any = 0
        for proj in projects:
            gt_root = data_root / proj / "original_repo"
            pred_root = extracted[run] / proj
            gt_roots = [r for r in (gt_root, gt_root / "src") if r.exists()]
            pred_roots = [r for r in (pred_root, pred_root / "src") if r.exists()]
            for gt_f in ev._py_files(gt_root, ev.PROJECT_EXCLUDE_DIRS.get(proj)):
                rel = gt_f.relative_to(gt_root)
                pred_f = pred_root / rel
                if not pred_f.exists():
                    continue
                gt_anns, _, _ = ev._collect_file(gt_f, gt_roots)
                pred_anns, _, _ = ev._collect_file(pred_f, pred_roots)
                for fn, g in gt_anns.items():
                    p = pred_anns.get(fn)
                    if not p:
                        continue
                    pmap = dict(p["args"])
                    for param, gt_t in g["args"]:
                        if gt_t is None or param in ("self", "cls"):
                            continue
                        pt = pmap.get(param)
                        if pt and pt.strip() in ("Any", "typing.Any"):
                            total_any += 1
                            if (rel.as_posix(), fn, param) in wrong_set.get(proj, set()):
                                wrong_any += 1
                    if g["return"] is not None:
                        pt = p.get("return")
                        if pt and pt.strip() in ("Any", "typing.Any"):
                            total_any += 1
                            if (rel.as_posix(), fn, "return") in wrong_set.get(proj, set()):
                                wrong_any += 1
        per_run[run] = {
            "model": model,
            "system": system,
            "standalone_any": total_any,
            "mismatched_any": wrong_any,
            "mismatch_pct": round(100.0 * wrong_any / total_any, 2) if total_any else 0.0,
        }

    aider_tot = sum(per_run[r]["standalone_any"] for _, s, r in RQ1_RUNS if s == "Aider")
    aider_wrong = sum(per_run[r]["mismatched_any"] for _, s, r in RQ1_RUNS if s == "Aider")
    salt_tot = sum(per_run[r]["standalone_any"] for _, s, r in RQ1_RUNS if s == "SALT")
    salt_wrong = sum(per_run[r]["mismatched_any"] for _, s, r in RQ1_RUNS if s == "SALT")
    return {
        "per_run": per_run,
        "aider_total": aider_tot,
        "aider_mismatched": aider_wrong,
        "aider_mismatch_pct": round(100.0 * aider_wrong / aider_tot, 1) if aider_tot else 0.0,
        "salt_total": salt_tot,
        "salt_mismatched": salt_wrong,
        "salt_mismatch_pct": round(100.0 * salt_wrong / salt_tot, 1) if salt_tot else 0.0,
        "aider_more_than_salt_pct": round(100.0 * (aider_tot - salt_tot) / salt_tot, 1) if salt_tot else 0.0,
    }


def compute_pyrefly_alarms(
    pyrefly_bin: str,
    data_root: Path,
    projects: list[str],
    extracted: dict[str, Path],
    tmp_root: Path,
) -> dict:
    orig_sets: dict[str, set[tuple[str, int, str]]] = {}
    for proj in projects:
        gt_root = data_root / proj / "original_repo"
        errs = _run_pyrefly_errors(pyrefly_bin, gt_root)
        orig_sets[proj] = {(_rel_path(gt_root, e["path"]), e["line"], e["name"]) for e in errs}

    results = {}
    for model, system, run in RQ1_RUNS:
        new_type_codes: Counter[str] = Counter()
        new_default_wrapper = 0
        for proj in projects:
            base_repo = data_root / proj / "repo_stripped"
            pred_repo = extracted[run] / proj
            work = tmp_root / f"pyrefly_{run}_{proj}"
            _overlay_predictions(base_repo, pred_repo, work)
            try:
                errs = _run_pyrefly_errors(pyrefly_bin, work)
                for e in errs:
                    key = (_rel_path(work, e["path"]), e["line"], e["name"])
                    if key in orig_sets[proj] or e["name"] in NON_TYPE_ERROR_CODES:
                        continue
                    new_type_codes[e["name"]] += 1
                    desc = e.get("concise_description", "") or e.get("description", "")
                    if e["name"] == "bad-function-definition" and "DefaultPlaceholder" in desc:
                        new_default_wrapper += 1
            finally:
                shutil.rmtree(work, ignore_errors=True)
        total = sum(new_type_codes.values())
        results[run] = {
            "model": model,
            "system": system,
            "type_related_alarms": total,
            "excluding_default_placeholder": total - new_default_wrapper,
            "top_error_codes": dict(new_type_codes.most_common(8)),
        }
    return results


class _SlotToAnyReplacer(cst.CSTTransformer):
    """Replace one target function slot's annotation with `Any`."""

    def __init__(self, target_func: str, target_param: str) -> None:
        self.target_func = target_func
        self.target_param = target_param
        self._stack: list[str] = []
        self.replaced = False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
        self._stack.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._stack.append(node.name.value)
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef) -> cst.FunctionDef:
        qual = ".".join(self._stack)
        self._stack.pop()
        if qual != self.target_func:
            return updated_node
        any_ann = cst.Annotation(annotation=cst.Name("Any"))
        if self.target_param == "return":
            if updated_node.returns is not None:
                self.replaced = True
                return updated_node.with_changes(returns=any_ann)
            return updated_node

        def _patch_params(params):
            out = []
            for p in params:
                if p.name.value == self.target_param and p.annotation is not None:
                    self.replaced = True
                    out.append(p.with_changes(annotation=any_ann))
                else:
                    out.append(p)
            return out

        p = updated_node.params
        new_p = p.with_changes(
            posonly_params=_patch_params(p.posonly_params),
            params=_patch_params(p.params),
            kwonly_params=_patch_params(p.kwonly_params),
        )
        if p.star_arg and isinstance(p.star_arg, cst.Param) and p.star_arg.name.value == self.target_param and p.star_arg.annotation is not None:
            self.replaced = True
            new_p = new_p.with_changes(star_arg=p.star_arg.with_changes(annotation=any_ann))
        if p.star_kwarg and p.star_kwarg.name.value == self.target_param and p.star_kwarg.annotation is not None:
            self.replaced = True
            new_p = new_p.with_changes(star_kwarg=p.star_kwarg.with_changes(annotation=any_ann))
        return updated_node.with_changes(params=new_p)


def _replace_slot_with_any(source: str, func: str, param: str) -> str | None:
    try:
        mod = cst.parse_module(source)
    except Exception:
        return None
    replacer = _SlotToAnyReplacer(func, param)
    updated = mod.visit(replacer)
    if not replacer.replaced:
        return None
    code = updated.code
    if "from typing import Any" not in code and "import Any" not in code:
        lines = code.splitlines(keepends=True)
        insert_at = 0
        for idx, line in enumerate(lines):
            if line.startswith("from __future__ import"):
                insert_at = idx + 1
        lines.insert(insert_at, "from typing import Any\n")
        code = "".join(lines)
    return code


def compute_mismatch_relaxation(
    pyrefly_bin: str,
    data_root: Path,
    projects: list[str],
    extracted: dict[str, Path],
    tmp_root: Path,
    max_per_project: int | None,
) -> dict:
    summary = {"Aider": {"checked": 0, "unchanged": 0}, "SALT": {"checked": 0, "unchanged": 0}}
    for _, system, run in RQ1_RUNS:
        wrong_data = json.loads((ROOT / f"results/rq1/errors/{run}.json").read_text(encoding="utf-8"))
        for proj in projects:
            items = [it for it in wrong_data.get(proj, []) if it.get("pred_type")]
            if max_per_project is not None:
                items = items[:max_per_project]
            if not items:
                continue
            work = tmp_root / f"relax_{run}_{proj}"
            _overlay_predictions(data_root / proj / "repo_stripped", extracted[run] / proj, work)
            try:
                base_count = sum(
                    1 for e in _run_pyrefly_errors(pyrefly_bin, work)
                    if e["name"] not in NON_TYPE_ERROR_CODES
                )
                for it in items:
                    target_file = work / it["file"]
                    if not target_file.exists():
                        continue
                    original_src = target_file.read_text(encoding="utf-8", errors="ignore")
                    relaxed = _replace_slot_with_any(original_src, it["function"], it["param"])
                    if relaxed is None:
                        continue
                    try:
                        target_file.write_text(relaxed, encoding="utf-8")
                        after_count = sum(
                            1 for e in _run_pyrefly_errors(pyrefly_bin, work)
                            if e["name"] not in NON_TYPE_ERROR_CODES
                        )
                    finally:
                        target_file.write_text(original_src, encoding="utf-8")
                    summary[system]["checked"] += 1
                    if after_count >= base_count:
                        summary[system]["unchanged"] += 1
            finally:
                shutil.rmtree(work, ignore_errors=True)
    for system in ("Aider", "SALT"):
        checked = summary[system]["checked"]
        unchanged = summary[system]["unchanged"]
        summary[system]["unchanged_pct"] = round(100.0 * unchanged / checked, 1) if checked else 0.0
    return summary


def main() -> None:
    all_projects = list(json.loads((ROOT / "reproduce/benchmark.json").read_text(encoding="utf-8"))["projects"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("TYPYBENCH_ROOT", ROOT / "data/typybenchdata")),
        help="Prepared TypyBench data root (default: $TYPYBENCH_ROOT or data/typybenchdata)",
    )
    parser.add_argument("--projects", nargs="+", choices=all_projects, default=all_projects)
    parser.add_argument("--skip-pyrefly", action="store_true", help="Only compute standalone Any statistics")
    parser.add_argument(
        "--mismatch-relaxation",
        action="store_true",
        help="Also run per-mismatch replacement with Any (slow across all 12 projects; combine with --projects or --max-per-project)",
    )
    parser.add_argument(
        "--max-per-project",
        type=int,
        default=None,
        help="Cap mismatches checked per project during --mismatch-relaxation",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    for proj in args.projects:
        if not (data_root / proj / "original_repo").is_dir():
            raise SystemExit(
                f"Prepared dataset missing {data_root / proj / 'original_repo'}. "
                "Run scripts/prepare_typybench.py first."
            )

    pyrefly_bin = _find_pyrefly()
    output: dict = {"projects": args.projects}

    with tempfile.TemporaryDirectory(prefix="salt_section_va_") as td:
        tmp_root = Path(td)
        extracted: dict[str, Path] = {}
        for _, _, run in RQ1_RUNS:
            run_dir = tmp_root / f"pred_{run}"
            run_dir.mkdir()
            _extract_predictions(run, run_dir)
            extracted[run] = run_dir

        print("==> Standalone `Any` Analysis (Paper Section V-A)")
        any_res = compute_standalone_any(data_root, args.projects, extracted)
        output["standalone_any"] = any_res
        print(f"  {'Model':<8} {'System':<6} {'Any Slots':>10} {'Mismatched':>11} {'Mismatch %':>11}")
        for _, _, run in RQ1_RUNS:
            r = any_res["per_run"][run]
            print(
                f"  {r['model']:<8} {r['system']:<6} {r['standalone_any']:>10d} "
                f"{r['mismatched_any']:>11d} {r['mismatch_pct']:>10.1f}%"
            )
        print(
            f"\n  Overall Aider: {any_res['aider_total']} standalone Any "
            f"({any_res['aider_mismatched']} mismatched, {any_res['aider_mismatch_pct']:.1f}%)"
        )
        print(
            f"  Overall SALT : {any_res['salt_total']} standalone Any "
            f"({any_res['salt_mismatched']} mismatched, {any_res['salt_mismatch_pct']:.1f}%)"
        )
        print(f"  Aider produces +{any_res['aider_more_than_salt_pct']:.1f}% more standalone Any than SALT")

        if not args.skip_pyrefly:
            print("\n==> Pyrefly Type-Related Alarms (excluding alarms present in original_repo)")
            alarm_res = compute_pyrefly_alarms(pyrefly_bin, data_root, args.projects, extracted, tmp_root)
            output["pyrefly_alarms"] = alarm_res
            print(f"  {'Model':<8} {'System':<6} {'Type Alarms':>12} {'Excl. DefaultPlaceholder':>25}")
            for _, _, run in RQ1_RUNS:
                r = alarm_res[run]
                print(
                    f"  {r['model']:<8} {r['system']:<6} {r['type_related_alarms']:>12d} "
                    f"{r['excluding_default_placeholder']:>25d}"
                )
            print(
                "  Note: Exact Pyrefly alarm totals can vary slightly depending on installed "
                "third-party packages in the active Python environment."
            )

        if args.mismatch_relaxation:
            print("\n==> Mismatch Relaxation Analysis (replace each mismatched slot with Any)")
            relax_res = compute_mismatch_relaxation(
                pyrefly_bin, data_root, args.projects, extracted, tmp_root, args.max_per_project
            )
            output["mismatch_relaxation"] = relax_res
            for system in ("Aider", "SALT"):
                r = relax_res[system]
                print(
                    f"  {system:<6}: {r['unchanged']}/{r['checked']} unchanged "
                    f"({r['unchanged_pct']:.1f}%)"
                )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to: {args.json_out}")


if __name__ == "__main__":
    main()
