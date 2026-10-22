"""Evidence isolation for SALT component ablations.

The normal runner remains the annotation executor. This module supplies a
writeable shadow analysis for no-filling and an immutable initial evidence
snapshot for no-feedback. Neither reads benchmark ground-truth annotations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import libcst as cst

from type_inference_pipeline import BackwardInferenceResult, TypeInferencePipeline
from usage_analysis import FunctionSignature, PythonFunction, UsageAnalysis


_COPY_IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".aider.chat.history.md", ".aider.input.history", ".aider.tags.cache*", "._aider_ctx_*",
)


def _copy_project(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, ignore=_COPY_IGNORE, symlinks=True)


def _all_signatures(project):
    return {
        elem.path: elem.get_signature()
        for elem in project.all_elems() if isinstance(elem, PythonFunction)
    }


def _annotation_text(annotation) -> str | None:
    return cst.Module([]).code_for_node(annotation.annotation) if annotation else None


class _FrozenPipeline:
    """Cache the initial scheduling decision, including its hint window.

    Completion, exhaustion and retry filtering are still performed by the
    runner. Re-scoring completed functions would introduce scheduling feedback.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.selections = {}

    def __getattr__(self, name):
        return getattr(self.pipeline, name)

    def _select(self, method, *args, **kwargs):
        if method not in self.selections:
            self.selections[method] = copy.deepcopy(getattr(self.pipeline, method)(*args, **kwargs))
        return copy.deepcopy(self.selections[method])

    def select_next(self, *args, **kwargs):
        return self._select("select_next", *args, **kwargs)

    def select_in_order(self, *args, **kwargs):
        return self._select("select_in_order", *args, **kwargs)

    def select_pure_callee_first(self, *args, **kwargs):
        return self._select("select_pure_callee_first", *args, **kwargs)

    def select_impact_callee_first(self, *args, **kwargs):
        return self._select("select_impact_callee_first", *args, **kwargs)


class AblationSupport:
    def __init__(self, runner, log_dir: Path | None):
        self.runner = runner
        self.log_dir = log_dir
        self.temporary = tempfile.TemporaryDirectory(prefix="salt-ablation-")
        self.root = Path(self.temporary.name)
        self.evidence_signatures = {}
        self.frozen_signatures = None
        self.frozen_pipeline = None
        self.frozen_root = None
        self.frozen_sources = {}
        self.frozen_baseline = self.root / "frozen_pyrefly_baseline.json"
        self.shadow_runner = None
        self.shadow_root = None
        self.shadow_copies = 0
        self.synced_signatures = {}
        self.static_hints = {}
        self.synchronized_llm_functions = 0
        self.shadow_passes = 0
        self.frozen_queries = 0

    def close(self):
        if self.shadow_runner is not None:
            self.shadow_runner.close()
        self.temporary.cleanup()

    def signatures(self, actual):
        if self.frozen_signatures is not None:
            return dict(self.frozen_signatures)
        if self.runner.use_static_filling:
            return actual
        result = dict(self.evidence_signatures)
        # Actual LLM annotations take precedence over shadow-produced slots.
        # Include parameter-only LLM results as well as signatures with returns.
        current = _all_signatures(self.runner._get_updated_proj())
        current.update(actual)
        for path, sig in current.items():
            if sig.n_annotated() == 0:
                continue
            previous = result.get(path)
            result[path] = previous.updated(sig) if previous is not None else sig
        return result

    def _record(self, name, value):
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / name).write_text(
                json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )

    def _ensure_shadow(self):
        import run_type_inference as rti

        if self.shadow_runner is not None:
            return
        runner = self.runner
        shadow_root = self.root / "static" / runner.proj_root.name
        _copy_project(runner.proj_root, shadow_root)
        self.shadow_copies += 1
        self.shadow_root = shadow_root
        self.synced_signatures = rti.signature_fingerprints_for_dirty(runner._get_updated_proj())
        shadow_baseline = self.root / "shadow_pyrefly_baseline.json"
        self.shadow_runner = rti.TypeInferenceRunner(
            shadow_root, use_backward_inference=runner.use_backward_inference,
            use_pyrefly=runner.use_pyrefly, use_return_inference=runner.use_return_inference,
            backward_workers=runner.backward_workers, static_only=True,
            skip_backward_params=runner.skip_backward_params,
            target_rel_files=runner.target_rel_files,
            baseline_path=shadow_baseline if runner.baseline_path and not runner.dry_run else None,
            verbose=runner.verbose,
        )
        if runner.use_backward_inference or runner.use_return_inference:
            self.shadow_runner._cached_ua = UsageAnalysis(
                self.shadow_runner._get_updated_proj(), add_override_usages=True,
            )
        if runner.baseline_path and not runner.dry_run:
            rti.run_pyrefly_update_baseline(shadow_root, shadow_baseline)

    def _sync_shadow(self):
        """Overlay accepted output annotations while retaining private static state."""
        import run_type_inference as rti

        runner = self.runner
        shadow = self.shadow_runner
        actual = runner._get_updated_proj()
        fingerprints = rti.signature_fingerprints_for_dirty(actual)
        changed = rti.diff_signature_fingerprints(self.synced_signatures, fingerprints)
        for path in changed:
            source = rti.path_to_file(runner.proj_root, path)
            target = rti.path_to_file(self.shadow_root, path)
            if source is not None and target is not None:
                if rti._apply_annotations_from_temp(source, target, path.path):
                    self.synchronized_llm_functions += 1
        self.synced_signatures = fingerprints
        shadow._llm_annotated.update(runner._llm_annotated)
        shadow._backward_blacklist.update(runner._backward_blacklist)
        for path, params in runner._backward_param_blacklist.items():
            shadow._backward_param_blacklist.setdefault(path, set()).update(params)
        for file, pairs in runner._permanent_call_default_skip.items():
            target = self.shadow_root / file.relative_to(runner.proj_root)
            shadow._permanent_call_default_skip.setdefault(target, set()).update(pairs)
        for (file, function), annotations in runner._isolated_stub_lock.items():
            target = self.shadow_root / file.relative_to(runner.proj_root)
            shadow._isolated_stub_lock[(target.resolve(), function)] = copy.deepcopy(annotations)
        shadow._isolated_stub_locked.update(runner._isolated_stub_locked)

    def retained_hints(self, path, fresh):
        """Keep static evidence when same-batch hint inference supplies no replacement."""
        result = list(fresh)
        existing = {hint.param_name for hint in result}
        for hint in self.static_hints.get(path, []):
            if hint.param_name not in existing:
                result.append(copy.deepcopy(hint))
                existing.add(hint.param_name)
        return result

    def analyze_without_filling(self, focus=None):
        runner = self.runner
        self._ensure_shadow()
        self._sync_shadow()
        shadow = self.shadow_runner
        self.shadow_passes += 1
        print(f"    [ablation] shadow static analysis #{self.shadow_passes}; output filling disabled")
        if self.shadow_passes > 1:
            print("    [ablation] reusing shadow source and analysis caches")
        # Dry-run must not create real annotations. Analyze its private copy so
        # candidate/hint discovery is still useful, without querying any model.
        shadow._run_static_until_convergence(focus=shadow._filter_target_paths(focus))
        before = _all_signatures(runner._get_updated_proj())
        after = _all_signatures(shadow._get_updated_proj())
        self.evidence_signatures = {path: sig for path, sig in after.items() if sig.n_annotated() > 0}
        hints = copy.deepcopy(shadow._last_backward_hints)
        new_slots = 0
        for path, sig in after.items():
            old = before.get(path)
            if old is None:
                continue
            existing = {h.param_name for h in hints.get(path, [])}
            for param, annotation in sig.params.items():
                if old.params.get(param) is not None or annotation is None or param in {"self", "cls"}:
                    continue
                new_slots += 1
                if param not in existing:
                    hints.setdefault(path, []).append(BackwardInferenceResult(
                        param_name=param, inferred_type=_annotation_text(annotation),
                        is_union="|" in _annotation_text(annotation), call_site_count=0,
                        source="from_static_analysis", richness_weight=0.6,
                    ))
            if old.returns is None and sig.returns is not None:
                new_slots += 1
                hints.setdefault(path, []).append(BackwardInferenceResult(
                    param_name="return", inferred_type=_annotation_text(sig.returns),
                    is_union="|" in _annotation_text(sig.returns), call_site_count=0,
                    source="from_static_return", richness_weight=0.0,
                ))
        # Include an entry for every real function, so selection never falls
        # back to hints computed without the retained shadow evidence.
        for path in before:
            hints.setdefault(path, [])
        runner._last_backward_hints = hints
        self.static_hints = copy.deepcopy(hints)
        self._record("static_evidence.json", {
            "analysis_policy": "persistent_incremental",
            "shadow_passes": self.shadow_passes, "output_static_slots": 0,
            "shadow_copies": self.shadow_copies,
            "synchronized_llm_functions": self.synchronized_llm_functions,
            "focus_size": len(focus) if focus is not None else None,
            "shadow_inferred_slots": new_slots,
            "hints": {str(path): [asdict(hint) for hint in values] for path, values in hints.items()},
        })
        return 0, set()

    def freeze(self):
        import run_type_inference as rti

        if self.frozen_root is not None:
            return
        self.frozen_root = self.root / "initial_context" / self.runner.proj_root.name
        _copy_project(self.runner.proj_root, self.frozen_root)
        # The map must discover exactly the snapshot's files, not an empty git index.
        for command in (["git", "init", "-q"], ["git", "add", "-A"]):
            subprocess.run(command, cwd=self.frozen_root, check=True, capture_output=True)
        self.frozen_sources = {
            path.relative_to(self.frozen_root): path.read_bytes()
            for path in self.frozen_root.rglob("*")
            if path.is_file() and not path.is_symlink()
            and ".git" not in path.relative_to(self.frozen_root).parts
        }
        project = rti.parse_project(self.frozen_root)
        self.frozen_signatures = self.signatures(rti.read_annotated_sigs(project))
        pipeline = TypeInferencePipeline(
            project, self.frozen_signatures,
            use_backward_inference=self.runner.use_backward_inference,
            ua=UsageAnalysis(project, add_override_usages=True),
        )
        self.frozen_pipeline = _FrozenPipeline(pipeline)
        if self.runner.baseline_path and not self.runner.dry_run:
            rti.run_pyrefly_update_baseline(self.frozen_root, self.frozen_baseline)
        self._record("initial_evidence.json", {
            "source_sha256": {str(path): hashlib.sha256(data).hexdigest() for path, data in self.frozen_sources.items()},
            "hints": {str(path): [asdict(h) for h in values] for path, values in self.runner._last_backward_hints.items()},
        })
        print("    [ablation] initial evidence frozen; later LLM results are output only")

    def restore_context(self):
        if self.frozen_root is None:
            return
        for relative, content in self.frozen_sources.items():
            path = self.frozen_root / relative
            if path.is_symlink():
                raise RuntimeError(f"Aider replaced snapshot source with a symlink: {relative}")
            if not path.exists() or path.read_bytes() != content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        # Unplanned generated source files must not enter the next repo map.
        for path in self.frozen_root.rglob("*.py"):
            rel = path.relative_to(self.frozen_root)
            if ".git" not in rel.parts and rel not in self.frozen_sources:
                path.unlink()

    def finish_query(self, rel_file, func_name):
        import run_type_inference as rti

        try:
            return rti._apply_annotations_from_temp(
                self.frozen_root / rel_file, self.runner.proj_root / rel_file, func_name,
            )
        finally:
            self.restore_context()

    def validation_errors(self, file_path, func_name):
        """Type-check the current target against the initial project, not other LLM outputs."""
        import run_type_inference as rti

        rel_file = file_path.relative_to(self.runner.proj_root)
        try:
            rti._apply_annotations_from_temp(file_path, self.frozen_root / rel_file, func_name)
            errors = rti.run_pyrefly_check_new_errors(self.frozen_root, self.frozen_baseline)
            mapped = []
            for error in errors:
                try:
                    relative = error.file_path.relative_to(self.frozen_root)
                except ValueError:
                    mapped.append(error)
                else:
                    mapped.append(replace(error, file_path=self.runner.proj_root / relative))
            return mapped
        finally:
            self.restore_context()

    def postprocess_target(self, file_path, func_name, score):
        """Keep normalization, but restrict its evidence to the initial project plus this target."""
        import run_type_inference as rti

        rel_file = file_path.relative_to(self.runner.proj_root)
        snapshot_file = self.frozen_root / rel_file
        try:
            rti._apply_annotations_from_temp(file_path, snapshot_file, func_name)
            normalizer = rti.TypeInferenceRunner(
                self.frozen_root, use_static_filling=self.runner.use_static_filling,
            )
            # No static phase is run here; normalization uses frozen neighbors.
            try:
                normalizer._postprocess_llm_file(snapshot_file, func_name, score)
                rti._apply_annotations_from_temp(snapshot_file, file_path, func_name)
            finally:
                if normalizer._ablation is not None:
                    normalizer._ablation.close()
        finally:
            self.restore_context()
