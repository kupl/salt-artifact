from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import libcst as cst
import pytest

import run_type_inference as rti
from type_inference_pipeline import TypeInferencePipeline
from usage_analysis import ProjectPath, UsageAnalysis


def make_project(tmp_path, source):
    root = tmp_path / "project"
    root.mkdir()
    (root / "sample.py").write_text(source)
    return root


def annotate(root, function, param_type="float"):
    path = root / "sample.py"
    module = cst.parse_module(path.read_text())
    reader = rti._FuncAnnotReader(function)
    module.visit(reader)
    # Tests have a single positional argument; use the real annotation appliers.
    params = {p.name.value: param_type for node in module.body if isinstance(node, cst.FunctionDef)
              and node.name.value == function for p in node.params.params}
    module = module.visit(rti._ParamAnnotator(function, params))
    module = module.visit(rti._ReturnAnnotatorOverwrite(function, param_type))
    path.write_text(module.code)


def test_no_static_filling_retains_inferred_types_and_candidates(tmp_path):
    source = "def _callee(x):\n    assert isinstance(x, int)\n    return x + 1\n\ndef caller():\n    return _callee(1)\n"
    root = make_project(tmp_path, source)
    runner = rti.TypeInferenceRunner(root, use_pyrefly=False, use_static_filling=False,
                                     log_dir=tmp_path / "logs")
    try:
        assert runner._run_static_until_convergence() == (0, set())
        assert (root / "sample.py").read_text() == source
        path = ProjectPath("sample", "_callee")
        assert any(h.param_name == "x" and h.inferred_type == "int" for h in runner._last_backward_hints[path])
        project = runner._get_updated_proj()
        signatures = runner._read_annotated_sigs_cached(project)
        assert path in signatures
        pipeline = TypeInferencePipeline(project, signatures, ua=UsageAnalysis(project))
        scores = pipeline.select_next(top_k=None, cached_hints=runner._last_backward_hints)
        assert path in {s.path for s in scores}
        assert next(s for s in scores if s.path == path).richness_score > 0
        metadata = json.loads((tmp_path / "logs" / "static_evidence.json").read_text())
        assert metadata["output_static_slots"] == 0
        assert metadata["shadow_inferred_slots"] > 0
    finally:
        runner.close()


def test_no_static_filling_isolates_pyrefly_file_writes(tmp_path, monkeypatch):
    source = "def f(x):\n    return 1\n"
    root = make_project(tmp_path, source)
    roots = []

    def fake_pyrefly(project, **kwargs):
        roots.append(project)
        path = project / "sample.py"
        path.write_text(path.read_text().replace("def f(x):", "def f(x) -> int:"))
        return True

    monkeypatch.setattr(rti, "run_pyrefly", fake_pyrefly)
    runner = rti.TypeInferenceRunner(root, use_backward_inference=False,
                                     use_return_inference=False, use_static_filling=False)
    try:
        runner._run_static_until_convergence()
        assert roots and all(p != root for p in roots)
        assert (root / "sample.py").read_text() == source
        assert any(h.param_name == "return" and h.inferred_type == "int"
                   for h in runner._last_backward_hints[ProjectPath("sample", "f")])
    finally:
        runner.close()


def test_no_filling_retains_same_round_llm_feedback(tmp_path, monkeypatch):
    root = make_project(tmp_path, "def f(x):\n    return external(x)\n\ndef g(y):\n    return f(y)\n")
    shadow_inputs = []
    requests = []

    def static_pass(self, focus=None):
        if not self.use_static_filling:
            return self._ablation.analyze_without_filling(focus=focus)
        shadow_inputs.append((self.proj_root / "sample.py").read_text())
        return 0, set()

    def model(project, file, function, hints, **kwargs):
        requests.append((function, hints))
        annotate(project, function)
        return rti.AiderResult(success=True, tokens_sent=10, tokens_received=2)

    monkeypatch.setattr(rti.TypeInferenceRunner, "_run_static_until_convergence", static_pass)
    monkeypatch.setattr(rti, "run_aider", model)
    runner = rti.TypeInferenceRunner(root, use_pyrefly=False, use_return_inference=False,
                                     use_static_filling=False, llm_top_k=2)
    runner.llm_top_k = 2
    try:
        runner._run_round(1)
        assert len(shadow_inputs) == 1
        assert ": float" not in shadow_inputs[0]
        assert requests[1][0] == "g"
        assert "float" in requests[1][1]
        assert runner._ablation.shadow_copies == 1
        assert runner._ablation.shadow_passes == 1
        assert runner._total_llm_calls == 2
    finally:
        runner.close()


def test_no_filling_reuses_shadow_state_and_forwards_incremental_focus(tmp_path, monkeypatch):
    root = make_project(tmp_path, "def f(x):\n    return external(x)\n\ndef g(y):\n    return f(y)\n")
    original = rti.TypeInferenceRunner._run_static_until_convergence
    calls = []

    def static_pass(self, focus=None):
        if not self.use_static_filling:
            return original(self, focus=focus)
        calls.append((id(self), self.proj_root, focus))
        # A private inferred signature must survive until the next static phase.
        if len(calls) == 1:
            annotate(self.proj_root, "g", "int")
        else:
            source = (self.proj_root / "sample.py").read_text()
            assert "def g(y: int) -> int:" in source
            assert "def f(x: float) -> float:" in source
        return 0, set()

    monkeypatch.setattr(rti.TypeInferenceRunner, "_run_static_until_convergence", static_pass)
    runner = rti.TypeInferenceRunner(root, use_pyrefly=False, use_static_filling=False)
    path = ProjectPath("sample", "f")
    try:
        runner._run_static_until_convergence()
        shadow = runner._ablation.shadow_runner
        ua = shadow._cached_ua
        shadow._backward_param_blacklist[path] = {"remember_me"}
        annotate(root, "f")
        runner._llm_annotated.add(path)
        runner._run_static_until_convergence(focus={path})
        assert len(calls) == 2
        assert calls[0][:2] == calls[1][:2]
        assert calls[1][2] == {path}
        assert shadow._cached_ua is ua and ua is not None
        assert runner._ablation.shadow_copies == 1
        assert runner._ablation.synchronized_llm_functions == 1
        assert shadow._backward_param_blacklist[path] == {"remember_me"}
        assert path in shadow._llm_annotated
        assert "def g(y):" in (root / "sample.py").read_text()
    finally:
        runner.close()


def test_no_filling_parameter_only_llm_result_overrides_virtual_evidence(tmp_path):
    root = make_project(tmp_path, "def f(x):\n    return external(x)\n")
    runner = rti.TypeInferenceRunner(root, use_pyrefly=False, use_static_filling=False)
    path = ProjectPath("sample", "f")
    try:
        module = cst.parse_module((root / "sample.py").read_text())
        module = module.visit(rti._ParamAnnotator("f", {"x": "float"}))
        (root / "sample.py").write_text(module.code)
        virtual = runner._read_annotated_sigs_cached(runner._get_updated_proj())
        assert path in virtual
        assert cst.Module([]).code_for_node(virtual[path].params["x"].annotation) == "float"
        assert virtual[path].returns is None
    finally:
        runner.close()


@pytest.mark.parametrize("top_k", [1, 2])
def test_no_feedback_freezes_context_hints_and_static_phase(tmp_path, monkeypatch, top_k):
    root = make_project(tmp_path, "def seed():\n    return 1\n\ndef first(x):\n    return external(x)\n\ndef second(y):\n    return first(y)\n")
    static_calls = []
    requests = []

    def static_pass(self, focus=None):
        static_calls.append(self.proj_root)
        rti.apply_subclass_return_to_file(self.proj_root / "sample.py", "seed", "int")
        return 1, {ProjectPath("sample", "seed")}

    def model(project, file, function, hints, **kwargs):
        requests.append({"function": function, "source": (project / file).read_text(),
                         "context": kwargs["filtered_content"], "hints": hints})
        annotate(project, function)
        return rti.AiderResult(success=True, tokens_sent=10, tokens_received=2)

    monkeypatch.setattr(rti.TypeInferenceRunner, "_run_static_until_convergence", static_pass)
    monkeypatch.setattr(rti, "run_aider", model)
    runner = rti.TypeInferenceRunner(root, use_pyrefly=False, llm_top_k=top_k,
                                     context_mode="filtered", use_feedback_propagation=False,
                                     log_dir=tmp_path / "logs")
    runner.llm_top_k = top_k
    try:
        for i in range(1, 5):
            if not runner._run_round(i):
                break
        assert len(static_calls) == 1
        assert {r["function"] for r in requests} == {"first", "second"}
        assert len(requests) == 2
        assert all(": float" not in r["source"] for r in requests)
        assert all(": float" not in r["context"] for r in requests)
        assert "def first(x: float) -> float:" in (root / "sample.py").read_text()
        assert "def second(y: float) -> float:" in (root / "sample.py").read_text()
        assert runner._next_static_dirty == set()
        assert ": float" not in (runner._ablation.frozen_root / "sample.py").read_text()
        assert (tmp_path / "logs" / "initial_evidence.json").exists()
    finally:
        runner.close()


def test_no_feedback_typecheck_uses_initial_neighbors(tmp_path, monkeypatch):
    root = make_project(tmp_path, "def first(x):\n    return x\n\ndef second(y):\n    return first(y)\n")
    inspected = []
    monkeypatch.setattr(rti, "run_pyrefly_update_baseline", lambda *args: True)

    def check(project, baseline):
        inspected.append((project / "sample.py").read_text())
        return [rti.PyreflyError(project / "sample.py", 1, "example")]

    monkeypatch.setattr(rti, "run_pyrefly_check_new_errors", check)
    runner = rti.TypeInferenceRunner(root, use_feedback_propagation=False,
                                     baseline_path=tmp_path / "baseline.json")
    try:
        runner._ablation.freeze()
        annotate(root, "first")
        errors = runner._llm_validation_errors(root / "sample.py", "second")
        assert "def first(x):" in inspected[-1]
        assert ": float" not in inspected[-1]
        assert errors[0].file_path == root / "sample.py"
    finally:
        runner.close()


def test_uncompressed_context_uses_full_file_and_standard_map(tmp_path, monkeypatch):
    root = make_project(tmp_path, "def target(x):\n    return x\n\ndef unrelated(y):\n    return y + 12345\n")
    recorded = {}

    def process(cmd, **kwargs):
        recorded.update(cmd=cmd, kwargs=kwargs)
        annotate(root, "target")
        # Full-file context must not broaden the scope of accepted edits.
        path = root / "sample.py"
        path.write_text(path.read_text().replace("return y + 12345", "return y + 99999"))
        return subprocess.CompletedProcess(cmd, 0, "Tokens: 10 sent, 2 received.\n", "")

    monkeypatch.setattr(rti.subprocess, "run", process)
    runner = rti.TypeInferenceRunner(root, context_mode="filtered", use_context_compression=False)
    try:
        result = runner._query_aider(root, "sample.py", "target", "retained static hints",
                                     context_mode=runner.context_mode, edit_format=runner.edit_format)
        assert result.success
        assert runner.context_mode == "full"
        cmd = recorded["cmd"]
        assert cmd[1].endswith("aider_entrypoint.py")
        assert "sample.py" in cmd
        assert "--no-auto-lint" in cmd
        assert not any("._aider_ctx_" in arg for arg in cmd)
        assert cmd[cmd.index("--edit-format") + 1] == "type-annotation"
        assert recorded["kwargs"]["env"]["SALT_REPO_MAP_MODE"] == "default"
        assert "retained static hints" in cmd[cmd.index("--message") + 1]
        assert "12345" in (root / "sample.py").read_text()
        assert "99999" not in (root / "sample.py").read_text()
    finally:
        runner.close()


def suite_module():
    path = Path(__file__).parents[1] / "experiments" / "ablations" / "run_ablation.py"
    spec = importlib.util.spec_from_file_location("salt_ablation_suite", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_evaluation_counts_invalid_and_missing_files(tmp_path, monkeypatch):
    suite = suite_module()
    root = tmp_path / "data" / "toy"
    (root / "original_repo").mkdir(parents=True)
    (root / "original_repo" / "a.py").write_text("def f(x: int) -> int:\n    return x\n")
    (root / "original_repo" / "b.py").write_text("def g(y: str) -> str:\n    return y\n")
    output = tmp_path / "work"
    (output / "toy").mkdir(parents=True)
    (output / "toy" / "a.py").write_text("def broken(:\n")
    monkeypatch.setattr(suite.evaluation, "DATA_ROOT", tmp_path / "data")
    slots = suite.fixed_slots("toy", tmp_path / "data")
    measured = suite.evaluate_fixed("toy", output, slots)
    assert measured["total"] == 4
    assert measured["exact_correct"] == 0
    assert measured["coverage"] == 0
    assert len(measured["wrong"]) == 4


def test_prepare_only_separates_conditions_and_detects_changed_input(tmp_path):
    suite = suite_module()
    data = tmp_path / "data"
    for subdir, source in [("original_repo", "def f(x: int) -> int:\n    return x\n"),
                           ("repo_stripped", "def f(x):\n    return x\n")]:
        (data / "toy" / subdir).mkdir(parents=True)
        (data / "toy" / subdir / "a.py").write_text(source)
    args = ["--projects", "toy", "--source-root", str(data), "--output-root", str(tmp_path / "output"), "--prepare-only"]
    assert suite.main(args) == 0
    assert suite.main(args) == 0
    for variant in suite.VARIANTS:
        run = tmp_path / "output" / "cerebras-gpt" / variant / "run1"
        assert (run / "work" / "toy" / "a.py").read_text() == "def f(x):\n    return x\n"
        config = json.loads((run / "config.json").read_text())
        assert len(config["identity"]["input_manifests"]["toy"]["slots"]) == 2
        assert config["identity"]["overrides"] == suite.VARIANTS[variant]
    (data / "toy" / "repo_stripped" / "a.py").write_text("def f(x):\n    return x + 1\n")
    with pytest.raises(RuntimeError, match="Configuration/code/input changed"):
        suite.main(args)


def statistics_module():
    path = Path(__file__).parents[1] / "experiments" / "ablations" / "summarize_ablation.py"
    spec = importlib.util.spec_from_file_location("salt_ablation_statistics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_signed_rank_handles_ties_zeros_and_holm():
    stats = statistics_module()
    assert stats.exact_signed_rank([0, 0]) == 1
    assert stats.exact_signed_rank([1] * 12) == 2 / 4096
    assert stats.exact_signed_rank([1, -1]) == 1
    assert stats.exact_signed_rank([0, 1, 1, 1]) == 0.25
    assert stats.holm([0.01, 0.03, 0.04]) == [0.03, 0.06, 0.06]


def test_statistics_pairs_repeated_runs_by_project_and_withholds_missing_usage(tmp_path):
    stats = statistics_module()
    for variant in ["full", *stats.COMPARISONS]:
        for run in [1, 2]:
            root = tmp_path / variant / f"run{run}"
            root.mkdir(parents=True)
            (root / "config.json").write_text(json.dumps({"identity": {"projects": ["a", "b"]}}))
            records = {}
            for project in ["a", "b"]:
                records[project] = {
                    "done": True, "run": run, "total": 10, "exact_correct": 8,
                    "exact_acc": 0.8, "coverage": 1, "llm_calls": 5 if variant == "full" else 6,
                    "tokens_sent": 20, "tokens_received": 2,
                    "token_usage_complete": variant != "no_static_filling",
                    "elapsed_sec": 1, "failed_aider_attempts": 0,
                }
            (root / "progress.json").write_text(json.dumps(records))
    rows, summary = stats.summarize(tmp_path)
    assert len(rows) == 16
    call_comparisons = [c for c in summary["comparisons"] if c["metric"] == "llm_calls"]
    assert all(c["macro_mean_delta"] == 1 for c in call_comparisons)
    assert all(c["paired_runs_per_project"] == {"a": 2, "b": 2} for c in call_comparisons)
    incomplete = next(c for c in summary["comparisons"] if c["metric"] == "total_tokens" and c["variant"] == "no_static_filling")
    assert incomplete["status"] == "incomplete"
    assert incomplete["two_sided_exact_signed_rank_p"] is None
