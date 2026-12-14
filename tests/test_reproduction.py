"""Release integration checks: no hosted model calls or private data required."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, env=None):
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env,
                          text=True, capture_output=True, check=True)


def test_published_artifacts_rebuild_without_dataset_or_key(tmp_path):
    result = run(ROOT / "scripts/verify_artifacts.py", "--output-root", tmp_path)
    assert "Verified selected RQ1-RQ3 artifacts" in result.stdout
    rows = (tmp_path / "table_vi_all_conditions.csv").read_text().splitlines()
    assert len(rows) == 7


def test_vendor_imports_outside_repository(tmp_path):
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'vendor')!r}); "
            "from aider.coders.type_annotation_coder import TypeAnnotationCoder; "
            "from aider.type_repomap import TypeRepoMap; import aider.main; "
            "from importlib.resources import files; "
            "assert files('aider').joinpath('queries/tree-sitter-language-pack/python-tags.scm').is_file()")
    run("-I", "-c", code, cwd=tmp_path)


def test_dataset_preparation_entrypoint_imports(tmp_path):
    result = run(ROOT / "scripts/prepare_typybench.py", "--help", cwd=tmp_path)
    assert "--sample" in result.stdout and "--verify-only" in result.stdout


@pytest.mark.parametrize("args,required", [
    (["rq1", "--model", "cerebras-glm47", "--system", "salt"], ["--temperature 1", "--aider-map-tokens 49152"]),
    (["rq1", "--system", "aider"], ["--aider-only", "--context-mode full"]),
    (["rq2"], ["--model openai-gpt55", "--sample-manifest auto", "--precision-only"]),
    (["rq3", "--variant", "forward_only"], ["--pyrefly-params-llm"]),
    (["rq3", "--variant", "callee_first"], ["--pure-callee-first-llm"]),
    (["rq3", "--variant", "no_context_compression"], ["--variants no_context_compression", "--aider-source-root"]),
    (["static", "--system", "pyrefly"], ["--pyrefly-only", "--precision-only"]),
    (["static", "--system", "salt"], ["--static-only", "--precision-only"]),
])
def test_paper_command_plans_do_not_create_outputs(tmp_path, args, required):
    output = tmp_path / "not-created"
    result = run(ROOT / "scripts/reproduce.py", *args, "--output-root", output, "--plan")
    for value in required:
        assert value in result.stdout
    assert not output.exists()
    assert "jinja2" not in result.stdout


def test_custom_dataset_static_run_and_evaluation(tmp_path):
    data = tmp_path / "data"
    original = data / "toy/original_repo"
    stripped = data / "toy/repo_stripped"
    original.mkdir(parents=True)
    stripped.mkdir()
    (original / "sample.py").write_text("def f() -> int:\n    return 1\n")
    (stripped / "sample.py").write_text("def f():\n    return 1\n")
    (data / "split.json").write_text(json.dumps({"test1": ["toy"]}))
    env = dict(os.environ, TYPYBENCH_ROOT=str(data), PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    output = tmp_path / "output"
    run("experiments/my_experiment_pipeline.py", "--model", "cerebras-gpt", "--static-only",
        "--projects", "toy", "--output-root", output, env=env)
    work = output / "processed_typybench_pipeline_static_run1"
    progress = json.loads((output / "logs/typybench_pipeline_static_run1/progress.json").read_text())
    assert progress["toy"]["done"] and progress["toy"]["llm_calls"] == 0
    assert "-> int" in (work / "toy/sample.py").read_text()
    evaluate = tmp_path / "evaluation"
    run("experiments/evaluate_typybench.py", "--work-dir", work, "--projects", "toy",
        "--no-parallel", "--output-dir", evaluate, env=env)
    assert len(list(evaluate.glob("*.csv"))) == 1
    assert json.loads(next(evaluate.glob("*_wrong.json")).read_text()) == {}


def load_experiment():
    sys.path.insert(0, str(ROOT / "experiments"))
    import my_experiment_pipeline
    return my_experiment_pipeline


def test_inference_exception_is_not_marked_success(tmp_path, monkeypatch):
    import run_type_inference as rti
    experiment = load_experiment()
    closed = []

    class BrokenRunner:
        def __init__(self, **kwargs):
            pass

        def run(self):
            raise RuntimeError("inference failed")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(rti, "TypeInferenceRunner", BrokenRunner)
    monkeypatch.setattr(experiment, "_load_pipeline", lambda **kwargs: rti)
    with pytest.raises(RuntimeError, match="inference failed"):
        experiment.process_project(tmp_path, tmp_path / "logs", False, False, True, None, 1)
    assert closed == [True]


def test_static_run_and_dry_run_under_dot_directory_parent(tmp_path):
    """Regression: parent dot-directories must not hide project .py files, and --dry-run must not crash."""
    hidden_root = tmp_path / ".hidden_workspace"
    data = hidden_root / "data"
    original = data / "toy/original_repo"
    stripped = data / "toy/repo_stripped"
    original.mkdir(parents=True)
    stripped.mkdir()
    (original / "sample.py").write_text(
        "def callee(x: str) -> str:\n    return x\n\ndef caller(y: str) -> str:\n    return callee(y)\n"
    )
    (stripped / "sample.py").write_text(
        "def callee(x: str) -> str:\n    return x\n\ndef caller(y):\n    return callee(y)\n"
    )
    (data / "split.json").write_text(json.dumps({"test1": ["toy"]}))
    env = dict(
        os.environ,
        TYPYBENCH_ROOT=str(data),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    )

    static_out = hidden_root / "static_out"
    run("experiments/my_experiment_pipeline.py", "--model", "cerebras-gpt", "--static-only",
        "--projects", "toy", "--output-root", static_out, env=env)
    work = static_out / "processed_typybench_pipeline_static_run1"
    inferred = (work / "toy/sample.py").read_text()
    assert "def caller(y: str)" in inferred

    dry_out = hidden_root / "dry_out"
    run("experiments/my_experiment_pipeline.py", "--model", "cerebras-gpt", "--dry-run",
        "--projects", "toy", "--output-root", dry_out, env=env)
    progress = json.loads((dry_out / "logs/typybench_pipeline_cerebras-gpt_run1/progress.json").read_text())
    assert progress["toy"]["status"] == "dry_run" and progress["toy"]["llm_calls"] == 0


def test_kick_the_tires_script_passes(tmp_path):
    result = run(ROOT / "scripts/kick_the_tires.py", "--skip-artifacts", "--output-root", tmp_path / "ktt")
    assert "[OK] Kick-the-Tires passed" in result.stdout
    assert "100.00%" in result.stdout


def test_pyrefly_infer_respects_project_search_path_under_hyphenated_parent(tmp_path):
    """Regression: pyrefly infer must not walk up to an enclosing pyproject.toml and emit broken imports."""
    import ast
    import run_type_inference as rti

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "enclosing"\n')
    proj = tmp_path / "runs" / "hyphen-dir" / "mypkg_repo"
    pkg = proj / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models.py").write_text("class Item:\n    pass\n")
    (pkg / "service.py").write_text(
        "from .models import Item\n\ndef make_item():\n    return Item()\n"
    )

    assert rti.run_pyrefly(proj, parameter_types=True)
    inferred = (pkg / "service.py").read_text()
    ast.parse(inferred)
    assert "hyphen-dir" not in inferred
    assert "-> Item:" in inferred
