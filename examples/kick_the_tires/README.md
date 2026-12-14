# Kick-the-Tires Example (Paper Figure 1)

This self-contained micro-benchmark reproduces the motivating example from **Section II (Figures 1, 3, and 5)** of the SALT paper without requiring API keys, network access, or the full TypyBench download.

## Layout

- `motivating_example/original_repo/example.py`: ground-truth annotated version.
- `motivating_example/repo_stripped/example.py`: partially unannotated input matching Figure 1.
- `split.json`: single-project split definition for the shared experiment runner and evaluator.

## Run

From the repository root, after activating the virtual environment:

```bash
python scripts/kick_the_tires.py
```

Add `--skip-artifacts` to skip re-verifying the 235 archived RQ1–RQ3 evidence files (completes in ~5 seconds). Add `--keep-output` to inspect the generated files under `reproduction_runs/kick_the_tires/`.

## Expected behavior

1. **Environment check**: confirms `vendor/aider` (`TypeAnnotationCoder`, `TypeRepoMap`), `libcst`, `jedi`, and `pyrefly` are installed in the active environment.
2. **Forward & backward static propagation (Figure 3)**: resolves 6 parameter annotations with 0 LLM calls (`pack(paths, name: str, msg: str)`, `internal(name: str)`, `external(name: str)`, and fully annotated `print_log(name: str, msg: str) -> None`).
3. **Query prioritization & type-guided context (Section III-B/C, Figure 5)**: ranks `example/pack` as the top LLM target (`impact=3`), formats the partial static hint (`paths: list[str] | Unknown`), and builds pruned code context where fully annotated callees (`print_log`, `get_paths`, `String.kind`) are collapsed to signatures.
4. **Pipeline dry-run & shared evaluation**: verifies `--dry-run` without API calls and runs `experiments/evaluate_typybench.py --precision-only` against `original_repo`, achieving **100.00% precision (6/6)** on statically inferred slots.
5. **Archived paper evidence check**: runs `scripts/verify_artifacts.py` to confirm all 235 published RQ1–RQ3 evidence files, 84 RQ1 interaction logs, and Tables III–VII match their checksums.
