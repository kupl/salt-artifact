# Release validation

The public artifact is organized by RQ. The selected experiments can be verified without the local `backup/` directory or original run paths.

```bash
python -m pip check
python scripts/verify_artifacts.py
python -m pytest tests/test_reproduction.py tests/test_component_ablations.py tests/test_postprocess_namedtuple_elements.py tests/test_rq1_logs.py
python scripts/prepare_typybench.py --data-root "$TYPYBENCH_ROOT" --verify-only --sample
```

Checks cover installation, imports and packaged resources; the official 12-project input hashes and seed-42 sample; command planning; zero-LLM static inference/evaluation; ablation policies; selected-table reconstruction; prediction archive contents; and RQ1 interaction-log checksums and accounting. RQ4 is qualitative and has no separate replay or sampling test.

Validation used a separate export of the Git index with no `backup/` directory. Both distributions installed as non-editable wheels, `pip check` passed, and all 31 release tests passed. The artifact verifier checked 235 evidence files; all 12 projects passed original, stripped and sampled input verification.

The Gemma+Aider snapshot was re-evaluated on all 12 projects: 9,353/12,984 (72.03%), including a replay from the published prediction archive. Its existing evaluation columns matched and the wrong-slot JSON was byte-identical. The selected RQ1 tables use this result.

RQ1 contains 84 project interaction files and seven metadata files. Three Bearer-token-shaped example values in TypeGen prompts are masked, with hashes and source byte offsets recorded; other original transcript bytes are preserved. The logs are saved task/output transcripts, not complete API wire payloads.

No paid LLM matrix or GPU baseline was rerun. The [specialized baseline coverage notes](../results/rq1/baselines/README.md) record unavailable selected TIGER outputs and TypeT5 source-alignment limits. Verification checks the included evidence and does not claim those missing outputs were recovered.
