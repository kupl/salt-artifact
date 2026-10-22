# Paper artifacts

| Directory | Contents |
|---|---|
| [rq1](rq1/README.md) | Selected Aider/SALT measurements, specialized baseline evidence, prediction snapshots and LLM interaction logs |
| [rq2](rq2/README.md) | Selected GPT-5.5 sample runs, sample manifests and Table V |
| [rq3](rq3/README.md) | Selected GPT-OSS ablations, static inference and Tables VI–VII |

Run `python scripts/verify_artifacts.py` from the repository root to check hashes, prediction snapshots, interaction logs and reconstructed tables without model access. See [REPRODUCING.md](../REPRODUCING.md) for new experiments. Each RQ1–RQ3 folder has a manifest identifying its published evidence. Excluded runs and exploratory files are preserved in the local, Git-ignored `backup/` directory and are not part of this artifact.

RQ4 is a qualitative case study using the selected RQ1 evidence; it has no separate result directory. Result tables omit execution dates. Original logs and source metadata retain their recorded timestamps and source paths.
