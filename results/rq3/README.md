# RQ3: ablations and static inference

Only the selected GPT-OSS experiment is included for each ablation condition. Full SALT reuses the selected GPT-OSS run in [RQ1](../rq1/README.md).

| Condition | Accuracy | Calls |
|---|---:|---:|
| Full SALT | 84.06% | 3,167 |
| ForwardOnly | 81.16% | 3,666 |
| CalleeFirst | 82.45% | 3,373 |
| NoStaticFill | 83.06% | 5,069 |
| NoCompression | 83.31% | 3,554 |
| NoFeedback | 83.00% | 3,814 |

- [table_vi.csv](table_vi.csv): all six conditions, with counts, usage and cost.
- `variants/`: selected ForwardOnly and CalleeFirst evaluation, errors and usage.
- `components/`: the three component runs, their project evaluations and usage.
- `predictions/`: Python snapshots for the three component runs and static SALT.
- `static/`: selected SALT, HiTyper and Pyrefly evaluations for Table VII.
- [table_vii.csv](table_vii.csv), [static_summary.csv](static_summary.csv): static inference recall and precision, using the full 12,984-slot benchmark for recall.
- `hints/evidence.json`: saved static-hint context/accuracy analysis used in RQ3.

ForwardOnly scores 12,352 slots and CalleeFirst 12,858; the remaining conditions score 12,984. These denominators are retained in the table. The CalleeFirst usage file is the selected saved source matching 3,373 calls; other exploratory ordering runs are excluded. Full-source alignment for the two legacy variants has not been verified, so their published evidence is evaluation and usage only. The hint-analysis file preserves the saved analysis; changing a selected evaluation does not automatically recompute its slot-level classifications.

After [setup](../../REPRODUCING.md), run from the repository root:

```bash
for variant in full forward_only callee_first no_static_filling no_context_compression no_feedback_propagation; do
  python scripts/reproduce.py rq3 --variant "$variant" --plan
done
python scripts/reproduce.py static --system salt --plan
python scripts/reproduce.py static --system pyrefly --plan
python scripts/build_paper_tables.py --check
```

Remove `--plan` to execute. Use the [HiTyper adapter](../../other_tools/HiTyper/README.md) for the third static baseline. Raw interaction logs are published for RQ1 only.
