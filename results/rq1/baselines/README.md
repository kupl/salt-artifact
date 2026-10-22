# Specialized baseline evidence

| Baseline | Included evidence | Coverage |
|---|---|---|
| TypeGen | Evaluation, errors and [LLM logs](../llm_logs/README.md) | 12 projects; 6,039/12,984 = 46.51%; 13,702 recorded calls |
| TypeT5 | Saved inferred-slot evaluation and errors | 12 projects; 8,998 correct of 12,937 inferred slots. The paper uses the full 12,984-slot denominator (69.30%). |
| TIGER | [Reproduction adapter](../../../other_tools/TIGER/README.md) | The selected complete 12-project prediction/evaluation files have not been located. |

The available older TIGER material covers nine projects. The available raw TypeT5 predictions do not reproduce the saved final evaluation when decoded directly. Those ambiguous/intermediate exports are preserved locally in backup, not presented here as the selected final paper runs. No missing projects or predictions were synthesized. The TypeT5 and TypeGen published evidence does not claim a new slot-by-slot alignment to a complete inferred source snapshot.

Use the [TIGER](../../../other_tools/TIGER/README.md), [TypeT5](../../../other_tools/TypeT5/README.md), and [TypeGen](../../../other_tools/TypeGen/README.md) instructions to run the specialized baselines. Select the same 12 projects and shared benchmark root.
