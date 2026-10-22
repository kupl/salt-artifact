#!/usr/bin/env python3
"""Per-project outcomes and paired project-level statistics for the ablation suite."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


COMPARISONS = ("no_static_filling", "no_context_compression", "no_feedback_propagation")
METRICS = ("accuracy_pct", "llm_calls", "total_tokens")


def exact_signed_rank(differences):
    """Two-sided exact sign randomization of the Wilcoxon signed-rank statistic.

    Zero differences are omitted. Tied absolute differences receive average
    ranks. Enumerating signs remains exact with ties, unlike a tie-free table.
    """
    values = [value for value in differences if value != 0]
    if not values:
        return 1.0
    if len(values) > 20:
        raise ValueError("Exact sign enumeration is limited to 20 paired projects")
    order = sorted(range(len(values)), key=lambda i: abs(values[i]))
    doubled_ranks = [0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and abs(values[order[stop]]) == abs(values[order[start]]):
            stop += 1
        for i in order[start:stop]:
            doubled_ranks[i] = (start + 1) + stop
        start = stop
    observed = abs(sum(rank if value > 0 else -rank for rank, value in zip(doubled_ranks, values)))
    extreme = sum(abs(sum(sign * rank for sign, rank in zip(signs, doubled_ranks))) >= observed
                  for signs in itertools.product((-1, 1), repeat=len(values)))
    return extreme / (2 ** len(values))


def bootstrap_mean_ci(differences, samples=10000, seed=42):
    rng = random.Random(seed)
    n = len(differences)
    estimates = sorted(mean(rng.choices(differences, k=n)) for _ in range(samples))
    return [estimates[int((samples - 1) * 0.025)], estimates[int((samples - 1) * 0.975)]]


def holm(p_values):
    ordered = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(ordered):
        running = max(running, min(1.0, p_values[index] * (len(p_values) - rank)))
        adjusted[index] = running
    return adjusted


def summarize(root: Path):
    rows = []
    expected = defaultdict(set)
    for path in sorted(root.glob("*/run*/config.json")):
        variant = path.parent.parent.name
        config = json.loads(path.read_text())["identity"]
        expected[variant].update(config["projects"])
        progress = path.with_name("progress.json")
        if not progress.exists():
            continue
        for project, record in json.loads(progress.read_text()).items():
            if not record.get("done"):
                continue
            rows.append({
                "variant": variant, "run": record["run"], "project": project,
                "total_slots": record["total"], "correct_slots": record["exact_correct"],
                "accuracy_pct": 100 * record["exact_acc"], "coverage_pct": 100 * record["coverage"],
                "llm_calls": record["llm_calls"], "input_tokens": record["tokens_sent"],
                "output_tokens": record["tokens_received"],
                "total_tokens": record["tokens_sent"] + record["tokens_received"],
                "token_usage_complete": record["token_usage_complete"],
                "elapsed_sec": record["elapsed_sec"], "failed_aider_attempts": record["failed_aider_attempts"],
            })
    if rows:
        with (root / "project_outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    indexed = {(row["variant"], row["project"], row["run"]): row for row in rows}
    comparisons = []
    for metric in METRICS:
        for variant in COMPARISONS:
            target = expected["full"] | expected[variant]
            deltas = {}
            paired_run_counts = {}
            for project in sorted(target):
                runs = sorted({row["run"] for row in rows if row["project"] == project})
                paired = []
                for run_id in runs:
                    full = indexed.get(("full", project, run_id))
                    ablated = indexed.get((variant, project, run_id))
                    if full is None or ablated is None:
                        continue
                    if full["total_slots"] != ablated["total_slots"]:
                        raise RuntimeError(f"Different denominators: {variant}/{project}/run{run_id}")
                    if metric == "total_tokens" and not (full["token_usage_complete"] and ablated["token_usage_complete"]):
                        continue
                    paired.append(ablated[metric] - full[metric])
                if paired:
                    deltas[project] = mean(paired)
                    paired_run_counts[project] = len(paired)
            complete = bool(target) and set(deltas) == target and len(deltas) >= 2
            values = list(deltas.values())
            comparisons.append({
                "variant": variant, "metric": metric, "delta_direction": "ablation_minus_full",
                "status": "complete" if complete else "incomplete",
                "paired_projects": len(values), "expected_projects": len(target),
                "paired_runs_per_project": paired_run_counts,
                "project_deltas": deltas,
                "macro_mean_delta": mean(values) if values else None,
                "paired_project_bootstrap_95_ci": bootstrap_mean_ci(values) if complete else None,
                "two_sided_exact_signed_rank_p": exact_signed_rank(values) if complete else None,
                "holm_p": None,
            })
    for metric in METRICS:
        family = [row for row in comparisons if row["metric"] == metric]
        if all(row["status"] == "complete" for row in family):
            adjusted = holm([row["two_sided_exact_signed_rank_p"] for row in family])
            for row, value in zip(family, adjusted):
                row["holm_p"] = value
    payload = {
        "paired_unit": "project; repeated runs are averaged within matched project/run pairs",
        "ci": "percentile bootstrap of paired project deltas; 10000 draws; seed 42",
        "test": "two-sided exact Wilcoxon sign randomization; drop zeros; average tied ranks",
        "multiplicity": "Holm correction across the three ablations, separately for each metric",
        "comparisons": comparisons,
    }
    (root / "paired_statistics.json").write_text(json.dumps(payload, indent=2) + "\n")
    return rows, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Model directory, e.g. ablation_runs/gemma")
    args = parser.parse_args()
    rows, statistics = summarize(args.root.resolve())
    print(f"Saved {len(rows)} project/run outcomes and {len(statistics['comparisons'])} paired comparisons to {args.root}")


if __name__ == "__main__":
    main()
