#!/usr/bin/env python3
"""Rebuild RQ2 and RQ3 tables from the selected published measurements."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def summarize(evaluations, progress):
    assert len(evaluations) == len(progress) == 12
    assert {r["project"] for r in evaluations} == set(progress)
    correct = sum(int(r["exact_correct"]) for r in evaluations)
    slots = sum(int(r["total"]) for r in evaluations)
    sent = sum(r["tokens_sent"] for r in progress.values())
    received = sum(r["tokens_received"] for r in progress.values())
    return {"correct_slots": correct, "evaluated_slots": slots,
            "accuracy_pct": f"{100 * correct / slots:.2f}",
            "llm_calls": sum(r["llm_calls"] for r in progress.values()),
            "input_tokens": sent, "output_tokens": received,
            "total_tokens_m": f"{(sent + received) / 1e6:.2f}"}


def tables():
    outputs = {}
    rq2 = RESULTS / "rq2"
    pairs, summary = {}, []
    for system in ("aider", "salt"):
        name = f"gpt55_{system}"
        evaluation = read_csv(rq2 / "evaluation" / f"{name}.csv")
        progress = read_json(rq2 / "progress" / f"{name}.json")
        aggregate = summarize(evaluation, progress)
        assert aggregate["evaluated_slots"] == 1606
        assert aggregate["correct_slots"] == (1489 if system == "aider" else 1495)
        assert aggregate["llm_calls"] == (640 if system == "aider" else 448)
        summary.append({"system": system, **aggregate,
                        "price_usd": f"{(5 * aggregate['input_tokens'] + 30 * aggregate['output_tokens']) / 1e6:.2f}"})
        for row in evaluation:
            project = row["project"]
            result = pairs.setdefault(project, {"project": project, "evaluated_slots": int(row["total"])})
            assert result["evaluated_slots"] == int(row["total"])
            result[f"{system}_accuracy_pct"] = f"{100 * int(row['exact_correct']) / int(row['total']):.2f}"
            result[f"{system}_calls"] = progress[project]["llm_calls"]
            result[f"{system}_price_usd"] = f"{(5 * progress[project]['tokens_sent'] + 30 * progress[project]['tokens_received']) / 1e6:.2f}"
    outputs["rq2/table_v.csv"] = csv_text([pairs[p] for p in sorted(pairs)])
    outputs["rq2/summary.csv"] = csv_text(summary)

    rq3 = RESULTS / "rq3"
    rows = []
    expected = {"full": (10914,12984,3167), "forward_only": (10025,12352,3666),
                "callee_first": (10602,12858,3373), "no_static_filling": (10784,12984,5069),
                "no_context_compression": (10817,12984,3554), "no_feedback_propagation": (10777,12984,3814)}
    for condition in expected:
        if condition == "full":
            evaluation = read_csv(RESULTS / "rq1/evaluation/gptoss_salt.csv")
            progress = read_json(RESULTS / "rq1/progress/gptoss_salt.json")
        elif condition in ("forward_only", "callee_first"):
            evaluation = read_csv(rq3 / "variants" / condition / "evaluation.csv")
            progress = read_json(rq3 / "variants" / condition / "progress.json")
        else:
            directory = rq3 / "components" / condition
            progress = read_json(directory / "progress.json")
            evaluation = [read_json(directory / "evaluation" / f"{p}.json") for p in sorted(progress)]
            source_rows = {r["project"]: r for r in read_csv(directory / "project_outcomes.csv")}
            for row in evaluation:
                p = row["project"]
                assert int(source_rows[p]["correct_slots"]) == row["exact_correct"] == progress[p]["exact_correct"]
                assert progress[p]["done"] and progress[p]["token_usage_complete"]
                assert int(source_rows[p]["llm_calls"]) == progress[p]["llm_calls"]
                assert int(source_rows[p]["input_tokens"]) == progress[p]["tokens_sent"]
                assert int(source_rows[p]["output_tokens"]) == progress[p]["tokens_received"]
        result = summarize(evaluation, progress)
        assert tuple(result[k] for k in ("correct_slots", "evaluated_slots", "llm_calls")) == expected[condition], (condition, result)
        rows.append({"condition": condition, **result,
                     "cost_usd": f"{(0.35 * result['input_tokens'] + 0.75 * result['output_tokens']) / 1e6:.2f}"})
    outputs["rq3/table_vi.csv"] = csv_text(rows)
    denominators = {r["project"]: int(r["total"]) for r in read_csv(RESULTS / "rq1/evaluation/gptoss_salt.csv")}
    rows, totals = [], []
    for system in ("hityper", "pyrefly", "salt"):
        evaluation = read_csv(rq3 / "static" / system / "evaluation.csv")
        assert {r["project"] for r in evaluation} == set(denominators)
        for row in evaluation:
            correct, inferred = int(row["exact_correct"]), int(row["total"])
            slots = denominators[row["project"]]
            rows.append({"system": system, "project": row["project"], "correct_slots": correct,
                         "inferred_slots": inferred, "all_slots": slots,
                         "recall_pct": f"{100 * correct / slots:.2f}", "precision_pct": f"{100 * correct / inferred:.2f}"})
        correct = sum(int(r["exact_correct"]) for r in evaluation)
        inferred = sum(int(r["total"]) for r in evaluation)
        totals.append({"system": system, "correct_slots": correct, "inferred_slots": inferred,
                       "all_slots": 12984, "recall_pct": f"{100 * correct / 12984:.2f}",
                       "precision_pct": f"{100 * correct / inferred:.2f}"})
    assert [(r["recall_pct"],r["precision_pct"]) for r in totals] == [("19.64","47.89"),("25.15","89.45"),("27.24","95.44")]
    outputs["rq3/table_vii.csv"] = csv_text(rows)
    outputs["rq3/static_summary.csv"] = csv_text(totals)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, text in tables().items():
        path = RESULTS / name
        if args.check:
            assert path.read_bytes() == text.encode(), f"Table differs: {name}"
        else:
            path.write_bytes(text.encode())
    print("Verified RQ2 Table V and RQ3 Tables VI-VII from selected evaluations and usage.")


if __name__ == "__main__":
    main()
