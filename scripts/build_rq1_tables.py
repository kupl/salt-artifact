#!/usr/bin/env python3
"""Build the selected RQ1 Aider/SALT results, without timestamps in tables."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rq1"
REFERENCE = OUT / "reference.json"
MODELS = {"gemma": "Gemma4", "gptoss": "GPT-OSS", "glm": "GLM-4.7"}


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def load_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def signed_rank_p(differences):
    """Exact one-sided signed-rank test, zero removal and average tied ranks."""
    nonzero = [d for d in differences if d]
    ordered = sorted(set(abs(d) for d in nonzero))
    ranks, offset = {}, 0
    for value in ordered:
        count = sum(abs(d) == value for d in nonzero)
        ranks[value] = 2 * offset + count + 1  # doubled average rank
        offset += count
    positive = sum(ranks[abs(d)] for d in nonzero if d > 0)
    sums = [0]
    for d in nonzero:
        sums += [s + ranks[abs(d)] for s in sums]
    return positive / 2, sum(s >= positive for s in sums) / len(sums)


def build():
    provenance = json.loads((OUT / "provenance.json").read_text())
    for relative, digest in provenance["reference_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"RQ1 input changed: {relative}")
    paper = json.loads(REFERENCE.read_text())
    projects, summaries, by_run = [], [], {}
    for prefix, model in MODELS.items():
        for system in ("aider", "salt"):
            name = f"{prefix}_{system}"
            reference = next(r for r in paper["runs"] if r["run"] == name)
            evaluation = ROOT / provenance["evaluation_files"][name]
            progress = json.loads((OUT / f"progress/{name}.json").read_text())
            progress = {p.removesuffix("_1234"): r for p, r in progress.items()}
            rows = []
            for evaluation_row in load_rows(evaluation):
                project = evaluation_row["project"]
                correct, total = int(evaluation_row["exact_correct"]), int(evaluation_row["total"])
                usage = progress[project]
                rows.append({"run": name, "model": model, "system": "Aider" if system == "aider" else "SALT",
                             "project": project, "correct_slots": correct, "evaluated_slots": total,
                             "accuracy_pct": f"{100 * correct / total:.2f}", "llm_calls": usage["llm_calls"],
                             "input_tokens": usage["tokens_sent"], "output_tokens": usage["tokens_received"]})
            assert len(rows) == 12 and {r["project"] for r in rows} == set(progress)
            rows.sort(key=lambda r: r["project"])
            projects.extend(rows)
            by_run[name] = {r["project"]: r for r in rows}
            correct, total = sum(r["correct_slots"] for r in rows), sum(r["evaluated_slots"] for r in rows)
            assert total == 12984
            usage = {k: sum(r[k] for r in rows) for k in ("llm_calls", "input_tokens", "output_tokens")}
            assert all(usage[k] == reference[k] for k in usage)
            assert correct == (9353 if name == "gemma_aider" else reference["paper_exact_correct"])
            summaries.append({"model": model, "system": rows[0]["system"], "correct_slots": correct,
                              "evaluated_slots": total, "accuracy_pct": f"{100 * correct / total:.2f}", **usage})
    gemma_wrong = json.loads((ROOT / provenance["gemma_aider_wrong_slots"]).read_text())
    for project, row in by_run["gemma_aider"].items():
        assert len(gemma_wrong[project]) == row["evaluated_slots"] - row["correct_slots"]

    table_iv = []
    for project in [*sorted(by_run["gemma_aider"]), "Overall"]:
        row = {"project": project}
        for prefix, model in MODELS.items():
            for system in ("aider", "salt"):
                current = (next(r for r in summaries if r["model"] == model and r["system"].lower() == system)
                           if project == "Overall" else by_run[f"{prefix}_{system}"][project])
                row[f"{prefix}_{system}_accuracy_pct"] = current["accuracy_pct"]
            for metric in ("llm_calls", "tokens_m"):
                for system in ("aider", "salt"):
                    current = (next(r for r in summaries if r["model"] == model and r["system"].lower() == system)
                               if project == "Overall" else by_run[f"{prefix}_{system}"][project])
                    row[f"{prefix}_{system}_{metric}"] = (current[metric] if metric == "llm_calls" else
                        f"{(current['input_tokens'] + current['output_tokens']) / 1_000_000:.2f}")
        table_iv.append(row)

    statistics = []
    for prefix, model in MODELS.items():
        for metric in ("accuracy", "llm_calls", "total_tokens"):
            differences = []
            for project in sorted(by_run[f"{prefix}_aider"]):
                a, s = (by_run[f"{prefix}_{system}"][project] for system in ("aider", "salt"))
                if metric == "accuracy":
                    delta = Fraction(s["correct_slots"], s["evaluated_slots"]) - Fraction(a["correct_slots"], a["evaluated_slots"])
                elif metric == "llm_calls":
                    delta = a[metric] - s[metric]
                else:
                    delta = a["input_tokens"] + a["output_tokens"] - s["input_tokens"] - s["output_tokens"]
                differences.append(delta)
            w_plus, p = signed_rank_p(differences)
            statistics.append({"model": model, "metric": metric, "projects": len(differences),
                               "wins": sum(d > 0 for d in differences), "ties": sum(d == 0 for d in differences),
                               "losses": sum(d < 0 for d in differences), "w_plus": w_plus,
                               "p_one_sided_exact": p, "alternative": "SALT benefit > 0", "adjustment": "none"})
    latex = "".join(" & ".join(str(v).replace("_", r"\_") for v in row.values()) + r" \\" + "\n" for row in table_iv)
    return {"table_iii.csv": csv_text(summaries), "project_results.csv": csv_text(projects),
            "table_iv.csv": csv_text(table_iv), "table_iv_rows.tex": latex,
            "paired_statistics.csv": csv_text(statistics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check saved tables without writing")
    args = parser.parse_args()
    for name, content in build().items():
        path = OUT / name
        if args.check:
            if path.read_bytes() != content.encode():
                raise ValueError(f"RQ1 table differs: {name}")
        else:
            path.write_bytes(content.encode())
    print("Verified selected RQ1 results: 6 configurations, 72 project rows, Gemma+Aider 9353/12984 (72.03%).")


if __name__ == "__main__":
    main()
