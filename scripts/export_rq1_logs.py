#!/usr/bin/env python3
"""Collect or verify the archived RQ1 logs; no inference or third-party packages.

The historical runner counts one invocation per [PROMPT] block and takes its
first Tokens line. Keep subsequent Aider retry output, but report it separately.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results/rq1"
DEFAULT_OUTPUT = ROOT / "results/rq1/llm_logs"
TYPEGEN: Path | None = None
TYPEGEN_SUMMARY_SHA = "994bd47519587ef579fe05a2469641cf509d2e123d66491aeec8fddc070e9b42"
TYPEGEN_EVALUATION = "results/rq1/baselines/typegen/evaluation.csv"
RQ1_PROVENANCE = "results/rq1/provenance.json"
PROJECTS = {"black", "fastapi", "flake8", "flask", "poetry", "pre-commit",
            "pre-commit-hooks", "private-gpt", "rich", "typer", "urllib3", "vnpy"}
RUNS = {"gemma_aider", "gemma_salt", "gptoss_aider", "gptoss_salt", "glm_aider", "glm_salt"}
PROMPT = re.compile(r"(?m)^\[PROMPT\] ")
TOKENS = re.compile(r"Tokens:\s*([\d,]+) sent,\s*(?:([\d,]+) reasoning,\s*)?([\d,]+) received\.")
# Fail without printing credential values. This is a targeted scan, not a proof
# that arbitrary secrets cannot occur in source-code examples or model output.
SECRET_PATTERNS = {
    "provider_token": re.compile(rb"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|csk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "bearer_token": re.compile(rb"(?i)authorization[\s\x22\x27:=]+bearer\s+[A-Za-z0-9._~+/-]{20,}"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_secrets(data, label):
    for kind, pattern in SECRET_PATTERNS.items():
        require(not pattern.search(data), f"Credential scan blocked {label}: {kind} (value withheld)")
    for key, value in os.environ.items():
        if re.search(r"(?:API_KEY|TOKEN|SECRET|PASSWORD)$", key) and len(value) >= 12:
            require(value.encode() not in data, f"Credential scan blocked {label}: environment secret (value withheld)")


def prepare_public_bytes(data, label):
    # Demonstration snippets can contain credential-shaped example values.
    # Mask only the Bearer value, preserving the prompt and its JSON syntax.
    locations = []

    def mask(match):
        prefix_end = re.search(rb"(?i)bearer\s+", match.group()).end()
        locations.append({"kind": "bearer_token", "source_byte_offset": match.start() + prefix_end})
        return match.group()[:prefix_end] + b"[REDACTED_BEARER_TOKEN]"

    public = SECRET_PATTERNS["bearer_token"].sub(mask, data)
    check_secrets(public, label)
    return public, locations


def canonical_project(name):
    return {"flask_1234": "flask", "fastapi_1234": "fastapi"}.get(name, name)


def token_values(match):
    sent, reasoning, received = match.groups()
    return (int(sent.replace(",", "")), int(received.replace(",", "")),
            int((reasoning or "0").replace(",", "")))


def analyze_aider(data):
    text = data.decode("utf-8")
    blocks = PROMPT.split(text)[1:]
    require(bool(blocks), "Aider log contains no prompt records")
    first_totals, all_totals = [0, 0, 0], [0, 0, 0]
    usage_lines, missing, observations = 0, 0, []
    for index, block in enumerate(blocks, 1):
        matches = list(TOKENS.finditer(block))
        usage_lines += len(matches)
        if matches:
            first_totals = [a + b for a, b in zip(first_totals, token_values(matches[0]))]
        else:
            missing += 1
            observations.append({"record": index, "kind": "no_usage_line",
                                 "target": block.splitlines()[0]})
        for match in matches:
            all_totals = [a + b for a, b in zip(all_totals, token_values(match))]
    return {
        "records": len(blocks), "llm_calls": len(blocks),
        "input_tokens": first_totals[0], "output_tokens": first_totals[1],
        "reasoning_tokens": first_totals[2], "usage_lines": usage_lines,
        "extra_usage_lines": usage_lines - (len(blocks) - missing),
        "records_without_usage": missing, "empty_completions": 0,
        "all_usage_input_tokens": all_totals[0], "all_usage_output_tokens": all_totals[1],
    }, observations


def analyze_typegen(data):
    records = json.loads(data)
    require(isinstance(records, list) and bool(records), "TypeGen results must be a nonempty list")
    require(all(isinstance(r.get("prompt"), str) and r["prompt"] for r in records), "Missing TypeGen prompt")
    require(all(isinstance(r.get("completions"), list) for r in records), "Missing TypeGen completions field")
    observations = [{"record": i, "kind": "empty_completion",
                     "target": f"{r['file']}::{r['loc']}::{r['scope']}::{r['var_name']}"}
                    for i, r in enumerate(records, 1) if not any(r["completions"])]
    counts = {key: sum(r[key] for r in records)
              for key in ("input_tokens", "output_tokens", "reasoning_tokens")}
    calls = sum(bool(r["llm_call"]) for r in records)
    return {
        "records": len(records), "llm_calls": calls, **counts,
        "usage_lines": len(records), "extra_usage_lines": 0,
        "records_without_usage": 0, "empty_completions": len(observations),
        "all_usage_input_tokens": counts["input_tokens"],
        "all_usage_output_tokens": counts["output_tokens"],
    }, observations


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def derive_tables(manifest, read_archive):
    """Recompute coverage from decompressed contents, not stored coverage claims."""
    coverage, observations, summaries = [], [], []
    require({r["run"] for r in manifest["runs"]} == RUNS | {"typegen_gptoss"}, "Wrong RQ1 run set")
    require(len(manifest["runs"]) == 7, "Duplicate RQ1 run")
    expected_sources = set()
    for run in manifest["runs"]:
        name, kind = run["run"], run["format"]
        metadata = next(s for s in manifest["sources"] if s["run"] == name and s["kind"] == "metadata")
        expected_sources.add(metadata["archive"])
        progress = json.loads(read_archive(metadata))
        projects = progress["projects"] if kind == "typegen_results_json" else progress
        require({canonical_project(p) for p in projects} == PROJECTS and len(projects) == 12, f"Wrong project set: {name}")
        rows = []
        for project_key, reference in sorted(projects.items()):
            project = canonical_project(project_key)
            source = next(s for s in manifest["sources"] if s["run"] == name and s.get("project_key") == project_key)
            expected_sources.add(source["archive"])
            data = read_archive(source)
            counts, events = (analyze_typegen(data) if kind == "typegen_results_json" else analyze_aider(data))
            reference_counts = {
                "llm_calls": reference["llm_calls"],
                "input_tokens": reference["input_tokens" if kind == "typegen_results_json" else "tokens_sent"],
                "output_tokens": reference["output_tokens" if kind == "typegen_results_json" else "tokens_received"],
                "reasoning_tokens": reference["reasoning_tokens" if kind == "typegen_results_json" else "tokens_reasoning"],
            }
            require(all(counts[k] == v for k, v in reference_counts.items()), f"Usage mismatch: {name}/{project}")
            row = {"run": name, "project": project, "source_project_key": project_key,
                   "archive": source["archive"], **counts, "matches_reference_usage": True,
                   "evaluation_alignment": run["evaluation_alignment"]}
            rows.append(row)
            observations.extend({"run": name, "project": project, "archive": source["archive"], **e} for e in events)
        coverage.extend(rows)
        totals = {k: sum(r[k] for r in rows) for k in counts}
        require(all(totals[k] == run["reference_usage"][k] for k in ("llm_calls", "input_tokens", "output_tokens")), f"Paper totals mismatch: {name}")
        summaries.append({"run": name, "paper_tables": run["paper_tables"], "projects": len(rows),
                          **totals, "matches_reference_usage": True,
                          "evaluation_alignment": run["evaluation_alignment"]})
    require(len(manifest["sources"]) == 91 and len(expected_sources) == 91, "Missing/duplicate/unexpected source files")
    require(expected_sources == {s["archive"] for s in manifest["sources"]}, "Unexpected source file")
    return {"coverage.csv": csv_text(coverage), "run_summary.csv": csv_text(summaries),
            "observations.csv": csv_text(observations)}


def reference_data():
    return json.loads((PAPER / "reference.json").read_text())


def verify(output):
    manifest = json.loads((output / "manifest.json").read_text())
    require(manifest["schema_version"] == 1, "Unsupported manifest schema")
    for rel, digest in manifest["references"].items():
        require(sha((ROOT / rel).read_bytes()) == digest, f"Changed reference: {rel}")
    require(set(manifest["references"]) == {"results/rq1/reference.json", TYPEGEN_EVALUATION, RQ1_PROVENANCE}, "Wrong reference set")
    selected = json.loads((ROOT / RQ1_PROVENANCE).read_text())
    gemma_eval = selected["evaluation_files"]["gemma_aider"]
    require(sha((ROOT / gemma_eval).read_bytes()) == selected["reference_sha256"][gemma_eval], "Selected Gemma evaluation changed")
    with (ROOT / gemma_eval).open(newline="") as stream:
        gemma_rows = list(csv.DictReader(stream))
    require(len(gemma_rows) == 12 and sum(int(r["exact_correct"]) for r in gemma_rows) == 9353 and
            sum(int(r["total"]) for r in gemma_rows) == 12984, "Selected Gemma evaluation totals changed")
    with (ROOT / TYPEGEN_EVALUATION).open(newline="") as stream:
        evaluation = list(csv.DictReader(stream))
    require({r["project"] for r in evaluation} == PROJECTS and len(evaluation) == 12, "Wrong TypeGen evaluation projects")
    require(sum(int(r["exact_correct"]) for r in evaluation) == 6039 and
            sum(int(r["total"]) for r in evaluation) == 12984, "TypeGen evaluation differs from Table III")
    paper = reference_data()
    for run in manifest["runs"]:
        if run["run"] in RUNS:
            ref = next(r for r in paper["runs"] if r["run"] == run["run"])
            require(run["reference_usage"] == {k: ref[k] for k in ("llm_calls", "input_tokens", "output_tokens")}, f"Changed paper usage: {run['run']}")
            alignment = "selected_result_re_evaluated" if run["run"] == "gemma_aider" else "paper_snapshot_aligned"
            require(run["evaluation_alignment"] == alignment and run["format"] == "aider_text" and run["paper_tables"] == "III/IV", "Changed Aider/SALT scope or alignment")
            src = next(s for s in paper["raw_sources"] if s["run"] == run["run"] and s["kind"] == "progress")
            meta = next(s for s in manifest["sources"] if s["run"] == run["run"] and s["kind"] == "metadata")
            require(meta["source_sha256"] == src["sha256"], "Changed frozen progress source")
        else:
            require(run["run"] == "typegen_gptoss", "Unknown run")
            require(run["evaluation_alignment"] == "usage_and_evaluation_totals_match_slot_alignment_not_audited" and run["format"] == "typegen_results_json" and run["paper_tables"] == "III", "Changed TypeGen scope or alignment")
            require(run["reference_usage"] == {"llm_calls": 13702, "input_tokens": 21484673, "output_tokens": 4365182}, "Changed TypeGen usage")
            meta = next(s for s in manifest["sources"] if s["run"] == run["run"] and s["kind"] == "metadata")
            require(meta["source_sha256"] == TYPEGEN_SUMMARY_SHA, "Changed TypeGen summary")

    def read_archive(source):
        path = output / source["archive"]
        require(path.resolve().is_relative_to(output.resolve()), "Archive path escapes bundle")
        compressed = path.read_bytes()
        require(sha(compressed) == source["archive_sha256"], f"Archive checksum mismatch: {source['archive']}")
        raw = gzip.decompress(compressed)
        require(len(raw) == source["published_bytes"] and sha(raw) == source["published_sha256"], f"Published checksum mismatch: {source['archive']}")
        if not source["redactions"]:
            require(source["published_sha256"] == source["source_sha256"] and source["published_bytes"] == source["source_bytes"], f"Unexplained source change: {source['archive']}")
        check_secrets(raw, source["archive"])
        return raw

    tables = derive_tables(manifest, read_archive)
    require(set(manifest["tables_sha256"]) == set(tables), "Wrong table set")
    for name, expected in tables.items():
        actual = (output / name).read_bytes()
        require(sha(actual) == manifest["tables_sha256"][name], f"Table checksum mismatch: {name}")
        require(actual == expected.encode(), f"Recomputed table differs: {name}")
    archives = {p.relative_to(output).as_posix() for p in output.rglob("*.gz")}
    require(archives == {s["archive"] for s in manifest["sources"]}, "Unexpected archive files")
    redactions = sum(len(s["redactions"]) for s in manifest["sources"])
    print(f"Verified 7 RQ1 runs, 84 project logs, 91 gzip archives; usage matches references; {redactions} recorded redactions.")


def build(output, repo_source, typegen_source):
    require(not output.exists() or not any(p.name != "README.md" for p in output.iterdir()), "Output already contains evidence; use a fresh --output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    paper = reference_data()
    manifest = {
        "schema_version": 1, "scope": "Selected RQ1 results, Tables III-IV; seven LLM configurations, twelve projects each",
        "content": "Archived UTF-8 Aider task-prompt/rendered-output logs and TypeGen prompt/completions results. Bearer credential-shaped values are masked; other bytes unchanged. Not full API wire traces.",
        "accounting": "Aider: one [PROMPT] block per historical llm_call, first Tokens line per block; all later usage lines are preserved and separately summed. TypeGen: recorded per-target usage.",
        "credential_scan": "Bearer values are masked with per-source byte offsets recorded. Provider-token/private-key patterns and literal environment credentials block export if detected. Not a comprehensive secret audit.",
        "references": {}, "runs": [], "sources": [], "tables_sha256": {},
    }
    for rel in ("results/rq1/reference.json", TYPEGEN_EVALUATION, RQ1_PROVENANCE):
        manifest["references"][rel] = sha((ROOT / rel).read_bytes())
    with tempfile.TemporaryDirectory(prefix=".rq1-logs-", dir=output.parent) as temp:
        staging = Path(temp)

        def archive(path, name, kind, project_key=None):
            raw = path.read_bytes()
            public, redactions = prepare_public_bytes(raw, str(path))
            project = canonical_project(project_key) if project_key else None
            rel = f"{name}/{project}/{path.name}.gz" if project else f"{name}/{path.name}.gz"
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as stream:
                with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
                    zipped.write(public)
            source = {"run": name, "kind": kind, "source_path": str(path.resolve()),
                      "source_sha256": sha(raw), "source_bytes": len(raw), "archive": rel,
                      "published_sha256": sha(public), "published_bytes": len(public), "redactions": redactions,
                      "archive_sha256": sha(target.read_bytes()), "archive_bytes": target.stat().st_size}
            if project_key:
                source["project_key"] = project_key
            manifest["sources"].append(source)

        for run in paper["runs"]:
            name = run["run"]
            if name not in RUNS:
                continue
            source = next(s for s in paper["raw_sources"] if s["run"] == name and s["kind"] == "progress")
            rel = Path(source["source_path"].split("/StaticTyper/", 1)[1])
            progress_path = repo_source / rel
            raw = progress_path.read_bytes()
            require(sha(raw) == source["sha256"], f"Progress differs from paper bundle: {name}")
            manifest["runs"].append({"run": name, "paper_tables": "III/IV", "format": "aider_text",
                "evaluation_alignment": "selected_result_re_evaluated" if name == "gemma_aider" else "paper_snapshot_aligned",
                "reference_usage": {k: run[k] for k in ("llm_calls", "input_tokens", "output_tokens")}})
            archive(progress_path, name, "metadata")
            for project in sorted(json.loads(raw)):
                archive(progress_path.parent / project / "aider.log", name, "interaction", project)
        summary_path = typegen_source / "summary.json"
        summary = summary_path.read_bytes()
        require(sha(summary) == TYPEGEN_SUMMARY_SHA, "TypeGen summary differs from selected RQ1 run")
        manifest["runs"].append({"run": "typegen_gptoss", "paper_tables": "III", "format": "typegen_results_json",
            "evaluation_alignment": "usage_and_evaluation_totals_match_slot_alignment_not_audited",
            "reference_usage": {"llm_calls": 13702, "input_tokens": 21484673, "output_tokens": 4365182}})
        archive(summary_path, "typegen_gptoss", "metadata")
        for project in sorted(json.loads(summary)["projects"]):
            archive(typegen_source / project / "results.json", "typegen_gptoss", "interaction", project)
        tables = derive_tables(manifest, lambda s: gzip.decompress((staging / s["archive"]).read_bytes()))
        for name, contents in tables.items():
            (staging / name).write_bytes(contents.encode())
            manifest["tables_sha256"][name] = sha(contents.encode())
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        verify(staging)
        output.mkdir(exist_ok=True)
        for path in staging.iterdir():
            shutil.move(str(path), output / path.name)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true", help="Collect the selected original local runs")
    action.add_argument("--verify", action="store_true", help="Verify the public bundle without original runs")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-source", type=Path, default=ROOT)
    parser.add_argument("--typegen-source", type=Path, default=TYPEGEN)
    args = parser.parse_args()
    try:
        if args.build:
            require(args.typegen_source is not None, "--typegen-source is required for --build")
            build(args.output, args.repo_source, args.typegen_source)
        else:
            verify(args.output)
    except (ValueError, KeyError, StopIteration, OSError) as error:
        parser.exit(1, f"RQ1 log verification failed: {error}\n")


if __name__ == "__main__":
    main()
