"""Check historical accounting and lossless public interaction-log archives."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rq1_logs", ROOT / "scripts/export_rq1_logs.py")
logs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(logs)


def test_retry_usage_is_preserved_but_not_added_to_historical_counter():
    data = b"""[PROMPT] one (context=full, file=x.py)
task
Tokens: 1,000 sent, 20 reasoning, 30 received.
retry
Tokens: 200 sent, 5 reasoning, 10 received.
[PROMPT] two (context=filtered)
task
Tokens: 400 sent, 15 received.
[PROMPT] three (context=full, file=y.py)
task without recorded usage
"""
    counts, events = logs.analyze_aider(data)
    assert counts["llm_calls"] == 3
    assert counts["input_tokens"] == 1400
    assert counts["output_tokens"] == 45
    assert counts["reasoning_tokens"] == 20
    assert counts["all_usage_input_tokens"] == 1600
    assert counts["all_usage_output_tokens"] == 55
    assert counts["extra_usage_lines"] == 1
    assert counts["records_without_usage"] == 1
    assert events[0]["record"] == 3


def test_empty_typegen_completions_are_retained():
    data = b'''[{"file":"x.py", "loc":"f@global", "scope":"return",
    "var_name":"f", "prompt":"infer f", "completions":[],
    "llm_call":true, "input_tokens":9, "output_tokens":0, "reasoning_tokens":0}]'''
    counts, events = logs.analyze_typegen(data)
    assert counts["records"] == counts["llm_calls"] == 1
    assert counts["empty_completions"] == 1
    assert events[0]["kind"] == "empty_completion"
    with pytest.raises(ValueError, match="Missing TypeGen prompt"):
        logs.analyze_typegen(data.replace(b'"infer f"', b'""'))


def test_credentials_block_export_without_disclosing_value(monkeypatch):
    secret = "csk-" + "synthetic" * 5
    with pytest.raises(ValueError, match="value withheld") as error:
        logs.check_secrets(secret.encode(), "sample.log")
    assert secret not in str(error.value)
    monkeypatch.setenv("RQ1_TEST_API_KEY", "fictional-test-credential")
    with pytest.raises(ValueError, match="environment secret"):
        logs.check_secrets(b"fictional-test-credential", "sample.log")


def test_bearer_redaction_preserves_json_and_records_original_offset():
    import json

    value = "example" * 5
    original = json.dumps({"prompt": "headers = {'Authorization': 'Bearer " + value + "'}"}).encode()
    public, locations = logs.prepare_public_bytes(original, "sample.json")
    assert value.encode() not in public
    assert "[REDACTED_BEARER_TOKEN]" in json.loads(public)["prompt"]
    assert len(locations) == 1
    assert original[locations[0]["source_byte_offset"]:].startswith(value.encode())


def test_published_archives_verify_without_original_runs(monkeypatch, capsys):
    original_read = Path.read_bytes

    def public_files_only(path):
        assert path.resolve().is_relative_to(ROOT), f"Read outside public repository: {path}"
        assert "/cerebras/logs/" not in str(path)
        assert "/logs/typybench" not in str(path)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", public_files_only)
    logs.verify(logs.DEFAULT_OUTPUT)
    assert "84 project logs" in capsys.readouterr().out


def test_corrupted_archive_is_rejected(tmp_path):
    import json
    import shutil

    bundle = tmp_path / "bundle"
    shutil.copytree(logs.DEFAULT_OUTPUT, bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    archive = bundle / manifest["sources"][0]["archive"]
    archive.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Archive checksum mismatch"):
        logs.verify(bundle)
