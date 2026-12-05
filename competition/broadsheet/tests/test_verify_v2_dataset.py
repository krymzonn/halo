"""Regression tests for offline, explicit artifact selection."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema.exceptions import ValidationError

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import verify_v2_dataset as verifier  # noqa: E402


def test_external_shard_pin_covers_the_exact_bytes(tmp_path):
    path = tmp_path / "sft_broadsheet.jsonl"
    payload = b'{"id":"fixture"}\n'
    pin = hashlib.sha256(payload).hexdigest()
    path.write_bytes(payload)
    assert verifier.rows(tmp_path, path.stem, expected_digest=pin) == {"fixture": {"id": "fixture"}}
    path.write_bytes(payload.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="frozen file changed"):
        verifier.rows(tmp_path, path.stem, expected_digest=pin)


def test_cli_requires_external_inputs_and_pinned_tokenizer(tmp_path):
    cli = [sys.executable, "-B", "-S", SCRIPTS / "verify_v2_dataset.py"]
    help_text = subprocess.check_output([*cli, "--help"], cwd=tmp_path, text=True)
    for option in ("--sealed-dir", "--hf-cache-dir"):
        assert option in help_text
    args = [*cli, tmp_path, "--sealed-dir", tmp_path, "--hf-cache-dir", tmp_path]
    missing = subprocess.run([*cli, tmp_path], cwd=tmp_path, capture_output=True, text=True)
    assert missing.returncode == 2
    assert "--sealed-dir" in missing.stderr and "--hf-cache-dir" in missing.stderr
    missing_cache = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
    assert missing_cache.returncode == 1
    assert "missing cached tokenizer" in missing_cache.stderr


@pytest.mark.parametrize(
    "payload,reason",
    [
        ('{"id":"a","id":"b"}', "duplicate JSON key"),
        ('{"id":"a"}\n{"id":"a"}', "duplicate ID"),
        ('{"id":"a","value":1e9999}', "Out of range"),
    ],
)
def test_unpinned_expansion_still_requires_strict_jsonl(tmp_path, payload, reason):
    (tmp_path / "v2_rehearsal.jsonl").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        verifier.rows(tmp_path, "v2_rehearsal")


def test_near_duplicate_with_a_different_title_is_rejected():
    index = verifier.OverlapIndex()
    index.add({"id": "first", "source": "First heading\none two three four five six seven eight nine ten"})
    with pytest.raises(ValueError, match="8-gram Jaccard"):
        index.add(
            {"id": "second", "source": "Other heading\none two three four five six seven eight nine ten"}, check=True
        )


def test_rehearsal_calls_are_checked_against_their_declared_schema():
    schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
    function = {"name": "tally", "arguments": {"count": 2}}
    messages = [
        {"role": "user", "content": "Count twice."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"type": "function", "id": "call", "function": function}],
        },
        {"role": "tool", "content": "2", "tool_call_id": "call"},
        {"role": "assistant", "content": "Two."},
    ]
    row = {
        "skill": "tool",
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "tally", "parameters": schema}}],
    }
    assert verifier.rehearsal_messages(row) == messages
    function["arguments"]["count"] = "two"
    with pytest.raises(ValidationError):
        verifier.rehearsal_messages(row)
