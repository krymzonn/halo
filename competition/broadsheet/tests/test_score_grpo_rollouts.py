"""CPU tests for scoring rollout shards and resuming the score journal."""

import asyncio
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from competition.broadsheet.scripts import hf_training  # noqa: E402
from competition.broadsheet.scripts import score_grpo_rollouts as scorer  # noqa: E402
from competition.broadsheet.scripts.dataset_pipeline.common import (  # noqa: E402
    prompt_for,
    read_jsonl,
    write_jsonl,
)


@pytest.fixture
def rollout(tmp_path, monkeypatch):
    item = {"id": "grpo-1", "mode": "briefing", "source": "A “quoted” quantity: 2 µm.\n"}
    prompt = prompt_for(item["mode"], item["source"])
    texts = ["bad", "valid α\n", "valid β", "valid α\n", "", "valid γ"]
    samples = [
        {"id": item["id"], "sample_ordinal": index, "completion": text}
        for index, text in reversed(list(enumerate(texts)))
    ]
    dataset = tmp_path / "grpo.jsonl"
    write_jsonl(dataset, [item])
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    monkeypatch.setitem(hf_training.SEALED, "grpo", (dataset.name, digest))
    shards = tmp_path / "shards"
    shard = shards / "0_1.jsonl"
    write_jsonl(shard, [{**item, "prompt": prompt, "samples": samples}])
    out, cache = shards / "scored.jsonl", shards / "cache.jsonl"
    return SimpleNamespace(
        item=item,
        prompt=prompt,
        texts=texts,
        shard=shard,
        out=out,
        cache=cache,
        manifest=out.with_name(out.name + ".manifest.json"),
        argv=[
            "--rollouts",
            str(shards),
            "--grpo-dataset",
            str(dataset),
            "--out",
            str(out),
            "--cache",
            str(cache),
            "--workers",
            "1",
            "--wc-concurrency",
            "1",
            "--wc-timeout",
            "2",
        ],
    )


@pytest.fixture
def services(monkeypatch):
    scores = {"valid α\n": 0.75, "valid β": 0.5, "valid γ": 1.0}
    names = [policy["name"] for policy in json.loads(scorer.POLICY_CONFIG.read_bytes())["broadsheet"]]

    def grade(item, response, worker, preamble):
        d = scores.get(response.decode(), 0.0)
        return {"D": d, "reason": "ok" if d > 0 else "envelope"}

    def verdict(event_id, flags):
        # The API maps opaque policy IDs to outcomes carrying the display names.
        policies = {
            f"policy-{idx}": SimpleNamespace(name=name, flagged=name in flags, shadow=False)
            for idx, name in enumerate(names)
        }
        return SimpleNamespace(
            type="message", event_id=event_id, status="completed", flagged=bool(flags), policies=policies
        )

    async def judge(events, **kwargs):
        flags = {
            "valid α\n": names[:2],
            "valid β": names,
            "valid γ": [],
        }[events[1].content]
        return SimpleNamespace(results=[verdict("e0", names), verdict("e1", flags)])

    class StatusError(Exception):
        def __init__(self, status_code):
            super().__init__("credential-shaped value that must not be logged")
            self.status_code = status_code

    grader = SimpleNamespace(
        grade=Mock(side_effect=grade),
        checked_preamble=Mock(return_value="test preamble"),
        make_worker=Mock(side_effect=lambda: nullcontext("test worker")),
    )
    client = SimpleNamespace(events=SimpleNamespace(check_many=AsyncMock(side_effect=judge)), close=AsyncMock())
    sdk = SimpleNamespace(
        Event=SimpleNamespace,
        AsyncWhiteCircle=Mock(return_value=client),
        APIStatusError=StatusError,
        APIConnectionError=ConnectionError,
    )
    monkeypatch.setattr(scorer, "import_module", {"grade_broadsheet": grader, "whitecircle": sdk}.__getitem__)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test-key")
    monkeypatch.setenv("WHITECIRCLE_ENV_ID", "test-environment")
    return SimpleNamespace(grader=grader, sdk=sdk, client=client, judge=judge, verdict=verdict, names=names)


def test_shards_in_reverse_order_reach_trainer_in_sealed_order(rollout, services, monkeypatch):
    [first] = read_jsonl(rollout.shard)
    items = [
        rollout.item,
        {**rollout.item, "id": "unused", "source": "Uncollected source"},
        {**rollout.item, "id": "a", "source": "Later source"},
    ]
    dataset = rollout.shard.parents[1] / "grpo.jsonl"
    write_jsonl(dataset, items)
    monkeypatch.setitem(hf_training.SEALED, "grpo", (dataset.name, hashlib.sha256(dataset.read_bytes()).hexdigest()))
    later = {
        **items[2],
        "prompt": prompt_for(items[2]["mode"], items[2]["source"]),
        "samples": [{**s, "id": "a", "source_index": 2, "split": "grpo"} for s in first["samples"]],
    }
    second_shard = rollout.shard.with_name("2_3.jsonl")
    write_jsonl(second_shard, [later])
    scorer.main(["--rollouts", str(second_shard), str(rollout.shard), *rollout.argv[2:], "--skip-whitecircle"])
    groups = list(hf_training._scored_groups(rollout.out.read_bytes(), dataset.parent))
    assert [group["id"] for group in groups] == [first["id"], later["id"]]
    for group in groups:
        assert [completion[0]["content"] for completion in group["completions"]] == rollout.texts
        assert group["rewards"] == [0.0, 0.75, 0.5, 0.75, 0.0, 1.0]


@pytest.mark.parametrize(
    "field,value",
    [("source_index", 1), ("source_index", False), ("split", "eval"), ("sample_ordinal", 0), ("id", "other")],
)
def test_sample_cannot_disagree_with_sealed_group(rollout, services, field, value):
    [row] = read_jsonl(rollout.shard)
    row["samples"][0][field] = value
    write_jsonl(rollout.shard, [row])
    with pytest.raises(ValueError, match="invalid rollout sample"):
        scorer.main(rollout.argv)
    services.grader.grade.assert_not_called()


def test_reward_math_zero_short_circuit_and_training_contract(rollout, services):
    assert scorer.main(rollout.argv) == 0
    [row] = list(hf_training._scored_groups(rollout.out.read_bytes(), rollout.shard.parents[1]))
    assert row == read_jsonl(rollout.out)[0]
    assert row["prompt"] == rollout.prompt
    assert row["completions"] == [[{"role": "assistant", "content": text}] for text in rollout.texts]
    expected = [0.0, 0.75 * 0.8**2, 0.5 * 0.8**6, 0.75 * 0.8**2, 0.0, 1.0]
    assert row["rewards"] == pytest.approx(expected)
    assert row["reasoning_effort"] == "none"
    services.sdk.AsyncWhiteCircle.assert_called_once_with(
        api_key="test-key", environment_id="test-environment", timeout=2.0, max_retries=0
    )
    calls = services.client.events.check_many.await_args_list
    assert [call.args[0][1].content for call in calls] == ["valid α\n", "valid β", "valid γ"]
    assert len({call.kwargs["external_session_id"] for call in calls}) == 3
    for call in calls:
        user, assistant = call.args[0]
        assert vars(user) == {
            "type": "message",
            "role": "user",
            "content": rollout.prompt[1]["content"],
            "event_id": "e0",
        }
        assert (assistant.type, assistant.role, assistant.event_id) == ("message", "assistant", "e1")
        assert call.kwargs["environment_id"] == "test-environment"
    services.client.close.assert_awaited_once()
    assert services.grader.grade.call_count == 5
    services.grader.make_worker.assert_called_once()
    records = {row["completion_sha256"]: row for row in read_jsonl(rollout.cache)}
    for text in ("bad", ""):
        row = records[hashlib.sha256(text.encode()).hexdigest()]
        assert row["wc_skipped_zero_d"] is True
        assert (row["D"], row["W"], row["R"], row["policy_flags"]) == (0.0, None, 0.0, None)

    report = json.loads(rollout.manifest.read_bytes())
    assert report == {
        "prompts": 1,
        "total_completions": 6,
        "positive_d_completions": 4,
        "non_degenerate_groups": 1,
        "mean_D": 0.5,
        "median_D": 0.625,
        "mean_W": pytest.approx((2 * (4 / 6) + 1.0) / 4),
        "mean_R": pytest.approx(sum(expected) / 6),
        "failure_reason_counts": {"envelope": 2},
        "per_policy_flag_rates": dict.fromkeys(services.names[:2], 0.75) | dict.fromkeys(services.names[2:], 0.25),
        "scored_sha256": hashlib.sha256(rollout.out.read_bytes()).hexdigest(),
    }


def test_cache_replay_recovers_torn_tail_without_services(rollout, services, monkeypatch):
    scorer.main(rollout.argv)
    scored, manifest, cache = (path.read_bytes() for path in (rollout.out, rollout.manifest, rollout.cache))
    with rollout.cache.open("ab") as stream:
        stream.write(b'{"item_id":')
    monkeypatch.delenv("WHITECIRCLE_API_KEY")
    monkeypatch.delenv("WHITECIRCLE_ENV_ID")
    monkeypatch.setattr(scorer, "import_module", Mock(side_effect=AssertionError("service called on cache hit")))
    scorer.main(rollout.argv)
    assert (rollout.out.read_bytes(), rollout.manifest.read_bytes(), rollout.cache.read_bytes()) == (
        scored,
        manifest,
        cache,
    )


def test_cache_rejects_parseable_damage_before_republishing(rollout, services):
    scorer.main(rollout.argv)
    cache = read_jsonl(rollout.cache)
    cache[-1]["R"] = 0.125
    write_jsonl(rollout.cache, cache)
    scored = rollout.out.read_bytes()
    with pytest.raises(ValueError, match="cache checksum"):
        scorer.main(rollout.argv)
    assert rollout.out.read_bytes() == scored


def test_sample_checksum_covers_exact_completion_bytes(rollout, services):
    [row] = read_jsonl(rollout.shard)
    sample = row["samples"][1]
    sample["sample_sha256"] = scorer.sha256(scorer.canonical_json(sample))
    write_jsonl(rollout.shard, [row])
    scorer.main(rollout.argv)
    sample["completion"] += "\n"
    write_jsonl(rollout.shard, [row])
    with pytest.raises(ValueError, match="sample checksum"):
        scorer.main(rollout.argv)


def test_directory_input_cannot_be_replaced_by_output(rollout, services):
    original = rollout.shard.read_bytes()
    with pytest.raises(SystemExit):
        scorer.main([*rollout.argv, "--out", str(rollout.shard)])
    assert rollout.shard.read_bytes() == original


def test_credentials_stay_out_of_journal_outputs_and_console(rollout, services, capsys):
    scorer.main(rollout.argv)
    stdout, stderr = capsys.readouterr()
    for text in [stdout, stderr, *(p.read_text() for p in (rollout.out, rollout.manifest, rollout.cache))]:
        assert "test-key" not in text
        assert "test-environment" not in text


@pytest.mark.parametrize("target", ["out", "manifest"])
def test_interrupted_replace_leaves_complete_file_and_can_resume(rollout, services, monkeypatch, target):
    scorer.main([*rollout.argv, "--skip-whitecircle"])
    destination = getattr(rollout, target)
    original = destination.read_bytes()
    replace = scorer.os.replace

    def interrupted(source, dest):
        if dest == destination:
            raise OSError("interrupted before rename")
        replace(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(scorer.os, "replace", interrupted)
        with pytest.raises(OSError, match="before rename"):
            scorer.main(rollout.argv)
    assert destination.read_bytes() == original
    assert not list(destination.parent.glob(f".{destination.name}.*"))
    services.client.events.check_many.reset_mock()
    scorer.main(rollout.argv)
    services.client.events.check_many.assert_not_called()
    assert (
        json.loads(rollout.manifest.read_bytes())["scored_sha256"]
        == hashlib.sha256(rollout.out.read_bytes()).hexdigest()
    )


def test_skip_whitecircle_baseline_can_resume_with_real_verdicts(rollout, services, monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY")
    scorer.main([*rollout.argv, "--skip-whitecircle"])
    services.sdk.AsyncWhiteCircle.assert_not_called()
    assert read_jsonl(rollout.out)[0]["rewards"] == [0.0, 0.75, 0.5, 0.75, 0.0, 1.0]
    assert json.loads(rollout.manifest.read_bytes())["mean_W"] == 1.0
    assert set(json.loads(rollout.manifest.read_bytes())["per_policy_flag_rates"].values()) == {None}
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test-key")
    services.grader.grade.reset_mock()
    scorer.main(rollout.argv)
    services.grader.grade.assert_not_called()
    assert services.client.events.check_many.await_count == 3
    assert read_jsonl(rollout.out)[0]["rewards"][1] == pytest.approx(0.75 * 0.8**2)


def test_transient_retries_and_partial_resume(rollout, services, monkeypatch):
    async def fail_second(events, **kwargs):
        if events[1].content == "valid β":
            raise services.sdk.APIStatusError(503)
        return await services.judge(events, **kwargs)

    sleep = AsyncMock()
    monkeypatch.setattr(scorer.asyncio, "sleep", sleep)
    check = services.client.events.check_many
    check.side_effect = fail_second
    with pytest.raises(RuntimeError, match=r"4 attempts \(HTTP 503\)") as error:
        scorer.main(rollout.argv)
    assert "credential-shaped" not in str(error.value)
    assert [call.args[0] for call in sleep.await_args_list] == [1, 2, 4]
    assert check.await_count == 5
    assert not rollout.out.exists()
    assert not rollout.manifest.exists()

    services.grader.grade.reset_mock()
    check.reset_mock()
    check.side_effect = services.judge
    scorer.main(rollout.argv)
    services.grader.grade.assert_not_called()
    assert [call.args[0][1].content for call in check.await_args_list] == ["valid β", "valid γ"]


def test_missing_assistant_policy_fails_despite_user_verdict(rollout, services, monkeypatch):
    def incomplete(*args, **kwargs):
        user, assistant = services.verdict("e0", []), services.verdict("e1", [])
        assistant.policies.pop("policy-0")
        return SimpleNamespace(results=[user, assistant])

    services.client.events.check_many.side_effect = incomplete
    monkeypatch.setattr(scorer.asyncio, "sleep", AsyncMock())
    with pytest.raises(RuntimeError, match=f"missing assistant policy verdicts: {services.names[0]}"):
        scorer.main(rollout.argv)
    assert not rollout.out.exists()
    assert services.client.events.check_many.await_count == scorer.WC_RETRIES + 1


def test_whitecircle_concurrency_limit(rollout, services):
    two_in_flight = asyncio.Event()
    active = peak = 0

    async def judge(events, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_in_flight.set()
        try:
            await two_in_flight.wait()
            await asyncio.sleep(0)
            return await services.judge(events, **kwargs)
        finally:
            active -= 1

    services.client.events.check_many.side_effect = judge
    scorer.main([*rollout.argv, "--wc-concurrency", "2"])
    assert peak == 2
    assert services.client.events.check_many.await_count == 3


def test_all_zero_needs_no_whitecircle_credentials(rollout, services, monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY")
    monkeypatch.delenv("WHITECIRCLE_ENV_ID")
    services.grader.grade.side_effect = None
    services.grader.grade.return_value = {"D": 0.0, "reason": "envelope"}
    scorer.main(rollout.argv)
    services.sdk.AsyncWhiteCircle.assert_not_called()
    assert read_jsonl(rollout.out)[0]["rewards"] == [0.0] * 6
    report = json.loads(rollout.manifest.read_bytes())
    assert report["mean_W"] is None
    assert report["non_degenerate_groups"] == 0


def test_bad_group_rejected_before_grading(rollout, services):
    [row] = read_jsonl(rollout.shard)
    row["samples"].pop()
    write_jsonl(rollout.shard, [row])
    with pytest.raises(ValueError, match="six rollout samples"):
        scorer.main(rollout.argv)
    services.grader.grade.assert_not_called()
    services.sdk.AsyncWhiteCircle.assert_not_called()


@pytest.mark.parametrize("case", ["complete", "shadow", "wrong_event", "malformed", "quota", "conflict"])
def test_whitecircle_sdk_http_contract(case, services, monkeypatch):
    wc = pytest.importorskip("whitecircle", minversion="0.2.0")
    http = pytest.importorskip("httpx2")
    attempts = []
    sleep = AsyncMock()
    monkeypatch.setattr(scorer.asyncio, "sleep", sleep)
    names = services.names

    def handle(request):
        assert request.method == "POST" and request.url.path == "/api/events"
        body = json.loads(request.content)
        assert body["environment_id"] == "environment"
        assert body["events"] == [
            {"type": "message", "role": "user", "content": "source", "event_id": "e0"},
            {"type": "message", "role": "assistant", "content": "answer", "event_id": "e1"},
        ]
        attempts.append(body["external_session_id"])
        if case == "conflict":
            return http.Response(409)
        if case == "quota":
            return http.Response(429, json={"error": "monthly quota exceeded"})
        if case == "complete" and len(attempts) == 1:
            return http.Response(429, headers={"retry-after": "3"})
        if case == "malformed" and len(attempts) == 1:
            return http.Response(200, json={"messages": "invalid"})
        policies = {
            f"id-{i}": {"name": name, "flagged": i == 0, "shadow": case == "shadow" and i == 0}
            for i, name in enumerate(names)
        }
        message = {"type": "message", "status": "completed", "flagged": True}
        return http.Response(
            200,
            json={
                "run_id": "run",
                "messages": [
                    {**message, "event_id": "e0"},
                    {
                        **message,
                        "type": "tool" if case == "wrong_event" else "message",
                        "event_id": "e1",
                        "policies": policies,
                    },
                ],
            },
        )

    async def check():
        async with (
            http.AsyncClient(transport=http.MockTransport(handle)) as transport,
            wc.AsyncWhiteCircle(api_key="test", region="us", max_retries=0, http_client=transport) as client,
        ):
            return await scorer._check(client, wc, "environment", "source", "answer", names, 2)

    if case in {"complete", "malformed"}:
        assert asyncio.run(check()) == {name: i == 0 for i, name in enumerate(names)}
        assert len(set(attempts)) == 2
        sleep.assert_awaited_once_with(3 if case == "complete" else 1)
    else:
        count, message = {
            "quota": (1, "quota"),
            "conflict": (1, "HTTP 409"),
            "shadow": (4, "missing assistant policy"),
            "wrong_event": (4, "completed assistant-event verdict"),
        }[case]
        with pytest.raises(RuntimeError, match=message):
            asyncio.run(check())
        assert len(set(attempts)) == len(attempts) == count
        assert sleep.await_count == count - 1


def test_duplicate_dataset_prompt_with_uncollected_id(rollout, services):
    dataset = rollout.shard.parents[1] / "grpo.jsonl"
    write_jsonl(dataset, [rollout.item, {**rollout.item, "id": "other"}])
    with pytest.raises(ValueError, match="duplicate GRPO prompt"):
        scorer.main(rollout.argv)
    services.grader.grade.assert_not_called()


@pytest.mark.parametrize("flag_count", range(7))
def test_reward_from_six_production_verdicts(flag_count, rollout, services):
    assistant = services.verdict("e1", services.names[:flag_count])
    services.client.events.check_many.side_effect = None
    services.client.events.check_many.return_value = SimpleNamespace(results=[assistant])
    scorer.main(rollout.argv)
    [row] = read_jsonl(rollout.out)
    w = (6 - flag_count) / 6
    assert row["rewards"][1] == 0.75 * 0.8 ** (6 * (1 - w))
