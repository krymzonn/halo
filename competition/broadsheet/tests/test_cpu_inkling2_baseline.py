"""Offline tests for the Inkling-2-Mini CPU baseline (stdlib only)."""

from contextlib import nullcontext, redirect_stdout
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from scripts import cpu_inkling2_baseline as baseline
from scripts.dataset_pipeline.common import prompt_for, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/sol_synthetic/sol62_gold_270.jsonl"
SCRIPT = ROOT / "scripts/cpu_inkling2_baseline.py"


class RegimeTests(unittest.TestCase):
    def test_real_gold_items_with_canonical_chat_prompt(self):
        if GOLD.is_file():
            rows = read_jsonl(GOLD)
            samples = (rows[0], rows[len(rows) // 2], rows[-1])
        else:
            import json
            fixtures = ROOT / "tests/fixtures/broadsheet"
            samples = tuple(
                {**json.loads((fixtures / f"{name}.item.json").read_text(encoding="utf-8")),
                 "id": name,
                 "completion": (fixtures / f"{name}.response.txt").read_text(encoding="utf-8")}
                for name in ("routerheads", "curve", "thermal")
            )
        for item in samples:
            with self.subTest(item_id=item["id"]):
                messages = prompt_for(item["mode"], item["source"])
                chat = "\n".join(message["content"] for message in messages)
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = chat
                prompt = baseline.render_prompt(tokenizer, item)
                tokenizer.apply_chat_template.assert_called_once_with(
                    messages, tokenize=False, reasoning_effort="none",
                )
                self.assertEqual(prompt, chat + "<|message_model|><|content_text|>")

                completion = item["completion"]
                text = prompt + completion
                # Character-sized test tokens provide exact offsets even for Unicode.
                offsets = [(start, start + 1) for start in range(len(text))]
                labels = baseline.segment_tokens(prompt, completion, offsets)
                kos, typst = completion.split("\n````\n", 1)
                kos = kos.split("````kos\n", 1)[1] + "\n"
                typst = typst.split("```typst\n", 1)[1].rsplit("\n```", 1)[0] + "\n"
                for label, expected in (("prompt", prompt), ("kos", kos), ("typst", typst)):
                    self.assertEqual("".join(c for c, regime in zip(text, labels) if regime == label), expected)
                self.assertIsNone(labels[len(prompt)])
                self.assertIsNone(labels[len(prompt) + completion.index("```typst")])

    def test_boundary_tokens_and_nested_plot_fence(self):
        prompt = "Prompt mentions ````kos and ```typst"
        completion = "````kos\r\nKOS\r\n```plot ^x\r\n{}\r\n```\r\n````\r\n```typst\r\nBODY\r\n```\r\n"
        start = len(prompt)
        kos = start + completion.index("KOS")
        plot = start + completion.index("```plot")
        typst = start + completion.index("BODY")
        offsets = [(0, 0), (start - 2, start + 2), (start + 2, kos),
                   (kos - 1, kos + 1), (plot, plot + 3), (typst - 1, typst + 1),
                   (typst + len("BODY\r\n"), start + len(completion))]
        self.assertEqual(
            baseline.segment_tokens(prompt, completion, offsets),
            [None, "prompt", None, "kos", "kos", "typst", None],
        )
        with self.assertRaisesRegex(ValueError, "gold completion"):
            baseline.segment_tokens(prompt, completion[:-5], offsets)


class RoutingMathTests(unittest.TestCase):
    def test_probe_uses_router_ids_and_verifies_each_forward_offsets(self):
        torch = Mock(no_grad=nullcontext)
        decoder = Mock()
        gate = decoder.mlp.gate
        indices = Mock(shape=(2, 8))
        logits = MagicMock()
        corrected = MagicMock()
        raw_scores = logits.float.return_value.sigmoid.return_value
        raw_scores.__add__.return_value = corrected
        ranked = corrected.topk.return_value.values.T
        ranked.__getitem__.side_effect = lambda rank: 1 - rank / 16
        inputs = {"input_ids": Mock(shape=(1, 2))}
        offsets_by_pass = ({}, {"cache_offset": 18}, {"cache_offset": 30})

        def forward(**_):
            decoder_hook = decoder.register_forward_pre_hook.call_args.args[0]
            gate_hook = gate.register_forward_hook.call_args.args[0]
            for kwargs in offsets_by_pass:
                decoder_hook(decoder, (), kwargs)
                gate_hook(gate, (), (logits, object(), indices))

        model = Mock(side_effect=forward)
        model.model.language_model.layers = {6: decoder}
        with patch.object(baseline, "CORE_LAYERS", range(6, 7)):
            for _ in range(2):
                captures, _ = baseline.probe_forward(torch, model, inputs)
                self.assertEqual(captures, {6: [(indices, 1 / 16)] * 3})
                model.assert_called_with(**inputs, use_cache=False, logits_to_keep=1)
            raw_scores.__add__.assert_called_with(gate.e_score_correction_bias)
            corrected.topk.assert_called_with(9, dim=-1)
            offsets_by_pass = ({}, {"cache_offset": 30})
            with self.assertRaisesRegex(ValueError, "layer 6 pass 1: unexpected cache_offset=30"):
                baseline.probe_forward(torch, model, inputs)
            gate.register_forward_hook.return_value.remove.assert_called()

    def test_pass_overlaps_and_expert_load_divergence(self):
        a, b, c, d = (tuple(range(start, start + 8)) for start in (0, 1, 8, 16))
        regimes = ["prompt", "kos", "typst", None]
        layer = baseline.LayerStats()
        margin = [0.0] * len(regimes)
        layer.add_item(regimes, [([a, a, c, a], margin),
                                 ([a[::-1], b, c, d], margin),
                                 ([c, c, c, d], margin)])
        report = layer.report()
        overlaps = report["overlap"]
        expected = {
            "all": ((2 + 7 / 9) / 4, 1 / 2, (2 + 1 / 15) / 4, 1 / 2, 1 / 4, 1 / 4),
            "prompt": (1, 1, 0, 0, 0, 0),
            "kos": (7 / 9, 0, 1 / 15, 0, 0, 0),
            "typst": (1, 1, 1, 1, 1, 1),
        }
        for regime, values in expected.items():
            for i, (p, q) in enumerate(((0, 1), (1, 2), (0, 2))):
                with self.subTest(regime=regime, p=p, q=q):
                    observed = overlaps[regime][f"{p}_vs_{q}"]
                    self.assertEqual(observed["n"], 4 if regime == "all" else 1)
                    self.assertAlmostEqual(observed["jaccard"], values[2 * i])
                    self.assertEqual(observed["exact_match"], values[2 * i + 1])

        # Uniform top-8 loads, sharing zero, one, and eight experts respectively.
        for p, js in enumerate((1, 7 / 8, 0)):
            stats = report["by_pass"][p]
            self.assertEqual(stats["kos_typst_js_bits"], js)
            self.assertEqual(sum(stats["expert_load"]["kos"].values()), 8)
            self.assertEqual(sum(stats["expert_load"]["typst"].values()), 8)

        other = baseline.LayerStats()
        other.add_item(["prompt"], [([a], [0])] * 3)
        self.assertIsNone(other.report()["by_pass"][0]["kos_typst_js_bits"])
        overall = baseline.routing_report({6: layer, 7: other})["overall_overlap"]
        self.assertEqual(overall["all"]["0_vs_2"], {"n": 5, "jaccard": 2 / 5, "exact_match": 2 / 5})
        self.assertEqual(overall["prompt"]["0_vs_2"], {"n": 2, "jaccard": 1 / 2, "exact_match": 1 / 2})

    def test_biased_score_boundary_and_margin_percentiles(self):
        # The sigmoid scores are .5 (seven times), .75, .25, .5. After bias,
        # the 8th and 9th are .5 and .375; the .75 expert would rank first without bias.
        logits = [0] * 7 + [math.log(3), -math.log(3), 0]
        bias = [0.5] * 7 + [-0.25, 0.125, -0.375]
        scores = [1 / (1 + math.exp(-z)) + b for z, b in zip(logits, bias)]
        gap = baseline.top8_margin(sorted(scores, reverse=True))
        self.assertAlmostEqual(gap, 1 / 8)
        self.assertEqual(baseline.top8_margin([1.0] * 9), 0)
        stats = baseline.margin_summary([0.5, gap, 0.25, 0])
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["p10"], 0.0375)
        self.assertEqual(stats["p50"], 0.1875)
        self.assertEqual(stats["mean"], 0.21875)

    def test_js_normalizes_counts_with_shared_nonuniform_experts(self):
        # P=(3/4,1/4), Q=(1/4,3/4), midpoint=(1/2,1/2).
        expected = (3 / 4) * math.log2(3 / 2) - 1 / 4
        self.assertAlmostEqual(baseline.load_js_bits({2: 3, 3: 1}, {2: 2, 3: 6}), expected)
        self.assertEqual(baseline.load_js_bits({2: 1, 3: 3}, {2: 10, 3: 30}), 0)
        self.assertIsNone(baseline.load_js_bits({}, {3: 1}))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        scratch = Path("/tmp/opencode")
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() else None))
        self.path = Path(directory) / "test.jsonl"

    def test_cli_resumes_a_sliced_run_after_grader_interruption(self):
        input_path = self.path.with_name("input.jsonl")
        write_jsonl(input_path, [{"id": str(i), "source": f"source {i}"} for i in range(4)])
        command = ["--mode", "generate", "--input", str(input_path), "--out", str(self.path),
                   "--offset", "1", "--samples", "2"]
        metrics = {"completion": "café", "gen_tokens": 2, "peak_rss_mb": 1,
                   "finish_reason": "eos", "prefill_tok_s": 3, "decode_tok_s": 4}
        grade = {"D": 0.8, "F": 1, "X": 0.7, "S": 0.8, "L": 0.7, "pdf_sha256": "pdf",
                 "reason": "ok", "pages": [{}], "caps": {}}
        graded_ids = []

        def grade_with_interruption(item, completion):
            self.assertEqual(completion, metrics["completion"])
            graded_ids.append(item["id"])
            if item["id"] == "2" and graded_ids.count("2") == 1:
                self.assertEqual([row["item_id"] for row in read_jsonl(self.path)], ["1"])
                raise KeyboardInterrupt()
            return grade

        with (patch.object(baseline, "load_model", return_value=(None, None, None)) as load,
              patch.object(baseline, "generate_item", return_value=metrics) as generate,
              patch.object(baseline, "grade_completion", side_effect=grade_with_interruption),
              redirect_stdout(io.StringIO()) as output):
            with self.assertRaises(KeyboardInterrupt):
                baseline.main(command)
            first_line = self.path.read_bytes()
            self.assertEqual(baseline.main(command), 0)
            self.assertEqual(baseline.main(command), 0)
        self.assertEqual(graded_ids, ["1", "2", "2"])
        self.assertEqual([call.args[-2] for call in generate.call_args_list], [1, 2, 2])
        self.assertEqual(load.call_count, 2)
        self.assertTrue(self.path.read_bytes().startswith(first_line))
        self.assertEqual(read_jsonl(self.path), [
            {"item_id": "1", **metrics, "grade": grade}, {"item_id": "2", **metrics, "grade": grade},
        ])
        self.assertIn("2 graded items in slice (2 resumed)", output.getvalue())
        for label in ("Mean D", "Compile rate", "Token cap-hit rate", "Mean decode tok/s"):
            self.assertIn(label, output.getvalue())

    def test_recover_partial_tail_and_preserve_complete_line_without_newline(self):
        for tail in (b'{"item_id":"one"}', b'{"item_id":"one"}\n{"item_id":"torn\xc3'):
            with self.subTest(tail=tail):
                self.path.write_bytes(tail)
                with baseline.open_resume_log(self.path) as (stream, done):
                    self.assertEqual(set(done), {"one"})
                    baseline.append_completed(stream, {"item_id": "two"})
                self.assertEqual(read_jsonl(self.path), [{"item_id": "one"}, {"item_id": "two"}])

    def test_reject_corruption_before_end_of_log(self):
        raw = b'{"item_id":"one"\n{"item_id":"two"}\n'
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, r":1: invalid JSON"):
            with baseline.open_resume_log(self.path):
                self.fail("corrupt log opened")
        self.assertEqual(self.path.read_bytes(), raw)

    def test_concurrent_writer_rejected(self):
        with baseline.open_resume_log(self.path):
            with self.assertRaisesRegex(ValueError, "another writer"):
                with baseline.open_resume_log(self.path):
                    self.fail("concurrent log opened")


class CliTests(unittest.TestCase):
    def test_help_with_no_site_packages(self):
        for invocation in ([str(SCRIPT)], ["-m", "scripts.cpu_inkling2_baseline"]):
            with self.subTest(invocation=invocation):
                result = subprocess.run(
                    [sys.executable, "-S", *invocation, "--help"], cwd=ROOT, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                for option in ("{probe,generate}", "--model-path", "--max-new-tokens", "--temperature", "--seed"):
                    self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
