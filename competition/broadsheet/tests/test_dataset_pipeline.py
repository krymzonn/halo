"""Standalone offline tests: python3 -m unittest discover -s tests -p test_dataset_pipeline.py."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.dataset_pipeline import common, dedup


def source(item_id, text, **fields):
    return {"id": item_id, "source": text, "provenance": {"license": "CC0-1.0", **fields}}


def words(prefix, n):
    # All words distinct, including after number masking.
    return [prefix + chr(97 + i // 676) + chr(97 + i // 26 % 26) + chr(97 + i % 26)
            for i in range(n)]


class DedupTests(unittest.TestCase):
    def compare(self, old, new):
        index = dedup.FrozenIndex.empty()
        index.add(old)
        return index.collision(new)

    def test_normalization_preserves_values_and_units(self):
        value = "# **Cafe\u0301**\r\nPrevious page\n<!-- top -->\n−5.25 mV; 4–6 kHz; 5µm; 2.5e-3 A"
        expected = "café - 5.25 mv ; 4 - 6 khz ; 5 μm ; 2.5e-3 a"
        self.assertEqual(dedup.normalize(value), expected)
        self.assertEqual(dedup.mask_numbers(expected), "café - <num> mv ; <num> - <num> khz ; <num> μm ; <num> a")

    def test_doi_mirror_and_arxiv_version(self):
        for metadata_a, metadata_b, key in (
            ({"doi": "10.1093/Demo.87"}, {"source_url": "https://dx.doi.org/10.1093/demo.87#results"},
             "doi:10.1093/demo.87"),
            ({"arxiv_id": "hep-th/9901001v1"}, {"url": "https://arxiv.org/pdf/hep-th/9901001v2.pdf"},
             "arxiv:hep-th/9901001"),
            ({"arxiv_id": "2412.12345v1"}, {"url": "https://arxiv.org/html/2412.12345v2"},
             "arxiv:2412.12345"),
        ):
            with self.subTest(key=key):
                hit = self.compare(source("a", "Gyroscope bias budget", **metadata_a),
                                   source("b", "Paleochannel observations", **metadata_b))
                self.assertEqual(hit["reason"], "lineage")
                self.assertIn(key, hit["keys"])

    def test_docs_transcript_scenario_and_transitive_parents(self):
        a = source("a", "Signed sensor range with a drifting baseline", repo="Org/Repo", major_guide_family="Install")
        b = source("b", "Leaf fossils retain distinctive vein geometry", repo="https://github.com/org/repo.git",
                   major_guide_family="install", transcript_series="workshop-annual")
        c = source("c", "Bellows flex when coolant expands in the reservoir", series="Workshop-Annual")
        d = source("d", "Uniaxial strain from the grazing measurement setup", parents=["c"])
        e = source("e", "Microbial staining artifacts on an unrelated imager", scenario_program="lab/flow", seed="1")
        f = source("f", "Shared bus latency throttles log serialization", program_family="lab/flow", seed="99")
        rows, index, report = dedup.split_families([f, d, b, a, e, c], "judge", (1, 1, 1, 1))
        groups = {row["id"]: row["family_id"] for row in rows}
        self.assertEqual(len({groups[k] for k in "abcd"}), 1)
        self.assertEqual(groups["e"], groups["f"])
        self.assertNotEqual(groups["a"], groups["e"])
        self.assertEqual(len(report["merge_edges"]), 4)
        self.assertEqual(len(index.entries), 6)
        self.assertEqual(dedup.split_families([a, b, c, d, e, f], "judge", (1, 1, 1, 1))[0], rows)

    def test_shifted_window_and_unrelated(self):
        shared = words("core", 128)
        left = source("old", " ".join(words("alpha", 64) + shared + words("beta", 220)))
        right = source("new", " ".join(words("gamma", 80) + shared + words("delta", 210)))
        hit = self.compare(left, right)
        self.assertIn(hit["reason"], {"shingle_jaccard", "shingle_containment"})
        self.assertTrue(hit["window"] is not None or hit["matched_window"] is not None)
        self.assertGreaterEqual(hit["shared"], 32)
        self.assertIsNone(self.compare(left, source("other", " ".join(words("zeta", 300)))))

    def test_number_rewrite_exact_and_short_edit(self):
        left = source("a", "At −4.0 Hz the response rose to 9 mV; gain was 10% under dry conditions.")
        right = source("b", "At -16.5 Hz the response rose to 12 mV; gain was 18% under dry conditions.")
        self.assertEqual(self.compare(left, right)["reason"], "number_masked_exact")
        self.assertEqual(self.compare(left, {**left, "id": "c"})["reason"], "exact")
        reference = words("short", 20)
        altered = [*reference[:17], *words("suffix", 3)]
        hit = self.compare(source("a", " ".join(reference)), source("b", " ".join(altered)))
        self.assertEqual((hit["reason"], hit["distance"]), ("short_edit", 3))
        altered[16] = "changed"
        self.assertIsNone(self.compare(source("a", " ".join(reference)), source("b", " ".join(altered))))

    def test_whole_text_fuzzy_thresholds_and_distinct_floor(self):
        shared = words("common", 100)
        a = source("a", " ".join(shared))
        b = source("b", " ".join(shared[:84] + words("beta", 70)))
        hit = self.compare(a, b)
        self.assertEqual((hit["reason"], hit["shared"], hit["smaller"]), ("shingle_containment", 80, 96))
        a = source("a", " ".join(words("common", 75)))
        b = source("b", " ".join(words("common", 75) + words("beta", 12)))
        self.assertEqual(self.compare(a, b)["reason"], "shingle_jaccard")
        repeated = words("loop", 12) * 20
        a = source("a", " ".join(repeated + ["alpha"]))
        b = source("b", " ".join(repeated + ["beta"]))
        self.assertIsNone(self.compare(a, b))

    def test_stratification_and_frozen_roundtrip(self):
        rows = []
        for kind in ("real", "synthetic"):
            for domain in ("systems", "materials"):
                for i, prefix in enumerate(words(kind + domain, 20)):
                    rows.append({**source(prefix, " ".join(words(prefix, 25))), "kind": kind, "domain": domain,
                                 **({"_locked_partition": "dev"} if i == 0 else {})})
        assigned, index, report = dedup.split_families(rows, "seed", (1, 1, 1, 1))
        self.assertEqual(report["cross_split_matches"], 0)
        for kind in ("real", "synthetic"):
            for domain in ("systems", "materials"):
                counts = {p: sum(r["partition"] == p and r["kind"] == kind and r["domain"] == domain
                                 for r in assigned) for p in dedup.PARTITIONS}
                self.assertEqual(set(counts.values()), {5})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_index.json"
            index.save(path)
            frozen = dedup.FrozenIndex.load(path)
            self.assertIsNotNone(frozen.collision({**rows[0], "id": "new"}))
            a = path.read_bytes()
            frozen.save(path)
            self.assertEqual(a, path.read_bytes())
            tampered = json.loads(a)
            tampered["entries"].pop()
            common.write_json(path, tampered)
            with self.assertRaisesRegex(ValueError, "checksum"):
                dedup.FrozenIndex.load(path)


class OfflineCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        for target in ("socket.socket", "socket.create_connection", "urllib.request.urlopen"):
            guard = patch(target, side_effect=AssertionError("network forbidden in offline tests"))
            guard.start()
            self.addCleanup(guard.stop)

    def invoke(self, main, *args):
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as errors:
            try:
                result = main(list(map(str, args)))
            except SystemExit as error:
                result = error.code
        return result, output.getvalue(), errors.getvalue()

    def ok(self, main, *args):
        status, stdout, stderr = self.invoke(main, *args)
        self.assertIn(status, (None, 0), stderr)
        return stdout

    def test_local_ingest_split_and_artifact_quarantine(self):
        from scripts.build_broadsheet_dataset import main

        text = self.tmp / "transcript.md"
        text.write_bytes(b"# Measurement\r\nThermistor drift requires a new reference bath.\r\n")
        raw = self.tmp / "raw.jsonl"
        excerpt = "Xanthophyll absorbance varied independently from grain coherence."
        full = "Context\n" + excerpt + "\nAppendix"
        common.write_jsonl(raw, [
            {**source("dev-fixture", full, doi="10.1200/example"), "cut_offsets": [8, 8 + len(excerpt)], "fixture": True},
            source("mirror", "Independent archive of the same experimental run", url="https://doi.org/10.1200/example"),
        ])
        sources = self.tmp / "ingested.jsonl"
        self.ok(main, "ingest-local", text, raw, "--license", "CC0-1.0", "--out", sources, "--dry-run")
        self.assertFalse(sources.exists())
        self.ok(main, "ingest-local", text, raw, "--license", "CC0-1.0", "--out", sources)
        rows = common.read_jsonl(sources)
        self.assertEqual(rows[0]["raw_sha256"], common.sha256(text.read_bytes().decode()))
        self.assertEqual(rows[1]["source"], excerpt)
        self.assertEqual(rows[1]["raw_source"], full)
        sealed = self.tmp / "sealed"
        opts = ["--out-dir", sealed, "--weights", "1,0,0,0", "--seed", "fixed"]
        self.ok(main, "split", sources, *opts, "--dry-run")
        self.assertFalse(sealed.exists())
        self.ok(main, "split", sources, *opts)
        audit = json.loads((sealed / "split_audit.json").read_text())
        self.assertEqual((audit["counts"]["sft"], audit["counts"]["dev"]), (1, 2))
        status, _, stderr = self.invoke(main, "split", sources, *opts)
        self.assertEqual(status, 2)
        self.assertIn("immutable", stderr)
        train = rows[0]["id"]
        artifacts = self.tmp / "artifacts.jsonl"
        novel = "Impedance transformer limits downstream reflection in the shielded chamber."
        common.write_jsonl(artifacts, [
            {"id": train, "visible_typst": excerpt},
            {"id": train, "kos": "# kospec-sheet v0.1.4\n# Observer\n* " + novel},
        ])
        audited = self.tmp / "audited"
        report = json.loads(self.ok(main, "audit-artifacts", "--index", sealed / "train_index.json",
                                    "--input", artifacts, "--out-dir", audited))
        self.assertEqual((report["quarantined"], report["noncolliding"], report["gold_accepted"]), (1, 1, 0))
        self.assertEqual(report["collisions"][0]["matched_partition"], "dev")
        self.assertIsNotNone(dedup.FrozenIndex.load(audited / "train_index.json").collision(source("new", novel)))
        self.assertIsNone(dedup.FrozenIndex.load(sealed / "train_index.json").collision(source("new", novel)))

    def test_general_retention_outputs_indexed_and_overlap_blocks_seal(self):
        from scripts.build_broadsheet_dataset import main

        text = "A dictionary maps each canonical identifier to its row."
        data = self.tmp / "data.jsonl"
        common.write_jsonl(data, [source("task", "Afferent wind alters the dune's characteristic slope.")])
        retention = self.tmp / "retention.jsonl"
        general = {"id": "general", "partition": "sft", "provenance": {"license": "CC0-1.0"},
                   "messages": [{"role": "user", "content": "What does the registry hold?"},
                                {"role": "assistant", "content": text}]}
        common.write_jsonl(retention, [general])
        dest = self.tmp / "sealed"
        self.ok(main, "split", data, "--retention", retention, "--out-dir", dest)
        self.assertEqual(dedup.FrozenIndex.load(dest / "train_index.json").collision(source("new", text))["matched_id"],
                         "general")
        common.write_jsonl(retention, [general, {**general, "id": "eval", "partition": "retention_eval"}])
        status, _, stderr = self.invoke(main, "split", data, "--retention", retention, "--out-dir", self.tmp / "other")
        self.assertEqual(status, 2)
        self.assertIn("incompatible locked partitions", stderr)

    def test_firecrawl_and_teacher_offline_end_to_end(self):
        from scripts.build_broadsheet_dataset import main

        manifest, prepared = self.tmp / "firecrawl.jsonl", self.tmp / "sources.jsonl"
        common.write_jsonl(manifest, [
            {"id": "scraped", "url": "https://example.test/guide?private=not-for-audit",
             "provenance": {"license": "CC0-1.0", "redistribution_cleared": True, "provider_terms_cleared": True},
             "response": {"success": True, "data": {"markdown": "Resistance falls as the lead contacts settle."}}},
            {"id": "paper", "alexandria": {"provider": "arxiv", "capability": "papers/lookup",
                                          "options": {"id": "2401.12345"}}, "credits": 5,
             "provenance": {"license": "CC0-1.0", "redistribution_cleared": True, "provider_terms_cleared": True},
             "response": {"data": {"alexandria": [{"data": {"markdown": "Wet sediments preserve the basin's layers."}}]}}},
        ])
        env = {key: "mock-do-not-echo-" + key for key in
               ("FIRECRAWL_API_KEY", "NEBIUS_API_KEY", "BASETEN_API_KEY", "OPENROUTER_API_KEY")}
        with patch.dict(os.environ, env):
            stdout = self.ok(main, "--dry-run", "ingest-firecrawl", "--live", "--input", manifest, "--out", prepared)
            self.assertNotIn("not-for-audit", stdout)
            self.assertTrue(all(secret not in stdout for secret in env.values()))
            report = json.loads(stdout)
            self.assertEqual((report["credit_cap"], report["planned_credits"], report["live_calls"]), (250, 6, 0))
            self.assertFalse(prepared.exists())
            status, _, stderr = self.invoke(main, "ingest-firecrawl", "--dry-run", "--input", manifest, "--max-credits", 5)
            self.assertEqual(status, 2)
            self.assertIn("exceeds the credit cap", stderr)
            self.ok(main, "ingest-firecrawl", "--input", manifest, "--out", prepared, "--max-credits", 6)

            sealed = self.tmp / "sealed"
            self.ok(main, "split", prepared, "--out-dir", sealed, "--weights", "1,0,0,0")
            teachers = ["draft-teachers", "--input", sealed / "sft.jsonl", "--max-items", 1]
            for provider in ("nebius", "baseten", "openrouter"):
                teachers += [f"--{provider}-model", f"fixture/{provider}-v1", f"--{provider}-request-usd", "0.01"]
            drafts = self.tmp / "drafts.jsonl"
            report = json.loads(self.ok(main, *teachers, "--max-budget-usd", "0.03", "--dry-run",
                                        "--live", "--out", drafts))
            self.assertEqual((report["reserved_usd"], report["live_attempts"], report["deferred_items"]), ("0.03", 0, 1))
            self.assertFalse(drafts.exists())
            status, _, stderr = self.invoke(main, *teachers, "--max-budget-usd", "0.029999", "--dry-run")
            self.assertEqual(status, 2)
            self.assertIn("exceeds --max-budget-usd", stderr)
            fixture = self.tmp / "teacher-fixtures.jsonl"

            def answer(provider, content):
                return {"id": "offline-" + provider, "model": "fixture/" + provider + "-v1",
                        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                        "usage": {"prompt_tokens": 70, "completion_tokens": 32, "total_tokens": 102}}

            common.write_jsonl(fixture, [{
                "item_id": report["items"][0]["item_id"],
                "nebius": answer("nebius", "# Basin\n* Wet layers"),
                "baseten": answer("baseten", "#sec[Basin]"),
                "openrouter": answer("openrouter", "Check scope before acceptance."),
            }])
            stdout = self.ok(main, *teachers, "--max-budget-usd", "0.03", "--fixture", fixture, "--out", drafts)
            self.assertTrue(all(secret not in stdout for secret in env.values()))
            report = json.loads(stdout)
            self.assertEqual(report["live_attempts"], 0)
            self.assertEqual([call["provider"] for call in report["calls"]], ["nebius", "baseten", "openrouter"])
            self.assertTrue(all(call["usage"]["total_tokens"] == 102 for call in report["calls"]))
            [draft] = common.read_jsonl(drafts)
            self.assertEqual(draft["status"], "pending_qa")
            self.assertTrue(draft["candidate_completion"].startswith("````kos\n"))

    def test_fresh_replay_schema_coverage_and_no_collisions(self):
        from scripts.generate_broadsheet_eval import main

        frozen = dedup.FrozenIndex.empty()
        frozen.add({**source("train", "An optical encoder indexes angular position without contact.", doi="10.1200/x"),
                    "partition": "sft"})
        index_path = self.tmp / "train_index.json"
        frozen.save(index_path)
        one, two, other = (self.tmp / name for name in ("one.jsonl", "two.jsonl", "other.jsonl"))
        for seed, out in (("nonce-a", one), ("nonce-a", two), ("nonce-b", other)):
            self.ok(main, "--seed", seed, "--train-index", index_path, "--out", out)
        a, b, c = map(Path.read_bytes, (one, two, other))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        manifest = lambda path: Path(str(path) + ".manifest.json").read_bytes()
        self.assertEqual(manifest(one), manifest(two))
        replay = json.loads(manifest(one))
        self.assertEqual((replay["seed"], replay["accepted_count"], replay["mix"]["synthetic"]), ("nonce-a", 96, 96))
        self.assertEqual(replay["output_sha256"], common.sha256(a.decode("utf-8")))
        rows = common.read_jsonl(one)
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["id"] for r in rows}), 96)
        self.assertFalse({r["source"] for r in rows} & {r["source"] for r in common.read_jsonl(other)})
        for row in rows:
            self.assertIsNone(frozen.collision(row))
            frozen.add(row)
            self.assertTrue(dedup.is_fresh_lineage(row))
            self.assertEqual(row["prompt"], common.prompt_for(row["mode"], row["source"]))
            mode, quoted, blank = row["prompt"][1]["content"].split("\n", 3)[:3]
            self.assertEqual(mode, "Mode: " + row["mode"])
            self.assertEqual(json.loads(quoted.removeprefix("Source: ")), row["source"])
            self.assertEqual(blank, "")
        self.assertTrue({"ledger", "contrast", "caveat", "process"} <= {row["shape"] for row in rows})
        self.assertTrue({"curve", "regime", "curve/regime"} & {row["shape"] for row in rows})
        self.assertTrue(any(row["quantitative"] is False for row in rows))
        self.assertGreaterEqual(len({row["domain"] for row in rows}), 6)

    def test_fresh_judge_docs_quotas_and_replacement(self):
        from scripts.generate_broadsheet_eval import main

        frozen = dedup.FrozenIndex.empty()
        frozen.add(source("train", "Thermistors directly sense the water bath.", doi="10.1200/covered"))
        idx, docs, out = (self.tmp / name for name in ("train_index.json", "docs.jsonl", "fresh.jsonl"))
        frozen.save(idx)
        accepted = "Polymer swelling obscures the fiducial under oblique illumination."
        common.write_jsonl(docs, [
            source("mirror", "New ordering of evidence", doi="10.1200/covered"),
            source("unseen", accepted, doi="10.1200/unseen"),
        ])
        self.ok(main, "--seed", "nonce-judge", "--count", "8", "--train-index", idx, "--sources", docs, "--out", out)
        rows = common.read_jsonl(out)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["source"] == accepted for r in rows), 1)
        self.assertNotIn("New ordering of evidence", {r["source"] for r in rows})
        replay = json.loads(Path(str(out) + ".manifest.json").read_bytes())
        self.assertEqual(replay["rejection_counts"], {"lineage": 1})
        self.assertEqual((replay["mix"]["judge_shortfall"], replay["mix"]["synthetic"]), (3, 7))

    def test_fresh_requires_index_and_exhaustion_is_explicit(self):
        from scripts.generate_broadsheet_eval import main

        out = self.tmp / "fresh.jsonl"
        status, _, stderr = self.invoke(main, "--seed", "nonce", "--out", out)
        self.assertEqual(status, 2)
        self.assertIn("--train-index", stderr)
        idx = self.tmp / "train_index.json"
        dedup.FrozenIndex.empty().save(idx)
        original = b"previous output\n"
        out.write_bytes(original)
        status, _, stderr = self.invoke(main, "--seed", "nonce", "--out", out, "--train-index", idx, "--count", 1000)
        self.assertEqual(status, 1)
        self.assertIn("exhausted", stderr)
        self.assertEqual(out.read_bytes(), original)
        report = json.loads(Path(str(out) + ".manifest.json").read_bytes())
        self.assertEqual(report["failure"], "candidate_catalog_exhausted")
        self.assertIsNone(report["output_sha256"])


if __name__ == "__main__":
    unittest.main()
