# Broadsheet data · offline first

* Python 3.10+ stdlib; no API dependencies for intake, sealing, overlap audit, or fresh eval
* Paths below run from repository root

```sh
scratch=$(mktemp -d)
python3 competition/broadsheet/scripts/build_broadsheet_dataset.py ingest-local docs.md sources.jsonl \
  --license CC0-1.0 --out "$scratch/prepared.jsonl"
python3 competition/broadsheet/scripts/build_broadsheet_dataset.py split "$scratch/prepared.jsonl" \
  --seed pilot --out-dir "$scratch/sealed"
python3 competition/broadsheet/scripts/generate_broadsheet_eval.py --seed judge-nonce --count 96 \
  --train-index "$scratch/sealed/train_index.json" --out "$scratch/fresh.jsonl"
(cd competition/broadsheet && python3 -m unittest discover -s tests -p test_dataset_pipeline.py)
```

* Intake JSONL: `source`, `provenance: {"license": …}`, optional `id`, `mode`,
  `domain`, `shape`, `quantitative`, `page_demand`, `kind` (`real`/`synthetic`)
  * `full_source` / `raw_source` + `cut_offsets: [start, end]` → half-open
    Unicode character offsets in the original UTF-8 text; optional verbatim `excerpt`
  * `provenance`: `doi`, `arxiv_id`, `source_url`, `report_lineage`,
    `docs_repo` / `docs_product` + `major_guide_family`, `transcript_series`,
    `scenario_program` / `template_family`, `parents` / `aliases`
  * Supply canonical lineage for mirrors/translations even when text diverges;
    `fixture: true` or `dev_only: true` locks the entire component to dev
  * Use license only after reviewing redistribution and provider terms.
    Unknown license → explicit `provenance.redistribution_cleared: true` after review;
    ambiguous cases → `provenance.review: "quarantine"`. Automated secret/PII checks
    are not substitutes for human review.
* Seal: `sft.jsonl`, `grpo.jsonl`, `dev.jsonl`, `heldout.jsonl`, `retention_eval.jsonl`,
  `split_audit.json`, checksummed `train_index.json`
  * Index covers **all** sealed partitions, not just training; contains normalized
    evidence (not safe to publish before redistribution/privacy review)
  * Default weights `480,256,48,144`; adjustable before sealing with `--weights`
  * Component size, lineage and dev locks constrain achievable counts; use audit
    strata to review mix, not as a guarantee of quotas
  * `--retention general.jsonl`: ordinary chat records with `partition` = `sft`
    or `retention_eval`, licensed provenance; conflicts fail sealing
  * New or empty destination only; replay into a separate directory
* After drafting: `audit-artifacts --index …/train_index.json --input drafts.jsonl --out-dir …`
  * Each row links to a sealed `item_id` (or `id`); pass `kos`, `typst`, rendered
    `visible_typst` / `visible_units`, or grouped `completions` as applicable
  * Hits quarantine without moving families; `overlap_clear.jsonl` only means
    mechanically noncolliding, not approved gold. Supply the **updated**
    `train_index.json` to judges after auditing all actual inputs and outputs.
  * Artifact audit does not compile Typst, validate tokenizer budgets, grade
    source fidelity, or replace semantic/human QA
* Fresh: optional `--sources judge_sources.jsonl` with licensed `source`,
  `provenance`, optional `mode` and strata. Output companion:
  `<out>.manifest.json`.

## Partner dry runs and fixtures

```sh
python3 competition/broadsheet/scripts/build_broadsheet_dataset.py ingest-firecrawl --dry-run \
  --input crawl-plan.jsonl --max-credits 250
python3 competition/broadsheet/scripts/build_broadsheet_dataset.py draft-teachers --dry-run \
  --input "$scratch/sealed/sft.jsonl" --max-items 24 --max-budget-usd 1 \
  --nebius-model fixture/nebius-v1 --nebius-request-usd 0.01 \
  --baseten-model fixture/baseten-v1 --baseten-request-usd 0.01 \
  --openrouter-model fixture/openrouter-v1 --openrouter-request-usd 0.01
```

* Firecrawl manifest: `url` for Markdown-only scrape (1 credit), or
  `alexandria: {provider, capability, options}` + positive verified `credits`
  * Local replay: replace `--dry-run` with `--out …`; each row needs `response`
    in the documented API shape and `provenance` with license,
    `redistribution_cleared: true` and `provider_terms_cleared: true`
* Teachers: replace `--dry-run` with `--fixture replies.jsonl --out …`
  * Fixture row: `item_id` and three OpenAI-compatible response objects under
    `nebius`, `baseten`, `openrouter`
  * Budget preflight reserves all calls using per-request USD ceilings; price
    ceilings must include full context, output and fees before approving live work
  * Audit records model/settings, request/response hashes, call IDs and usage;
    outputs remain `pending_qa`
* Built-in CLI never sends requests. Optional Python transport hooks require
  `--live`, an explicitly injected transport that enforces the passed ceiling
  with no retries/fallbacks, and the provider key in the environment. `--dry-run`
  takes precedence; keys neither required nor read for plans or fixture replay.
