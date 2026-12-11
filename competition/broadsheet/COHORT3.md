# Cohort-3 SFT, Stage-2 DPO and evaluation

Run these commands from the submission checkout in the Halo image specified in
[`configs/cohort3_recipe.toml`](configs/cohort3_recipe.toml). That manifest records
the historical source, model revision, input hashes and run settings. Use external
scratch and cache directories. The training preflights use the local Git history
to verify the pinned Halo source.

## Data preparation

Mount the historical data and authoring receipts read-only at `$INPUTS`, with
their `data/` and `results/` relative layout. Keep the approved regular
`stage_report.json` as `$MARKER`. `$SNAPSHOT` is the pinned Mini tokenizer
snapshot. The cache filenames, revisions and digests are declared in the
[Wikipedia extractor](scripts/cohort3_wikipedia.py),
[retention builder](scripts/build_std_retention_200.py) and
[rehearsal builder](scripts/build_rehearsal_200.py).

```bash
python -m competition.broadsheet.scripts.build_cohort3_eval_48 \
  --reference-root "$INPUTS" --cache-dir "$WIKI_CACHE" \
  --tokenizer "$SNAPSHOT/tokenizer.json" --out-dir "$SCRATCH/eval"
python -m competition.broadsheet.scripts.build_std_retention_200 \
  --reference-root "$INPUTS" --cache "$BENCHMARK_CACHE" --out-dir "$SCRATCH/retention"
python -m competition.broadsheet.scripts.build_rehearsal_200 \
  --reference-root "$INPUTS" --source-cache "$BENCHMARK_CACHE" \
  --tokenizer-snapshot "$SNAPSHOT" --scratch-dir "$SCRATCH" --out-dir "$SCRATCH/rehearsal"
python -m competition.broadsheet.scripts.stage_cohort3_train rebuild \
  --inputs-root "$INPUTS" --tokenizer-snapshot "$SNAPSHOT" \
  --scratch "$SCRATCH" --canonical-marker "$MARKER"
```

The SFT stager selects the approved gold and WC406 targets, audits held-out
overlap, and rebuilds Halo's completion-only BFD packs. The canonical report is
emitted only after both rebuilt JSONL hashes match it. Use `verify --bundle
"$SCRATCH/train_cohort3" --canonical-marker "$MARKER"` to check an existing bundle.

Set `SHEETS` and `RETENTION` to the frozen eval JSONLs. `$BUCKETS` must contain the
five reviewed preference files pinned in the Stage-2 builder. It concatenates
them in the recorded order and appends the 41 call-only derivatives to the
200-row rehearsal pool. It checks both training inputs against both held-out suites.

```bash
python -m competition.broadsheet.scripts.build_cohort3_stage2 \
  --bucket-dir "$BUCKETS" --rehearsal-200 "$SCRATCH/rehearsal/rehearsal_200.jsonl" \
  --tersheet-eval "$SHEETS" --retention "$RETENTION" --out-dir "$SCRATCH/stage2"
```

This rebuild consumes reviewed teacher and preference artifacts. Their publication
and provenance cards are separate from this recipe.

## Local training

Use the actual HF cache layout for `$SNAPSHOT` when training. The commands below
run CPU preflights; replace the SFT `--preflight --snapshot "$SNAPSHOT"` with
`--train --cache-dir "$HF_HUB_CACHE"` and remove the DPO `--preflight` on an
allocated H200. DPO defaults to the historical v5 parent digest. For a newly
reproduced v5 run, pass its approved `router_design.json` digest via
`--parent-sha256`; the worker verifies the design and both files it binds.

```bash
python -m competition.broadsheet.scripts.run_cohort3_train \
  --preflight --snapshot "$SNAPSHOT" --data-dir "$SCRATCH/train_cohort3" \
  --tersheet "$SHEETS" --retention "$RETENTION" --scratch-dir "$SCRATCH" --out-dir "$SCRATCH/sft"
python -m competition.broadsheet.scripts.run_cohort3_dpo_worker \
  --preflight --snapshot "$SNAPSHOT" --sft-stage-dir "$SCRATCH/train_cohort3" \
  --parent-adapter-dir "$PARENT" --pairs-jsonl "$SCRATCH/stage2/pairs_cohort3_stage2.jsonl" \
  --rehearsal-jsonl "$SCRATCH/stage2/rehearsal_stage2.jsonl" --tersheet-eval "$SHEETS" \
  --retention "$RETENTION" --scratch-dir "$SCRATCH" --out-dir "$SCRATCH/dpo"
```

## One model and seed per invocation

Use Typst 0.15.1, the pinned font pack at `$FONTS`, and the frozen eval inputs.
Run the following once per seed for stock. For a trained policy, add
`--skip-stock --adapter "$ADAPTER"` or `--skip-stock --adapter-repo "$PUBLIC_ADAPTER"
--adapter-revision "$ADAPTER_COMMIT"`. The Hub form fetches the adapter anonymously
at that commit. `--fetch` downloads the pinned public base anonymously before
loading it offline; omit it to use a prefilled cache.

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed "$SEED" --tersheet "$SHEETS" --retention "$RETENTION" --font-dir "$FONTS" \
  --cache-dir "$HF_HUB_CACHE" --fetch --out-dir "$OUT"
```

`$OUT` must be a new external directory. `summary.json` includes STRICT/CLEAN,
retention by skill, and per-seed wall time for generation and grading. The
two-hour guard is not a measurement on judge hardware.
