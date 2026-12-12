# Cohort-3 SFT, Stage-2 DPO and evaluation

Run from the checkout root in Halo **1.3.0** (`hopper-1.3.0` for H200,
`blackwell-1.3.0` for B200/B300). Expose one CUDA device with at least **130 GiB**
of VRAM. The commands below use a read-only release at `/data`, a writable volume
at `/store` and new output directories. No credentials or environment variables
are required. The Hub downloads use `token=False` and full commit revisions.

## `finetune.command`

Set `finetune.recipe` to [`competition/broadsheet/configs/cohort3_recipe.toml`](configs/cohort3_recipe.toml).
Place `train.jsonl`, `packed_train.jsonl`, `stage_report.json`,
`pairs_cohort3_stage2.jsonl` and `rehearsal_stage2.jsonl` directly in `/data`.
Include both `eval_48.jsonl` and `std_retention_200.jsonl` for a live overlap audit.
With neither present, only the exact previously audited release is accepted:
`holdout_check` records the SHA-256 of the concatenated binary digests of the
stage report, pairs, replay and both frozen suites, in that order. The report
binds both SFT files and the zero-overlap receipts. A partial eval bundle fails.

```bash
python -m competition.broadsheet.scripts.run_cohort3_reproduce \
  --recipe competition/broadsheet/configs/cohort3_recipe.toml \
  --data-dir /data --cache-dir /store/hub --out-dir /store/retrain
```

Add `--dry-run` to verify the TOML against the worker settings, the runtime tree
and training inputs on CPU without fetching weights or creating a run. The tree
pin covers sorted relative paths, NUL and binary file SHA-256 for `halo/`,
`jinja-templates/`, `pyproject.toml` and `competition/broadsheet/loop_adapter.py`,
excluding bytecode caches. No Git history is required.

The launcher fetches pinned Mini once, then runs v5 SFT (538 rows, 321 packs,
3 epochs, 123 updates) and Surgical DPO (90 pairs, 241 replay rows, 2 epochs,
46 updates) in separate processes. It verifies the new SFT design against the
SFT receipt and passes its digest as `--parent-sha256`. The TOML parent digest
identifies the historical run. Use `/store/retrain/dpo/adapter` for evaluation.
`timing.json` separates training (including checkpoint saves) from stage and
total wall time. `COMPLETE.json` binds both stage receipts and the timing file.

## `finetune.eval_command`

Use the pinned Typst 0.15.1 binary on `PATH`, Poppler (`pdfinfo`, `pdftoppm`,
`pdftohtml`), Pillow, NumPy, the pinned font pack at `/data/fonts` and
`/data/DejaVuSansMono.ttf`. See [renderer hashes](scripts/score_cohort3_sheets.py).
The scorer compiles a probe through both modes and checks PDF layout before
loading any weights. Every invocation runs one model and seed. Repeat for
17, 42 and 73 with new output paths.

Frozen stock:

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/stock-42
```

Frozen adapter:

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --skip-stock --adapter /store/retrain/dpo/adapter \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/adapter-42
```

Fresh adapter (remove `--skip-stock --adapter /store/retrain/dpo/adapter` and
use `/store/fresh-stock-42` for the matched stock run):

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --skip-stock --adapter /store/retrain/dpo/adapter \
  --fresh-tersheet /data/fresh.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/fresh-adapter-42
```

Fresh JSONL requires a unique string `id` and nonempty `title` and `source`
strings per line. The file SHA-256 is logged and saved in `summary.json`.
Both routes pin the prompt, retention set, `tersheet_cohort3.typ` and STRICT/CLEAN
rubric. The summary includes retention by skill and generation plus grading time.

For anonymous Hub inputs, replace `--data-dir /data` in training, or the frozen
file arguments in evaluation, with `--data-repo OWNER/DATASET --data-revision COMMIT`.
Keep `--fresh-tersheet` for fresh evaluation. For a public adapter, replace
`--adapter PATH` with `--adapter-repo OWNER/MODEL --adapter-revision COMMIT`.
Use full 40-character commit IDs and root-level files (adapter: `adapter_config.json`,
`adapter_model.safetensors`, `router_design.json`). Use `--no-fetch` for a cached base.

`--allow-root` is for isolated judge containers. Omit it on a regular non-root
host. Landlock ABI ≥3 stays enforced when available. With the flag, a blocked
or older Landlock kernel uses container filesystem isolation plus any supported
Landlock rules; the worker logs the downgrade and records the ABI. Ordinary root
drops renderer children to UID/GID 65534 in this mode. Keep tools accessible
to that user. Private temporary directories, Typst's document root, resource
limits, no-new-privileges and network seccomp remain mandatory.

## Optional historical CPU data rebuild

This separate provenance path needs the packing commit in local Git history and
the exact CPU package versions in `stage_report.json` (including CPU Torch and
Hub 2.5.0). Run it in an isolated environment, outside the GPU retrain.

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
