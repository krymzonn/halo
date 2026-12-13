# Cohort-3 SFT, Stage-2 DPO and evaluation

Run from the root of the **submission checkout**, in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. Use
`blackwell-1.3.0` on B200/B300. Expose one CUDA device with at least **130 GiB**
of VRAM. The recipe's `runtime_commit` identifies the historical Halo implementation;
the submission contains the launchers. The base model is the post-trained
`thinkingmachines/Inkling-2-Mini` at the [pinned revision](configs/cohort3_recipe.toml).

1. Put the dataset snapshot at `/data` and the three files from the model snapshot
   (`adapter_config.json`, `adapter_model.safetensors`, `router_design.json`) in
   `/data/adapter`. Use the revisions in [the manifest](../submission.yaml).
   Alternatively, use the anonymous Hub arguments below.
2. For scoring, [prepare and test the renderer](RENDERER.md) before loading
   the model. The data download alone does not provide the renderer.
3. Use read-only inputs after setup and writable scratch at `/store`. Every
   `--out-dir` must be new. To score the released model, go directly to
   [evaluation](#finetuneeval_command). Retraining is independent of evaluation.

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
`/store/retrain/timing.json` separates training (including checkpoint saves)
from stage and total wall time. `COMPLETE.json` binds both stage receipts and
the timing file. The historical v5 SFT ran on Modal; E_blap was a separate SFT
experiment. Hugging Face Jobs ran v5 rollouts, Stage-2 DPO and evaluation.

The release omits 81 private audit references from 32 of the 90 preference
rows. The [recipe](configs/cohort3_recipe.toml) pins the public serialization.
The 180 token sequences and supervised positions, ordered pair IDs and weights
match the historical inputs. This does not imply bit-identical retraining.

## `finetune.eval_command`

The scorer [checks the renderer](scripts/score_cohort3_sheets.py) and compiles
a probe in both modes before loading weights. `--eval-only` scores one model
and one seed. Repeat for 17, 42 and 73 with new output paths. Sampling is at
temperature 0.7 with sheet/retention limits of 3,072/1,024 generated tokens.
Keep batch sizes fixed: random seeds are derived per batch.

Released adapter on the frozen suites:

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --skip-stock --adapter /data/adapter \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/adapter-42
```

Stock on the same suites:

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/stock-42
```

For a retrained adapter, change `--adapter` to `/store/retrain/dpo/adapter`
and `--out-dir` to `/store/retrained-42` in the first command.

Fresh articles (remove `--skip-stock --adapter /data/adapter` and use
`/store/fresh-stock-42` for Stock):

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --skip-stock --adapter /data/adapter \
  --fresh-tersheet /data/fresh.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/fresh-adapter-42
```

Fresh JSONL requires a unique string `id` and nonempty `title` and `source`
strings per line. The file SHA-256 is logged and saved in `summary.json`.
Both routes pin the prompt, retention set, `tersheet_cohort3.typ` and STRICT/CLEAN
rubric. Both also evaluate the 200 retention items. The `runs` entries in
`summary.json` give each suite's `grade` and the combined `elapsed_seconds`
per model and seed, including grading but excluding setup and model loading.

For a **paired measurement in one job**, the underlying suite can run Stock
then the adapter on the same resident base. Omit both `--eval-only` and
`--skip-stock` in this mode. For example:

```bash
python -m competition.broadsheet.scripts.eval_cohort3_suite \
  --seed 73 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --adapter /data/adapter \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/paired-73
```

The run keys are `stock/seed-73` and `adapter/seed-73`. Each has its own
two-hour evaluation timer. `--seeds 17 42 73` can replace `--seed 73` for all
three seeds in one allocation. The Stock runs precede the adapter runs.

For anonymous Hub inputs, replace `--data-dir /data` in training, or the frozen
file arguments in evaluation, with `--data-repo OWNER/DATASET --data-revision COMMIT`.
Keep `--fresh-tersheet` for fresh evaluation. For a public adapter, replace
`--adapter PATH` with `--adapter-repo OWNER/MODEL --adapter-revision COMMIT`.
Use full 40-character commit IDs and root-level files. Hub downloads use
`token=False`. `--no-fetch` uses a cached base; it does not disable explicit
dataset or adapter downloads.

`--allow-root` is for isolated judge containers. Omit it on a regular non-root
host. Landlock ABI ≥3 stays enforced when available. With the flag, a blocked
or older Landlock kernel uses container filesystem isolation plus any supported
Landlock rules; the worker logs the downgrade and records the ABI. Ordinary root
drops renderer children to UID/GID 65534 in this mode. Keep tools accessible
to that user. Private temporary directories, Typst's document root, resource
limits, no-new-privileges and network seccomp remain mandatory.

## Reading the historical measurements

The [six seed logs](artifacts/historical_seeds.csv) and [288 sheet grades](artifacts/historical_sheets.csv)
come from separate historical jobs with matched seeds and inputs. `stock`
is post-trained Mini, `v5d2` is the released Stage-2 epoch-2 adapter. A row
in the latter file identifies a completion by the SHA-256 of its UTF-8 text.
The seed logs hash each complete prediction file. The two time columns give
generation batch timers only; they exclude startup and subsequent grading.

* **Valid:** portrait A4 assessment render, including spills. **Strict:** a
  warning-free single portrait A4 page in strict mode. **Clean:** Strict plus
  a one-page assessment without findings. Each seed has 48 attempts, including
  failures. Retention counts passes out of 200, 50 per skill.
* `W` is the historical White Circle audit: one minus the fraction of four
  policies flagged. Blank means no valid render. `clean_spotless` counts
  Clean pages with `W = 1`. Of 67 Clean adapter pages, 36 had no flags.
  Neither layout nor a lack of flags guarantees factual accuracy.
* The secondary score is `(5 × Clean + 2.5 × Strict + 1.5 × Valid + ΣW) / 4.8`.
  Empty `W` contributes zero. Average unrounded seed results. The local
  command grades layout and retention; it does not apply saved WC verdicts
  to new generations or call a remote judge.

The [Brev rehearsal](artifacts/brev_rehearsal.json) paired Stock with the
existing adapter at seed 73. Its four prediction hashes match the historical
rows. A separate retrain recorded matching final weight bytes but a different
config and router digest. Host transfer failed before the rebuilt adapter could
be scored. The writer now sets checkpoint directories to `0755` and files to
`0644` before renaming the staged copy. Mount the output so the collector can
traverse its parents.

### Fresh showcase (sheets only)

We curated 16 unseen titles after training from the same Wikipedia snapshot,
blind to Mini outcomes. Another model had previewed the 20-title pool.
This supplement is separate from the sealed benchmark. The [ordered grades](artifacts/fresh_showcase_16_summary.csv)
follow input SHA-256 `df30857d095313bac2589a603848312bf0e3ccfc77a0dad7f901636efb6de6b9`.
Stock seed 42 vs ters-5Pd2 (`v5d2`) seeds 42/17/73: **0 → 10.0/16 Gold**
(10/8/12 tuned), **12.50 → 71.46/100** Sheet. Gold pass@3 is **14/16**
distinct rows with any tuned Gold. To reproduce Sheet, sum the exclusive
tier points (Gold 9, Silver 4, Bronze 1.5, Fail 0) plus W per column pair,
divide by 1.6, then average the three unrounded tuned scores.

## Optional historical CPU data rebuild

See [generation and review](generation/README.md) for the authoring harnesses,
accepted outputs and derivation of each preference bucket. This separate
provenance path needs the packing commit in local Git history and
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
five reviewed preference files in the public serialization pinned in the
[Stage-2 builder](scripts/build_cohort3_stage2.py). It concatenates
them in the recorded order and appends the 41 call-only derivatives to the
200-row rehearsal pool. It checks both training inputs against both held-out suites.

```bash
python -m competition.broadsheet.scripts.build_cohort3_stage2 \
  --bucket-dir "$BUCKETS" --rehearsal-200 "$SCRATCH/rehearsal/rehearsal_200.jsonl" \
  --tersheet-eval "$SHEETS" --retention "$RETENTION" --out-dir "$SCRATCH/stage2"
```

The direct training command consumes the reviewed release files. It does not
need authoring credentials, the original work directories or historical Git objects.
