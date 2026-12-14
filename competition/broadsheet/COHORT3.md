# Cohort 3: reproduce Tersheet and check the evidence

* **Check the reported numbers without inference:** [recount the saved grades](#reading-the-historical-measurements).
* **Score Stock Mini and ters-5Pd2:** [stage the inputs](#inputs-and-revisions),
  [prepare the renderer](#prepare-the-renderer), then [evaluate](#finetuneeval_command).
  Retraining is optional.
* **Train from Stock Mini:** use [the two-stage launcher](#finetunecommand).
  It takes reviewed examples directly and needs neither a renderer nor
  access to the teachers.

[Methods and findings](METHODS.md) · [Data construction](generation/README.md) ·
[Historical development](DEVELOPMENT.md)

## Inputs and revisions

Run the commands from the **submission checkout root** in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Linux x86-64. The measured
setup used one H200. Training requires exactly one visible CUDA device
with at least 130 GiB of VRAM. Mount writable scratch at `/store`, outside
the checkout and inputs. Give each run a **new** `--out-dir`.

| Input | Snapshot | Where it goes |
|---|---|---|
| Halo launchers | `03199295329d3179123692ef7bf39d541213a2e1` | Implementation snapshot on `work`; run from the checkout containing these launchers |
| [Post-trained Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | The launcher fetches this base and tokenizer into `/store/hub` |
| [Cohort-3 data](https://huggingface.co/datasets/krymzonn/inkling2-tersheet-cohort3-data) | `b50405f38962e8ba54ad849eeaadf50f008bd9f7` | Dataset files directly under `/data` |
| [ters-5Pd2 adapter](https://huggingface.co/krymzonn/inkling2-tersheet-cohort3) | `52fcc027f1d44459788344d0b2b19f644c3ea497` | Three files together under `/data/adapter` |

The [recipe](configs/cohort3_recipe.toml) identifies historical model
code (`runtime_commit` `bbdc84c4214aaaf64a474a637fd17dd9c7dba827`)
and the earlier packer (`packing_commit` `ae9ea2811c9022c06f3c741a33467e73c7bdcee9`).
Those are provenance pins, not the launcher checkout. The Hub revisions
above identify the input snapshots. Compare payload hashes with the recipe
and [manifest](../submission.yaml) if a card revision changes.

* **Frozen evaluation:** `eval_48.jsonl` and `std_retention_200.jsonl`.
  Preserve the bytes, including row order and final newlines.
* **Retraining:** also stage `train.jsonl`, `packed_train.jsonl`,
  `stage_report.json`, `pairs_cohort3_stage2.jsonl` and
  `rehearsal_stage2.jsonl`. With the full dataset snapshot, run
  `python /data/audit_release.py` to check the seven files and the
  provenance index offline.
* **Adapter:** `adapter_model.safetensors`, `adapter_config.json` and
  `router_design.json`. The [Halo loader](loop_adapter.py) reads the loop
  schedule and routing controls together with the weights. Do not merge
  this as ordinary LoRA. Stock evaluation needs no adapter.

Check the three adapter files against these SHA-256 values:

```bash
sha256sum -c - <<'EOF'
4967b6d7949f18f26c236261622da7cdf871899c729d9e4c1513d18f14a71439  /data/adapter/adapter_model.safetensors
609373cf536579305c7f5da27e461c04e0e2c9f5e9375c5751cede2cef11d818  /data/adapter/adapter_config.json
7c6faa00c50a5f0dd161ef15f47e033391525e49a8870eeb8bf24ffc1eab0f72  /data/adapter/router_design.json
EOF
```

**Cache and Hub options.** With the full pinned base cached, use
`--no-fetch` instead of `--fetch` for evaluation, or add `--no-fetch` to
training. This controls **only the base**. For anonymously readable
snapshots, the launchers also accept these substitutions, using full
40-character revisions and root-level files:

| Replace | With |
|---|---|
| Training `--data-dir /data` or evaluation `--tersheet … --retention …` | `--data-repo krymzonn/inkling2-tersheet-cohort3-data --data-revision b50405f38962e8ba54ad849eeaadf50f008bd9f7` |
| Evaluation `--adapter /data/adapter` | `--adapter-repo krymzonn/inkling2-tersheet-cohort3 --adapter-revision 52fcc027f1d44459788344d0b2b19f644c3ea497` |

Hub fetches use `token=False`. For offline scoring, use local inputs,
a populated base cache and the prepared renderer.

## Prepare the renderer

The dataset does not contain the toolchain. Follow [RENDERER.md](RENDERER.md)
for the [locked packages and fonts](configs/renderer_lock.json). The
examples use `--allow-root` only inside an isolated root container. Omit
it in a non-root environment with Landlock ABI ≥3 and seccomp. If
Landlock is unavailable or older, this flag allows the worker to rely on
the container’s filesystem isolation. It logs the change; resource limits,
private work directories and network seccomp still apply.

For the one-time download, `/data` must be writable, executable, traversable
by UID 65534 and have 1 GiB free. Start without `/data/renderer`,
`/data/fonts` or `/data/DejaVuSansMono.ttf`.

```bash
export PATH="/data/renderer/bin:$PATH"
python -m competition.broadsheet.scripts.prepare_cohort3_renderer \
  --data-dir /data --allow-root --out-dir /store/renderer-sample
```

Inspect `/store/renderer-sample/001/`: `sheet.kos`, `sheet.typ`,
`figure.svg`, `strict.pdf`, `sheet.pdf`, `page-1.png` and `report.json`
come from the [saved timeline](configs/renderer_sample.jsonl).
Success requires `valid = strict = clean = total = 1` and matching SVG
and PDF hashes. Keep DejaVu Sans Mono outside the 41-font Typst pack.

Remount `/data` read-only. In each new scoring shell, restore `PATH`,
check offline and continue in that shell:

```bash
export PATH="/data/renderer/bin:$PATH"
python -m competition.broadsheet.scripts.prepare_cohort3_renderer \
  --data-dir /data --allow-root --check
```

## `finetune.eval_command`

This [single-model entry point](scripts/run_cohort3_train.py) runs both
frozen suites for one seed. It checks the prompt, input digests and
[renderer](scripts/score_cohort3_sheets.py) before loading the model.

```bash
python -m competition.broadsheet.scripts.run_cohort3_train --eval-only \
  --seed 42 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --no-telemetry \
  --skip-stock --adapter /data/adapter \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/adapter-42
```

* **Stock Mini:** remove `--skip-stock --adapter /data/adapter` and use
  `--out-dir /store/stock-42`.
* **Three-seed result:** repeat each arm at 17 and 73, changing the seed
  and output directory together. Temperature is 0.7 and the sheet/retention
  generation limits are 3,072/1,024 tokens. Keep batches at 8/32: the
  suite seeds each sorted batch from the seed, batch number and first ID.
* **Retrained model:** use `--adapter /store/retrain/dpo/adapter` and
  a distinct directory such as `/store/rebuilt-42`.
* **New articles:** replace `--tersheet /data/eval_48.jsonl` with
  `--fresh-tersheet /data/fresh.jsonl` and choose a new output directory.
  Supply one object per line with a unique string `id` and nonempty
  `title` and `source` strings. The suite builds the Wikipedia prompt,
  records the file hash and still scores the frozen retention items.
  With Hub data arguments, keep `--fresh-tersheet` and omit `--retention`.

### Pair both models in one invocation

The [underlying suite](scripts/eval_cohort3_suite.py) can score Stock and
then the adapter on one resident base. Omit **both** `--eval-only` and
`--skip-stock`. This example requests routing counters as in the seed-73
rehearsal:

```bash
python -m competition.broadsheet.scripts.eval_cohort3_suite \
  --seed 73 --device cuda --tersheet-batch-size 8 --retention-batch-size 32 --telemetry \
  --adapter /data/adapter \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --cache-dir /store/hub --fetch --out-dir /store/paired-73
```

To run all six model/seed combinations together, replace `--seed 73` with
`--seeds 17 42 73` and use a new `--out-dir`. All Stock runs precede the
adapter runs. Each model/seed has its own 7,200-second deadline covering
generation and local grading after model load.

### Read a new result

Open `summary.json` in the output root. Under `runs`, keys such as
`stock/seed-73` and `adapter/seed-73` also name the prediction directories.

| Field in a run | Interpretation |
|---|---|
| `tersheet.grade.clean` | Gold count, the primary endpoint. Average this count across the three seeds per arm. |
| `tersheet.grade.strict`, `tersheet.grade.valid` | Silver+ and Bronze+ counts. `across_seeds` **sums** sheet counts; divide by the number of runs to report a mean per 48. |
| `std_retention_200.grade.overall.passed` | Passes out of 200. `grade.skills` breaks them down by skill, 50 items each. |
| `elapsed_seconds` | Combined evaluation time for this arm and seed, including local grading. |

Each run writes `tersheet.jsonl` and `std_retention_200.jsonl`.
`assessment/001/report.json` describes the first input, including its
ID, completion hash, compiler findings and `metrics`. Inspect `sheet.typ`,
`sheet.kos`, `figure.svg` and both PDFs when produced. `strict.pdf` is
the constrained compile; `sheet.pdf` shows the assessment, including spill.

To check saved predictions again without loading weights, point
`--score-dir` at a directory containing **both** JSONLs, not the run root:

```bash
python -m competition.broadsheet.scripts.eval_cohort3_suite \
  --score-dir /store/adapter-42/adapter/seed-42 \
  --tersheet /data/eval_48.jsonl --retention /data/std_retention_200.jsonl \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf --allow-root \
  --out-dir /store/check-42
```

This mode puts `tersheet` and `std_retention_200` directly in `summary.json`.
Neither mode calls White Circle. New outputs need their own grounding audit;
never transfer a saved verdict by title or seed.

### Read routing counters

Use `--telemetry` instead of `--no-telemetry` to save a `.routing.json`
per suite. In [the counters](scripts/routing_telemetry.py),
`counts[layer][visit][expert]` counts selected slots. The suite aligns
P2 at index 4 for both arms. For Stock use indices 0, 1, 4; indices 2 and
3 are placeholders. For the finalist use 0 through 4. At a populated
layer and visit, `top_k × counts[expert] / sum(counts)` gives the fraction
of logged positions selecting that expert.

`irou["16"][1].set_flip_rate` is the L16 P1a before/after refinement
comparison. `sink_mass` gives group moments at the instrumented layers.
These are generation aggregates including padding. On historical resumed
runs `batch_coverage` distinguishes logged batches from the full grade set.

## `finetune.command`

The [launcher](scripts/run_cohort3_reproduce.py) starts from Stock Mini,
trains ters-5P and then runs Stage-2 DPO in a separate process. The parallel
ters-BLAP experiment is not a parent.

```bash
python -m competition.broadsheet.scripts.run_cohort3_reproduce \
  --recipe competition/broadsheet/configs/cohort3_recipe.toml \
  --data-dir /data --cache-dir /store/hub --out-dir /store/retrain
```

**CPU preflight:** append `--dry-run --no-fetch` to that local-input
command. It checks the recipe, training files, template and runtime tree
without fetching weights or creating the run. Expect 123 SFT updates,
46 DPO updates, 90 pairs, 241 replay rows and `holdout_check: "live"` with
both frozen suites present. The runtime hash covers sorted relative paths,
a NUL and each binary file digest for `halo/`, `jinja-templates/`,
`pyproject.toml` and `competition/broadsheet/loop_adapter.py`, excluding
bytecode caches. No Git history is needed for this path.

If both holdouts are absent, the launcher accepts only the exact previously
audited bundle. The holdout receipt then hashes the concatenated binary
digests of the stage report, pairs, replay and both suites, in order. The
report binds both SFT files. A partial holdout bundle fails.

The SFT stage uses 538 rows in 321 packs over three epochs. The launcher
checks the new SFT design against its receipt and passes its digest to
DPO as `--parent-sha256`. The recipe’s parent pin identifies the historical
SFT run. The two DPO epochs use the reviewed preference and replay files.
The supplied pairs omit 81 audit references in 32 rows. Ordered IDs,
weights, all 180 encoded sequences and target positions matched the
historical inputs. That comparison does not guarantee identical retraining.

Look for `sft/COMPLETE.json`, `dpo/COMPLETE.json`, `timing.json` and the
root `COMPLETE.json`. The root binds both stage receipts; `parent_sha256`
and `adapter_sha256` identify **router designs**. Check the child receipts
for the weight and config hashes. Evaluate `/store/retrain/dpo/adapter`
separately.

## Reading the historical measurements

The six [seed rows](artifacts/historical_seeds.csv) record matched inputs
and seeds from separate jobs. `stock` is the post-trained assistant;
`v5d2` is ters-5Pd2, Stage-2 epoch 2. File digests cover the full prediction
JSONLs. The two time columns measure generation only. The
[288 sheet rows](artifacts/historical_sheets.csv) instead hash the UTF-8
completion text. Join on arm, seed and article ID and verify the digest
before comparing a draft.

**Recount with Python’s standard library** from the checkout root. This
uses only the saved sheet CSV, including failures. `W` is blank on failed
renders. [Scoring details](METHODS.md#what-the-grades-measure) explain
why a page can pass all layout checks and still draw flags.

```bash
python - <<'PY'
import csv
from pathlib import Path

path = Path("competition/broadsheet/artifacts/historical_sheets.csv")
with path.open(newline="") as f:
    rows = list(csv.DictReader(f))
for arm in ("stock", "v5d2"):
    drafts = [r for r in rows if r["arm"] == arm]
    assert len(drafts) == len({(r["seed"], r["article_id"]) for r in drafts}) == 144
    gold = [r for r in drafts if int(r["clean"])]
    clear = [r for r in gold if float(r["W"]) == 1]
    points = sum(5*int(r["clean"]) + 2.5*int(r["strict"]) + 1.5*int(r["valid"])
                 + float(r["W"] or 0) for r in drafts)
    print(arm, "Gold /144:", len(gold), "mean /48:", len(gold)/3,
          "Sheet /100:", points/14.4, "unflagged Gold:", len(clear),
          "titles with Gold / unflagged Gold:",
          len({r["article_id"] for r in gold}), len({r["article_id"] for r in clear}))
PY
```

Expected Stock → finalist: **0 → 67** Gold, **0 → 22.33** mean Gold,
**8.13 → 53.54** Sheet and **0 → 36** unflagged Gold. The finalist covered
38 titles with Gold and 26 with unflagged Gold. Average unrounded runs;
the historical display rounds half up (Stock Sheet is exactly 8.125).

The [manifest](../submission.yaml) lists supplemental figure receipts
added after the launcher snapshot. In [eval_48_figures.csv](artifacts/eval_48_figures.csv), join
`arm,seed,article_id` to the sheet rows. `fig_reference` counts a raw
text match, even if the Typst body could not be extracted. For valid
finalist PDFs, `finalist_figure_pages` lists page numbers per figure
element. Count a nonempty row once per PDF, even when it lists multiple
elements. `pdf_sha256` identifies the audited PDF, not the completion.
Filter to `arm=v5d2`, `gold=1` and a page list containing `1`. Expect
59 rows and 38 distinct article IDs.

### Fresh showcase (sheets only)

The [Showcase-16 CSV](artifacts/fresh_showcase_16_summary.csv) holds
**64 Mini attempts** in source order: Stock 42 and finalist 42/17/73.
The input file SHA-256 was
`df30857d095313bac2589a603848312bf0e3ccfc77a0dad7f901636efb6de6b9`.
Each tier is exclusive here: sum Gold 9, Silver 4, Bronze 1.5 or Fail 0,
plus W, and divide by 1.6 per column pair. The finalist had 10, 8 and
12 Golds, averaging 10/16 versus Stock’s 0/16. Mean Sheet was 71.46 versus
12.50. Count rows with any tuned Gold for 14/16 titles.

For the [four-model comparison](METHODS.md#visible-graphics-on-showcase-16),
[showcase_16_comparison.csv](artifacts/showcase_16_comparison.csv) summarizes the 48 finalist attempts and 144
remote attempts, excluding Stock. Sum `illustrated_pdfs` by model;
divide by summed `attempts` for yield per request or by summed `valid`
for yield per render. `illustrated_gold` and `illustrated_gold_no_flags`
count intersections on the same draft. The tables do not contain the
original PDFs, per-finding sensitivity checks or historical routing traces.

### Checking the interactive writeup

The [writeup](https://krymzonn-tersheet.static.hf.space/) also reports
[Print Fit](METHODS.md#print-fit), a retrospective score computed from
saved attempts. For [Eval-48](https://krymzonn-tersheet.static.hf.space/print-fit-48.json)
and [Showcase-16](https://krymzonn-tersheet.static.hf.space/print-fit-16.json),
use `attempts` and `method` in the linked JSON. Group `pf` by model and run,
include failures and multiply the mean by ten. For best-of-three, instead
take each model’s maximum `pf` per article before averaging. Stock ran only
once on Showcase-16. These scores are not outputs of `finetune.eval_command`.

[Filaments](https://tersheet-filaments.lovable.app/) shows a saved
teacher-forced replay of *Espresso*. The [visit-overlap summary](https://krymzonn-tersheet.static.hf.space/visit-overlap.json)
covers all 48 finalist drafts on Showcase-16. In `espresso.picks`, intersect
adjacent lists of expert IDs, ignoring order: for “65” the intersections
have sizes zero and eight. The padded generation counters alone cannot
reconstruct these [same-position comparisons](METHODS.md#do-the-same-experts-stay-selected).

### What the Brev rehearsal verified

The [Brev receipt](artifacts/brev_rehearsal.json) covers one H200 in the
Hopper image at the earlier implementation snapshot `3366ed50`.

1. **Paired evaluation first.** With telemetry on, Stock → the existing
   adapter at seed 73 gave Gold/Strict/Valid **0/8/8 → 23/27/32** and
   retention **167 → 148**. Generation and grading after load took
   3,102.87 → 6,383.52 seconds. All four prediction hashes matched
   historical seed 73. This repeats one seed; 17 and 42 have no such
   same-job repeat.
2. **Retraining second.** Seed 42, staged inputs, warm cache, `--no-fetch`.
   The SFT and DPO workers took 5,450.8 and 2,486.4 seconds. Total wall
   time including orchestration was 7,940.624570029 seconds (**132.34
   minutes**), excluding setup, host transfer and evaluation. The DPO
   receipt recorded the same final weight digest as the supplied adapter
   but different config and router design digests. The host could not
   traverse the checkpoint directories. **The rebuilt model was not
   scored.** The [checkpoint writer](scripts/run_tersheet_v3_full.py)
   now sets staged directories to `0755` and files to `0644` before
   rename. The collector also needs access through the parent directories.

## Optional historical CPU data rebuild

For checks possible with the supplied data alone, start with
[offline reconstruction of prompts and preference buckets](generation/README.md#offline-checks-on-the-release).
The dataset’s `provenance_index.jsonl` locates 869 training and 248
held-out records by split, row ID, line and digest. Packed copies add
no new records.

Rebuilding the original sample and packs from upstream sources additionally
requires the packing commit in local Git history, the exact
`stage_report.json` → `pins.cpu_dependencies` environment (including CPU
Torch and Hub 2.5.0), the historical exclusion sets including the retired
100-item proxy, and the original authoring, layout and selection receipts.
The seven recipe inputs alone cannot reconstruct excluded candidates.

For this archival path, set `INPUTS` to the external read-only reference
tree preserving its `data/` and `results/` layout, `MARKER` to a regular
copy of the canonical `stage_report.json`, `SNAPSHOT` to the pinned Mini
tokenizer snapshot and `SCRATCH` to an existing external scratch directory.
Use the cache filenames and digests in the [Wikipedia extractor](scripts/cohort3_wikipedia.py),
[retention builder](scripts/build_std_retention_200.py) and
[rehearsal builder](scripts/build_rehearsal_200.py) for `WIKI_CACHE` and
`BENCHMARK_CACHE`.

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

The [stager](scripts/stage_cohort3_train.py) checks the selected targets
and holdouts and rebuilds completion-only best-fit-decreasing packs. It
writes the canonical report only after both JSONL hashes match. Use
`verify --bundle "$SCRATCH/train_cohort3" --canonical-marker "$MARKER"`
instead of `rebuild` and its arguments to verify an existing bundle.

Set `BUCKETS` to the directory of five reviewed preference files in the
serialization pinned by the [assembler](scripts/build_cohort3_stage2.py), and `SHEETS`
and `RETENTION` to the two frozen evaluation JSONLs. The assembler checks
the pair order, derives 41 first-call slices from the 200 rehearsal rows
and tests both outputs against both holdouts.

```bash
python -m competition.broadsheet.scripts.build_cohort3_stage2 \
  --bucket-dir "$BUCKETS" --rehearsal-200 "$SCRATCH/rehearsal/rehearsal_200.jsonl" \
  --tersheet-eval "$SHEETS" --retention "$RETENTION" --out-dir "$SCRATCH/stage2"
```
