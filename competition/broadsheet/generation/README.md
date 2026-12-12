# How the Cohort-3 training examples were made

The [training command](../COHORT3.md) starts from accepted data. These separate
tools reconstruct the author requests, editorial changes, Mini prompts and
preferences. They use the [same prompt](../prompts/tersheet/v0.3.5.kos),
[renderer](../scripts/score_cohort3_sheets.py), [native grader](../scripts/eval_std_retention_200.py)
and [DPO encoder](../scripts/run_tersheet_dpo.py) as the submission.

## Offline checks on the release

From the checkout root in Halo 1.3.0, `/data` denotes the dataset snapshot and
`/store` writable scratch. Output directories must be new. These commands use
CPU only, with no remote calls:

```bash
python -m competition.broadsheet.generation.teachers /data wp-history-of-geology
python -m competition.broadsheet.generation.teachers /data wp-pre-christian-slavic-writing --rate
python -m competition.broadsheet.generation.rollouts --data /data --out /store/prompts
python -m competition.broadsheet.generation.preferences /data --out /store/buckets
python -m competition.broadsheet.scripts.build_cohort3_stage2 \
  --bucket-dir /store/buckets --rehearsal-200 /store/buckets/rehearsal_200.jsonl \
  --tersheet-eval /data/eval_48.jsonl --retention /data/std_retention_200.jsonl --check-only
```

The first two print one JSON request each. The next two reconstruct the exact
50 tool and 24 long prompt files and all five preference buckets. The last
command checks assembly, holdout separation and final digests. Bucket names,
counts and hashes live in [the assembler](../scripts/build_cohort3_stage2.py).
The public pairs digest starts `25115c72`; the release removed 81 service
receipt references from 32 lines, preserving row order, key order and spacing.

[preferences.py](preferences.py) reads the accepted samples, human-readable
edit records and measurements in `pairs_cohort3_stage2.jsonl`. It rebuilds
native targets from replay dialogues and reconstructs sheet sides from SFT
teachers, edits and sampled rejections. It checks the winner and rejection
hashes, WC evidence where applicable, length ratios, weights and byte-level
bucket pins. This verifies derivation **given** the sampled outputs, saved
decisions and measurements. It cannot independently regenerate the closed
teachers or prove that a new draw would yield the same text.

Optional `preferences` checks:

* `--snapshot "$SNAPSHOT"` retokenizes 180 sides using the pinned Mini tokenizer,
  including native channel boundaries and sampled IDs through EOS.
* `--font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf` rerenders
  both sides of all 43 sheet pairs, checks the render classes and reconstructs
  the 24 factual WC payloads. This needs [renderer setup](../RENDERER.md)
  plus the historical `pdftotext` on `PATH` (Poppler 26.10.0, executable SHA-256
  `c5049590d79367397ee658bc61bca409be621a64e9fd9c89f29498b706612607`).
  This optional audit uses a separate tool from the three Poppler programs
  needed for evaluation. Other versions can change whitespace and fail the
  payload hash check. `--allow-root` has the same isolated-container meaning
  as in evaluation.

## Source and output index

The dataset's `provenance_index.jsonl` locates rows by `(split, row_id)` with
one-based lines and hashes. In `train.jsonl`, a sheet has
`provenance.stage_kind = tersheet`. The second message is `Source: Wikipedia, TITLE`,
a blank line, then the exact excerpt. The last is the accepted answer.
`provenance.source` records page, URL, source hash, token count and extraction
metadata. The source is English Wikipedia `20231101.en` at
`b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. The snapshot lists CC BY-SA 3.0/GFDL;
the frozen rows label the adaptations CC BY-SA 4.0. See the dataset card and
`WIKIPEDIA_ATTRIBUTION.tsv` for contributor histories, edits and license scope.
The [extractor](../scripts/cohort3_wikipedia.py)
and [holdout builder](../scripts/build_cohort3_eval_48.py) describe normalization
and identities. The released excerpts fix the inputs; the historical candidate
lists and excluded articles are separate.

`provenance.accepted_target` names the teacher, origin and completion hash.
Relative report and PDF names identify historical artifacts, not downloads.
`stage_report.json` binds the SFT inputs and records the selection IDs,
score distribution, tokenizer pins and packing. [The stager](../scripts/stage_cohort3_train.py)
joins authoring and audit receipts, repeats the 94 gold sheets twice (`#ag1`
and `#ag2`), adds 200 Sol sheets and 150 general rows, shuffles at seed 42
and packs 538 records into 321 completion-only packs.

### Authors, outline selection and repairs

[teachers.py](teachers.py) implements the turn loop, event checks and ranking.
OpenCode used OpenAI subscription models. The model strings below include
the requested effort when one was set. No explicit temperature or seed was
supplied to these closed models. The student uses `reasoning_effort=none`.

* `openai/gpt-6.2-astra#high`: 30, 40 and 40 articles, with 27, 32 and 35
  accepted. `tersheet-author` used the verbatim Tersheet system prompt, tools
  denied, one archived session per article, two workers, 900 seconds per turn.
  Up to three turns shared the session. Feedback included strict findings,
  fill, body heights, imbalance and a batch-specific plot suggestion. The
  early stop required strict, 70–94% fill, imbalance ≤0.25 and a plot on
  turn one. `best_attempt` ranks valid renders in source order. Final gold
  selection required strict, fill ≥70%, imbalance ≤0.25 and matching W=1.
* [sol.py](sol.py): `openai/gpt-6.2-sol#medium` supplied 21 pilot and nine
  later sheets. `openai/gpt-6.2-sol-fast` supplied 170; its recorded name has
  no effort suffix. Fresh archived sessions, 720 seconds per turn, up to
  four attempts. The pilot used the default agent and allowed only the
  kospec skill and its two reference reads. It could add three layout turns
  after a sparse or missing-figure draft. The later `tersheet-writer` denied
  tools, used `SYSTEM` and repeated the original request plus draft and issues
  on repairs. The nine retained non-fast requests predate the title-length
  hint. The code computes Mini budgets and reproduces these prompt variants.
* Pilot exceptions: `correct_workspace` scopes the 30–40% observation in
  *Grounding in communication*, removes an unsupported outcome and replaces
  the flow with the five-turn exchange. The final *Fife Symington* excerpt
  omits lines 66, 72–74 and 86 (zero-based) after authoring. `--original-source`
  takes the original pilot text and checks both hashes before rebuilding
  that author request.
* [assessment.py](assessment.py) uses the original [teacher template](../scripts/tersheet/tersheet.typ)
  for dual compilation, layout, plot and masthead diagnostics. Page fill
  counts occupied 6 mm bands in each column, weighted by width. `--cohort3`
  selects the [later template](../scripts/tersheet/tersheet_cohort3.typ).
* WC406: 406 of 460 Sol targets had zero flags. The later layout check
  protected 89 curve, regime or escaped-currency rows, including one below
  the thresholds. Nine other rows missed 65% fill or exceeded 0.25 imbalance.
  `openai/gpt-6.2-astra-fast#medium` rated the remaining 308 outlines for
  selection only. [rater.txt](rater.txt) is the exact denied-tools agent
  definition. Only the extracted `kos` block was sent. Eight workers, fresh
  sessions, 300 seconds each, up to three attempts on malformed JSON.
  Responses needed an integer 0–100 and a ten-word reason. Ranking used
  descending score and fill, then ascending imbalance and ID. The top 111
  reached a cutoff of 92. `--rate` recovers requests for these retained IDs.

`author` and `rate` take an `ask` callback returning OpenCode `run --format json`
events. `invocation` reconstructs argv and timeout for a provider callback;
only Astra repairs reuse the preceding session. The CLI consumes saved streams
with `--events TURN1.jsonl ...` in order, checks session continuity, stop and
zero-cost receipts, and prints request hashes. Author replay also needs
`--out DIR` and renderer paths; Sol needs `--tokenizer "$SNAPSHOT/tokenizer.json"`.
Single-article replay starts diversity counts at zero; batch ranking uses
the preceding winners. Event streams, intermediate drafts, local skill
references and provider state are outside the release. Accepted output text
and the edited training pairs are in the dataset.

### White Circle

[grounding.py](grounding.py) constructs the two events for `/api/events` and
reduces a saved service reply. Source text goes first, then `pdftotext -raw`
output and any declared plot JSON. The [four inline policies](policies.json)
check unsupported facts, bindings, lost qualifiers and off-source claims.
The audit version hashes the policy file followed by `pdftotext-raw+plot-v1`.
The `audit` function takes a configured client and service routing and run
identifiers from its caller. The CLI never initializes a provider client.

```bash
python -m competition.broadsheet.generation.assessment "$TEXT" /store/render \
  --font-dir /data/fonts --figure-mono-font /data/DejaVuSansMono.ttf
python -m competition.broadsheet.generation.grounding "$EXCERPT" "$TEXT" /store/render/strict.pdf
```

`EXCERPT` and `TEXT` are exact UTF-8 source and completion files. The second
command prints the request content without sending it. `--reply FILE` instead
returns hashes, booleans and W from a saved JSON response. All four distinct
non-shadow verdicts must be present. W = 1 − flags / 4. W=1 means unflagged;
geometry is invisible to this check. The finalist used WC offline, outside the
loss. The paired Stock/finalist audit covered 121 valid renders; invalid ones
have no WC score.

## Stage-2 preferences

`pairs_cohort3_stage2.jsonl` stores the ordered prompts and the following
accepted outputs. The line ranges are inclusive.

| Lines | Source code | Derivation |
|---|---|---|
| 1–47 · A | [rollouts.py](rollouts.py) | First invocation or final no-call text of 50 train-only dialogues. All 41 call-required samples had omitted calls, visible preambles or thinking. Six no-call answers failed editorial review; 35, 37 and 43 were acceptable paraphrases. `chosen_message` preserves native calls. `rejected_text` preserves channels, `rejected_token_ids` includes EOS. |
| 48–67 · B transfer | [r2.py](r2.py) | Rerendered 37 earlier pairs. Eight overflows now fit, one empty column reflowed, eight imbalances lost the contrast. Retained one duplicated section, 18 syntax/plot/masthead contrasts and the Catskill factual correction. Relative weights A/B/C/D = 2/1.5/1.5/1, scaled by 37/60 on the original pool. |
| 68–75 · B long | [edits.py](edits.py) | All eight finished v5 long samples are verbatim rejections. Six winners match SFT. Two sections were cut from *Kolmogorov complexity*. *Mills Observatory* gained source-backed notes and a section on the public lectures. `LONG_REASONS` records individual decisions, including content errors on clean renders. |
| 76–78 · B layout | [edits.py](edits.py) | Move the *Zona Austral* figure into a full-width bottom band or append two empty headings to *Trams in Lviv* and *Yimbun Railway Tunnel*. Both sides remain clean. |
| 79–90 · C | [edits.py](edits.py), [grounding.py](grounding.py) | Each `edit.before` → `edit.after` changes one printable passage only. Fresh four-policy checks on both sides kept 2/15 then 10/18 with clean renders, chosen W=1 and rejected W≤0.75. The two receipts bind the excerpt, completions, PDFs and payloads. |

R2 has no inline SFT provenance. The join uses article ID, exact prompt and
source digest. Eighteen winners match SFT (13 Astra, five Sol Fast). Seventeen
rejections were constructed from a verified reference. Three came from the
earlier Mini pool: *Catskill Escarpment* asserts a seed collection contradicted
by the source; *Nodocephalosaurus* and *Telepsychiatry* use repaired Mini
winners. Their inherited WC receipts bind the **pre-edit rejection**, not the
winner. `r2_render` records the original template, `cohort3_render` the recheck.
All 43 sheet pairs used a 0.85–1.15 chosen/rejected completion-token ratio.

[build_rehearsal_200.py](../scripts/build_rehearsal_200.py) constructs the
general pool from GSM8K, ARC, MMLU and authored instruction and tool dialogues.
`rehearsal_stage2.jsonl` preserves those 200 rows and adds 41 first-call slices.
The [assembler](../scripts/build_cohort3_stage2.py) joins preceding user turns,
keeps parallel calls together and stops before tool results.

## Historical inputs and sampling

The following optional paths need records beyond the dataset snapshot:

* `python -m competition.broadsheet.generation.archive /data "$INPUTS" --prompts-72 /store/prompts_72.jsonl`
  uses the [historical reference tree](../COHORT3.md#optional-historical-cpu-data-rebuild)
  plus original Sol pilot sources and teacher checkpoints. It checks requests,
  Astra ranking, WC joins and all 308 outline hashes, then rebuilds the 59
  earlier Astra winners plus the 13 longest eligible currency prompts.
* `preferences --samples-dir DIR` uses `tool50.jsonl`, `long24.partial.jsonl`
  and `rollouts_72.jsonl` together to join 58 sampled rejections, including
  the native token IDs. `--historical-r2 FILE` with renderer paths tests
  transfer on the full `pairs_r2.jsonl`. The release records the surviving
  edits; it omits unused samples and excluded candidates.
* [rollouts.py](rollouts.py) accepts `--prompts-72 FILE` instead of `--data`
  for the earlier pool. Adding **both** `--adapter DIR --cache DIR` enables
  GPU decoding with a local pinned base and exact parent weights. These
  intermediate parents differ from the published DPO adapter.

Both used post-trained `thinkingmachines/Inkling-2-Mini` at
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, BF16, grouped GEMM, seed 42,
temperature 0.7, top-p 0.95, top-k 0. Modal sampled AG59x2 Resume epoch 2
in length-sorted batches of 12 with one seed and a 3,072-token cap.
Hugging Face Jobs sampled the Modal v5 SFT epoch-3 adapter in batches of
32 tools (1,024 tokens) and eight sheets (3,072 tokens). The [suite](../scripts/eval_cohort3_suite.py)
seeds each sorted batch from the seed, batch number and first ID. The long
pool took eight each from 5k, 6k and ≥7k bands after exclusions. One excluded
R2 article, *Good Party*, is absent from SFT; the public reconstruction uses
its ID and verifies both full prompt-file hashes. Only the first completed
long batch was available for preferences.
