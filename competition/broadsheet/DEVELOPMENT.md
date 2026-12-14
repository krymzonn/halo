# Before Cohort 3: historical Broadsheet and Tersheet experiments

These studies explain the design choices behind [ters-5Pd2](METHODS.md).
They used earlier data, templates and graders. **Neither 24-item panel
is Eval-48.** The 100-item retention proxy is retired. For the finalist,
use the [Cohort-3 recipe and evaluation](COHORT3.md).

## Broadsheet v1: what to untie

The first question was whether successive visits to Mini’s core should
share an attention adapter. We compared three-epoch supervised runs on the
same 24 development items, with greedy decoding (seed 17, 3,072-token
sheet cap). The [v1 grader](scripts/broadsheet/README.md) assigned a
deterministic score `D`, including zero for rejected outputs. The separate
six-policy audit read Typst source. These scores predate the PDF-and-plot
audit and Gold rubric.

| Historical arm | Change | Pass /24 | Mean D | Retained /100 |
|---|---|---:|---:|---:|
| Stock Mini | No adapter | 0 | 0.0000 | 53 |
| B | Shared attention LoRA and trainable routers | 12 | 0.2717 | 55 |
| B untied | Separate attention LoRA per core visit | 14 | 0.4020 | 59 |
| C untied | Untied attention + fixed pass bias | 12 | 0.3558 | 60 |
| D untied | Pass bias + readout of the previous visit’s message | 15 | 0.4452 | 57 |
| E BLAP | Untied attention + token-dependent router correction | 17 | 0.4685 | 62 |
| E BLAP + readout | Add the message readout to BLAP | 13 | 0.3691 | 57 |

A fixed pass bias favors the same experts for every token on that visit.
BLAP shares a low-rank down projection within each layer and gives each
visit a different up projection. Its correction can change sign with the
input. We kept this design for later comparisons. Adding a readout to
BLAP did worse here, despite the readout’s stronger result with a fixed
bias. The table represents one training seed.

### Reconstructing the three-epoch reference

The [E_blap YAML](../configs/inkling2-E_blap.yaml) defaults to a 20-step
pilot. It freezes the experts, trains physical routers and uses rank-16
attention LoRA. BLAP rank is 8 at L6–13 and 16 at L14–17. The historical
[worker](scripts/hf_training.py) overrode both learning rates, the schedule
and step limit. To inspect those settings from the checkout root:

```bash
python -m competition.broadsheet.scripts.run_hf_job sft \
  --run sft3e-lr3e5-20261203 --arm E_blap \
  --epochs 3 --max-steps -1 --seed 42 \
  --lr 3e-5 --lr-scheduler cosine --warmup-ratio 0.05 --dry-run
```

This reconstructs arguments, not an exact replay. The December 3 run used
one H200, the Halo 1.3.0 Hopper image and the same
[Mini revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
as Cohort 3. Of 377 staged rows, a length audit found 266 sheets and all
48 rehearsal rows within 6,144 tokens. The run recorded 102 updates.
The original resolved config and trainer state were unavailable for
comparison. A full run needs the external v1 inputs, a new output store
and separate scratch.

### What a mean can hide

* **Offline group-relative training.** With six completions per prompt,
  87 of 96 groups had variation in reward. The first offline run fell to
  12/24 passes and mean D 0.2895. Rank-based advantages can give the same
  relative credit to a weak sole winner as to a strong one. That concern
  motivated explicit contrasts; this run did not isolate its effect.
* **First Broadsheet DPO.** With 97 pairs and E_blap as the frozen
  reference, mean D moved from 0.4685 to 0.4697. Four rejected outputs
  recovered and four passes disappeared, leaving 17/24. Retention fell
  from 62 to 60. The original input-length setting is unresolved.
* **Expanded data.** The v2 audit counted 273 new sheets and 51 new
  rehearsal rows, in addition to the inherited 377. The
  [verifier](scripts/verify_v2_dataset.py) checks hashes, source-family
  and text overlap, token lengths, new sheet grades and saved verdicts.
  Its expected counts are additions. With both external datasets, the
  cached Mini tokenizer and the v1 grading tools, the check is offline:

```bash
python competition/broadsheet/scripts/verify_v2_dataset.py "$V2_DIR" \
  --sealed-dir "$V1_DIR" --hf-cache-dir "$HF_HUB_CACHE" \
  --expect-sheets 273 --expect-rehearsal 51
```

## Early Tersheet: rendering versus fitting

Tersheet moved to a [two-block response](prompts/tersheet/v0.3.5.kos)
and a [two-column template](scripts/tersheet/tersheet.typ). An assessment
render could spill onto later pages, exposing a failure that a strict
compile alone could not measure. On this second 24-article panel, **pass**
meant a warning-free, policy-clean, single portrait A4 page under that
template. The four-policy grounding audit was separate.

| Historical SFT experiment | Rendered /24 | Passed /24 | Overflow findings | Passed, no flags |
|---|---:|---:|---:|---:|
| BLAP | 17 | 14 | 3 | 7 |
| Wide64 | 20 | 11 | 7 | 7 |
| Wide64 + iRou + sink at L17 | 20 | 12 | 8 | 8 |
| Three middle visits, narrow ranks + iRou + sink at L17 | 20 | 13 | 6 | 8 |
| AG27 | 16 | 8 | 8 | 6 |
| AG59×2 Resume | 17 | 15 | 2 | 9 |

**Width.** Wide64 raised attention rank to 64 at L11/L17 and BLAP rank
to 16 throughout the core, 64 at L11 and L14–17. More attempts compiled,
but long-article passes fell from 9 to 4 of 12. Two one-page drafts
generated SVGs and never placed them. Changing both ranks together cannot
establish an optimal rank for either component.

**Repeated computation.** In the first run with three middle visits, the
two scalar message blends ended near 0.0019 at the base learning rate.
The extra visits ran while passing very little of their candidate
difference forward. AG27 added 27 Astra targets to the Sol pool and used
higher rates for routing controls and blends. AG59×2 Resume continued
from that checkpoint for two epochs with 59 Astra targets each shown
twice, a fresh optimizer and a new shuffle. The blends reached 0.06883
and 0.06645. Several variables changed together.

**Router geometry.** In AG59×2 Resume the mean within-layer cosines of
the flattened *full* BLAP maps `B × A` were 0.058, 0.012 and 0.191 for
P0:P1, P0:P2 and P1:P2. All three middle visits still shared one map.
At L14–17, correlations between pairwise iRou descriptor cosines and
pristine router-row cosines ranged from −0.0102 to +0.0174. Neither
measurement counts actual expert selections. The [finalist analysis](METHODS.md#what-changed-in-routing)
instead compares the effective **up projections** of the three middle
visits and measures dispatch during generation.

### Why prefer small edits?

The first **Tersheet** preference round (R1) often replaced a flawed sheet
with a complete reference. In all ten low-fill pairs the chosen answer was
longer; the median chosen/rejected token ratio was 1.44. Rendering improved
from 17 to 23, but overflow findings rose from two to seven.

Length alone missed a revealing failure. The *ʻOumuamua* draft shrank
from 475 to 387 printed words and still overflowed. Five sections and the
figure were in the right column; only a source note remained on the left.
Moving three sections, including the figure, to the left restored a
one-page compile without deleting prose. That diagnostic edit earned no
credit in the model results.

| Starting from AG59×2 Resume | Rendered /24 | Passed /24 | Passed, no flags | Retained /100 |
|---|---:|---:|---:|---:|
| Parent | 17 | 15 | 9 | 54 |
| R1 · 62 pairs, 63 replay rows | 23 | 16 | 10 | 57 |
| Direct R2 · 37 pairs, 200 replay rows | 21 | 14 | 9 | 58 |
| Graft SFT, then the same R2 | 18 | 9 | 5 | 56 |

The graft added separate block blends and routing controls, then ran two
SFT epochs on 94 Astra sheets and 100 rehearsal rows. Its SFT multipliers
were 150× for the control group and 300× for the blends. The first
repeat’s inherited 0.06883 became 0.12262 and 0.08283 across the two
blocks. There was no intermediate evaluation isolating the graft, extra
SFT or learning rates.

Cohort 3 restarted both supervised arms from Stock Mini. **The transfer
was in the data.** Rechecking both sides of the 37 R2 pairs under the
[new template](scripts/tersheet/tersheet_cohort3.typ) showed that eight
old overflow rejections now fit. Only 20 contrasts survived. The
[preference derivation](generation/README.md#stage-2-preferences) records
which repairs entered Stage 2 and which side each inherited audit covers.

### Inspecting an older completion

The [legacy assessor](scripts/assess_tersheet.py) accepts a fenced response
or a JSONL of `id` and `completion` strings. For example, with a new
output directory and a saved response:

```bash
python -m competition.broadsheet.scripts.assess_tersheet completion.txt \
  --strict-check --out-dir /store/tersheet-report
```

Use the [non-root worker environment](scripts/broadsheet/README.md),
NumPy, Typst 0.15.x, Poppler including `pdftoppm`, and IBM Plex Sans
Regular for chart labels. Inspect the PDF page count, column heights,
figure ink and masthead lines. This CLI uses the older template. To
grade Cohort-3 predictions use the [pinned scorer](COHORT3.md#finetuneeval_command).
