# Tersheet: teaching Inkling-2-Mini to fit an article on one A4 page

Team lead: @krymzonn

[Interactive writeup](https://krymzonn-tersheet.static.hf.space/) ·
[Filaments replay](https://tersheet-filaments.lovable.app/) ·
[Reproduce the results](COHORT3.md) · [Earlier experiments](DEVELOPMENT.md) ·
[Training data and preferences](generation/README.md)

We trained [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
to turn a Wikipedia passage into an editable outline and a printable
handout in one response. On our frozen benchmark, **none of Stock Mini’s
67 drafts with a `#fig` reference produced a valid PDF**. Our specialist
produced a valid illustrated PDF on 84 of 125 such attempts.

On **Eval-48**, the frozen benchmark, **ters-5Pd2** averaged **22.33 Gold drafts
per 48 articles**, up from zero for Stock. Gold means **all layout checks
passed**. Over three attempts per article, 38 of 48 articles had a Gold
draft; 26 had one with no automated grounding flags. On a separate tool
test, passes fell from **90.0% to 56.7%**. On the separately curated
[Showcase-16](#visible-graphics-on-showcase-16), we checked the actual
drawings: **37 illustrated PDFs in 48 attempts**, 27 of them Gold.

We kept the experts frozen, extended the recurrent core from three visits
to five and trained 30.71M parameters. Supervised fine-tuning used 294
distinct teacher sheets plus general rehearsal. Preference training used
90 pairs plus replay. The comparison measures the whole recipe.

The reader labels Stock Mini, ters-BLAP, ters-5P and ters-5Pd2 as
`I2m-stock`, `Ters-Blap`, `Ters-5pass` and `Ters-5passD2`, respectively.

## From a source passage to a figure

The [prompt](prompts/tersheet/v0.3.5.kos) asks for two fenced blocks:
`kos` (Kospec, a nested outline) followed by `typst` (the page source).
The model can end the outline with a `plot` block containing JSON for a
timeline, bar chart, flow diagram, curve or regime chart. The
[renderer](scripts/render_tersheet_figure.py) draws `figure.svg`. The
Typst body must place it with `#fig("figure.svg", …)`. Text, tables and
graphics compete for space in two columns and an optional full-width band.

**Try a saved example.** In the [X’Trapolis 100 completion](configs/renderer_sample.jsonl)
(Eval-48, finalist, seed 42), the outline distinguishes the start of
Frankston peak services in 2014 from full-time service in 2016. The timeline
encodes those as separate events. [Renderer setup](RENDERER.md#prepare-once)
produces the SVG, strict and assessment PDFs and a page image from this
exact draft, without loading Mini.

**A reference is only the first step.** We matched frozen completions to
grades by article, run and SHA-256. The pattern `#fig\(\s*"figure\.svg"`
counts a reference anywhere in the raw text, at most once per attempt.

| Eval-48 · 144 attempts each | Call in text | Call and valid PDF | Call and Gold |
|---|---:|---:|---:|
| Stock Mini | 67 | 0 | 0 |
| ters-5Pd2 | 125 | 84 | 59 |
| GPT-6.1 Terra `#none` | 0 | 0 | 0 |

Of Stock’s 67 matches, 54 lacked extractable Typst source and 13 had
compiler errors. Typst reported a missing `figure.svg` on 26 of the
finalist’s 47 failed renders. Errors can coexist. A text match establishes
neither visibility nor the cause of failure.

**What actually printed?** We matched all 97 valid finalist PDFs to their
audit hashes. To locate each tagged figure we compared the rendered page
with a copy omitting that element, then inspected the original crops. Of
67 Gold drafts, **59 had a visible plot on page one**. Every one of the 38
articles that reached Gold had at least one illustrated Gold draft. The
[figure receipt](artifacts/eval_48_figures.csv) counts PDFs, not unique
designs: *Upcycling* at seed 17 repeated the same chart three times in one
PDF. We did not grade the usefulness of the drawings.

### Visible graphics on Showcase-16

We checked a **separate** set of 16 science and technical titles chosen
after training, following a GPT-6.2 Sol Fast preview of 20 candidates and
before seeing Mini’s results. Six short inputs had 1,800–3,200 Mini tokens
and ten long inputs had 4,500–7,000; 14 were clipped. This is a curated
comparison, with a different input mix from Eval-48.

Each model had **48 attempts: 16 articles × 3**. We used the same excerpts,
verbatim prompt, optional plot format and local rubric. Mini used seeds
42, 17 and 73. Remote runs were independent single-turn sessions, without
tools, repairs or generation retries. Provider defaults and budgets differed.

In the [per-run comparison](artifacts/showcase_16_comparison.csv), we
counted a PDF when the same attempt had a valid render and a recorded
figure. For every positive we checked the SVG, its Typst reference, the
audited PDF hash and the rendered pages. [Gold and Sheet](#what-the-grades-measure)
measure layout and, for Sheet, the grounding audit.

| Showcase-16 | Illustrated / attempts | Illustrated / valid PDFs | Gold | Gold, no flags | Mean Sheet /100 ± SD |
|---|---:|---:|---:|---:|---:|
| ters-5Pd2 | **37/48** | **37/44** | 30 | 17 | 71.46 ± 7.03 |
| GPT-6.2 Astra `#low` | 1/48 | 1/48 | 28 | **23** | **78.49 ± 1.99** |
| GPT-6.1 Terra `#none` | 0/48 | 0/37 | 19 | 18 | 58.18 ± 7.96 |
| Claude Haiku 5.5 `#none` | 0/48 | 0/15 | 2 | 1 | 17.45 ± 1.85 |

The finalist produced **24 timelines, nine bar charts and four flows**,
at least one illustration on every title. Of those 37 PDFs, **27** were
Gold and **16** were Gold with no flags. Three plots appeared after page
one: *Bicycle* (42, p. 2), *Espresso* (17, p. 2) and *Papermaking* (17,
p. 5). The other models together produced one illustration in 144 attempts:
Astra’s *Bicycle* timeline in run 1. This measures use of the optional
format, not ability under a required-plot prompt or the value of the plots.

**Astra was more reliable at fitting one page.** All 48 Astra drafts
passed Strict (one warning-free A4 page), compared with 36 for the
finalist. Sheet above is mean ± sample SD over three runs. Selecting the
highest Sheet points per title, with first-page fill as tiebreaker, gave
both models 14 Gold titles. Astra led 93.44 to 91.41 on these selected
drafts: 1.56 points from one more Strict page and 0.47 from grounding.

The layout checks explain two reversals. On *Refrigeration*, Mini made
three Gold pages, including price bars at 42 and a timeline at 73. All
three Astra drafts missed only the masthead check. On *Intel 4004*, Astra
earned two Golds; Mini used the lone year `1971` in `meta` all three times.
The template requires a span for numeric scope. All three assessment PDFs
rendered, but none passed Strict.

## What the grades measure

The [local scorer](scripts/score_cohort3_sheets.py) compiles with Typst
0.15.1, [fixed fonts](RENDERER.md) and the [Cohort-3 template](scripts/tersheet/tersheet_cohort3.typ).
Strict mode enforces the page constraint; assessment mode exposes spill.
Counts are cumulative.

| Tier | Test | Additional points |
|---|---|---:|
| Fail | No valid assessment PDF | 0 |
| Bronze+ (`valid`) | Portrait A4 assessment PDF, possibly multiple pages | 1.5 |
| Silver+ (`strict`) | Warning-free single portrait A4 page in strict mode | 2.5 |
| Gold (`clean`) | Strict and a single assessment page with no findings, including output structure, finish, masthead, template and plot checks | 5 |

For valid renders, White Circle compared the source with extracted PDF
text (strict if it passed, assessment otherwise) and declared plot data
when rendered. Its [four policies](generation/policies.json) cover
unsupported facts, wrong bindings, lost qualifiers and off-source claims.
`W = 1 − distinct flagged policies / 4`. **No flags** means W=1 on this
draft. Failures have no audit and earn zero.

The secondary **Sheet** score is
`(1.5 × Valid + 2.5 × Strict + 5 × Gold + ΣW) / (N / 10)` out of 100.
All N attempts count. A Gold with four flags still earns 9/10, versus
5/10 for a Silver-only draft with no flags. This weighting makes page fit
decisive; we report the unflagged intersection separately.

### Print Fit

Two pages can earn the same grade while one leaves most of the paper
empty. After inspecting the drafts we added [Print Fit](https://krymzonn-tersheet.static.hf.space/#print-fit)
to the reader to explore a preference for fuller pages with a graphic.
Gold remains the primary result. Neither the historical Sheet scores nor
the requirements given to the models changed.

Start with the draft’s Sheet points out of ten, including W. Subtract
0.1 for each percentage point of first-page fill below 60%, and one point
if no plot rendered in the supplied format. Floor the result at zero;
failures get zero. Fill measures occupied bands across both columns, with
no bonus above 60%. Even a plot on a later page counts. Multiply the mean
over all attempts by ten to report Print Fit out of 100.

On [Eval-48](https://krymzonn-tersheet.static.hf.space/print-fit-48.json),
mean Print Fit rose from 1.67 for Stock Mini to 50.52 for ters-5Pd2.

| [Showcase-16](https://krymzonn-tersheet.static.hf.space/print-fit-16.json) | ters-5Pd2 | GPT-6.2 Astra |
|---|---:|---:|
| Mean Print Fit | 66.18 | 67.09 |
| Best Print Fit per title, averaged | 90.77 | 83.38 |

On Showcase-16, Astra led on average. The order reversed when we chose
each model’s highest unrounded Print Fit per title. Ties favor a rendered
PDF, then greater first-page fill, then the original attempt order.
This selection differs from choosing by Sheet, where Astra led even
after selection (93.44 vs 91.41). Figures were optional. The retrospective
weights reward drawing one, not whether it helps or states a fact correctly.

## Frozen Eval-48

Before Cohort-3 training we [sampled articles](scripts/build_cohort3_eval_48.py)
from eight shards of [English Wikipedia, 20231101.en](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa).
Seed 20261210 shuffled row groups and articles. The first feasible selection
had 24 short (2,500–5,000 Mini tokens) and 24 long (5,001–8,500) sources,
24 distinct initials per band and 26 overall. Four long texts were clipped
at complete prose lines. Training overlap checks on IDs, article identities
and exact and near prompts found no matches. Base-model exposure is unknown.

Both Mini arms used the same articles and 200 retention items, one draw per
item and seed, temperature 0.7, batches 8/32 and output caps 3,072/1,024.
Hugging Face Jobs ran the arms separately. Seeds vary decoding on one
trained checkpoint. Seed 42 informed selection.

| [Stock → ters-5Pd2](artifacts/historical_seeds.csv) | Valid /48 | Strict /48 | Gold /48 | Gold, no flags /48 | Sheet /100 | Retention /200 |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 9 → 32 | 9 → 27 | 0 → 21 | 0 → 12 | 9.17 → 51.72 | 168 → 149 |
| 42 | 7 → 33 | 7 → 30 | 0 → 23 | 0 → 14 | 7.03 → 55.89 | 170 → 148 |
| 73 | 8 → 32 | 8 → 27 | 0 → 23 | 0 → 10 | 8.18 → 53.02 | 167 → 148 |
| **Mean** | **8 → 32.33** | **8 → 28** | **0 → 22.33** | **0 → 12** | **8.13 → 53.54** | **168.33 → 148.33** |

All 24 Stock Strict pages missed the required output structure. Strict
pages without flags rose from 13 to 49, of which 36 earned Gold. Across
all 67 finalist Gold drafts, 214,193 input words became 30,995 printed
words (**6.91×** pooled, **6.40×** median per draft). We counted
whitespace-separated strings containing a letter or digit and repeated
the input for each Gold output. This measures text reduction, not factual
coverage.

**Selection sensitivity.** Leaving out seed 42 gives 0 → 44 Gold in 96
attempts and mean Sheet 8.67 → 52.37. The same 48 articles recur, so this
check cannot stand in for an independent holdout.

### How much does the rubric matter?

We also ran GPT-6.1 Terra `#none` three times on these articles with the
same prompt and grader. Each article got a fresh session per run. Only
the articles are paired across providers; compute and sampling differ.

| Eval-48 | Strict /144 | Gold /144 | Gold, no flags /144 | Articles with Gold /48 | With unflagged Gold /48 | Sheet /100 |
|---|---:|---:|---:|---:|---:|---:|
| Stock Mini | 24 | 0 | 0 | 0 | 0 | 8.13 |
| ters-5Pd2 | 84 | 67 | 36 | 38 | 26 | 53.54 |
| GPT-6.1 Terra | 116 | 40 | 28 | 23 | 16 | 53.70 |

The **0.16-point gap** hides different strengths. Terra produced 32 more
Strict drafts; Mini earned 27 more Golds. On rendered subsets, mean W
(averaging run means) was 0.9210 for Terra, 0.8295 for the finalist and
0.8722 for Stock. The models did not render the same subsets.

The [masthead test](scripts/tersheet/layout.py) requires one rendered
line each for title and subtitle. Of Terra’s 76 Strict drafts below Gold,
73 had a masthead finding and **68 had only that finding**. Mini had 15
masthead-only misses. **Counterfactual:** waiving only this check and
holding all other terms fixed would move Mini/Terra from 67/40 to **82/108**
Gold and from 53.54/53.70 to **58.75/77.31** Sheet. The original grades
stand. The near-tie does not establish general parity.

<details>
<summary>Additional Eval-48 comparisons: one run per model</summary>

These contextual runs used different endpoint budgets and reasoning
settings. Each count is out of 48; two DeepSeek timeouts and one GLM
timeout count as failures.

| Model | Valid | Strict | Gold | Gold, no flags | Sheet /100 |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Astra `#low` | 47 | 47 | 23 | 21 | 72.19 |
| DeepSeek V4.1 Flash 1017 `#low` | 22 | 14 | 6 | 3 | 24.43 |
| GPT-6 Luna `#none` | 25 | 24 | 3 | 1 | 28.23 |
| Claude Haiku 5.5 `#none` | 22 | 21 | 1 | 1 | 22.97 |
| Inkling-2-Small `:floor` `#med` | 15 | 13 | 1 | 0 | 15.16 |
| GLM-5.4 `#low` | 10 | 9 | 0 | 0 | 9.48 |

</details>

### How much does a retry buy?

The [article-level grades](artifacts/historical_sheets.csv) show how
unevenly those 67 Gold drafts were distributed. **Eight titles passed all
three times**, 13 passed twice, 17 passed once and ten never passed.
*Catherine Browman* alone had three unflagged Golds. *Field goal* failed
to render three times.

Replaying **42 → 17 → 73** and stopping at the first Gold used 89 attempts
and returned 38 Golds, 24 without flags. Across all six seed orders the
unflagged count ranged from 18 to 24. Inspecting all 144 attempts revealed
26 titles with an unflagged Gold. Both tests must pass on the **same**
draft. This is a replay of saved outputs, not a latency measurement.

## What to check before printing

An unflagged page can still disagree with its source. These examples were
selected after grading. Each points to a different place to look.

| Where to look | Source → output |
|---|---|
| Plot data · *Bicycle*, Showcase-16, 17 | The source says “exceeding 500 million” Flying Pigeons. The outline keeps “exceeded”; the bar encodes `{"label":"Flying Pigeon","value":500}` in millions. Gold, no flags. |
| Printed prose · *Diego Biseswar*, Eval-48, 42 | The outline has 30 league matches and seven goals. The PDF says “30 league goals and seven goals.” No flags. |
| Precision · *Sport in Romania*, Eval-48, 42 | “Almost a quarter” of 307 medals becomes an exact 77 in a bar. All three drafts earned Gold and drew flags; the flags do not locate that bar. |
| Source gaps · *Halley’s Comet*, Showcase-16, 73 | The snapshot already had gaps inside the passage. Mini supplied dimensions and a 150,000 km diameter without textual support. The printed Vega temperature of −74 to −69 °C also conflicts with [mission evidence](https://doi.org/10.1038/321266a0). Gold, no flags. |

Check qualifiers in the plot as well as the prose, and compare the print
with the input even when the outline looks right. The audit does not
measure completeness, reading benefit or the time needed to correct a page.

## What specialization cost

| [Retention](scripts/eval_std_retention_200.py) · three draws per item | Stock Mini | ters-5Pd2 |
|---|---:|---:|
| Knowledge ([ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) and [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)) | 132/150 | 131/150 |
| Math ([GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)) | 107/150 | 101/150 |
| Instruction following ([IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) subset) | 131/150 | 128/150 |
| Native tools | 135/150 | 85/150 |
| **Total** | **505/600** | **445/600** |

Tools accounted for **50 of 60 lost passes**. In 30 of the finalist’s
65 tool failures, removing a visible introduction would leave the correct
calls and typed arguments. The grader ignores call order but forbids
visible prose with a required call. We kept the failures. This diagnostic
does not explain every miss.

General rehearsal occupied 150 of 538 supervised rows but just **7,669
of 666,420 target tokens (1.15%)**. Only three preference pairs isolated
a preamble before otherwise correct calls. A matched experiment varying
direct-call supervision would test whether more examples help.

Mean generation time per seed for both suites rose from **42m22s to
1h43m40s**, excluding startup and grading. Output lengths also changed.
See the [paired timing](COHORT3.md#what-the-brev-rehearsal-verified) for
the one seed repeated with both arms and grading in the same job.

## Five visits to twelve layers

[Stock Mini](../../agent-docs/models/inkling2.md#inkling-2-mini) already
loops (26.4B parameters, 5.4B active counting stock repeats). Layers
0–5 run once, layers 6–17 run three times and layers 18–23
run once. We used **P0 → P1a → P1b → P1c → P2** in the core. That raises
layer applications from 48 to 72 (+50%). Each router selects eight distinct
experts from 128 per position. We trained the physical router weights,
shared across visits, and kept the expert MLPs frozen.

**Attention.** Core visits P0, P1 and P2 have separate [LoRA](https://arxiv.org/abs/2106.09685)
factors for Q, K, V, output and relative-position bias. The three middle
visits share P1 factors and sink offsets but have independent KV caches and
short-convolution histories. Cache offsets are 0, 18, 30, 42 and 54. Ranks
are 64 at global layers 5, 11, 17 and 23 and 16 elsewhere; LoRA α is twice
the rank.

**Messages.** After P0 each visit restarts from the prelude and reads
block states from the previous visit. For each repeat `k` (P1b, P1c) and
block `b` (L6–11, L12–17), we blend the candidate `C` into the message
source `S` in fp32 before normalization:

`S[b] ← S[b] + α[k,b] × (C[b] − S[b])`

These four α values are distinct from LoRA scaling. At initialization,
α=0 preserves the previous message while allowing a gradient through
`C − S` to the coefficient. The extra visit still executes.

**Routing.** The [loop controls](../../agent-docs/models/inkling2.md#inkling-2-mini-loop-adapters)
modify scores before a single dispatch per layer visit:

1. **BLAP** adds a token- and visit-dependent correction
   `B[layer,visit] × A[layer] × RMSNorm(x)` to router logits. The shared
   down projection has rank 8, or 16 at L11 and L14–17. Up projections
   start at zero. P1b and P1c each add a separate, initially zero residual
   to P1a’s up projection.
2. **iRou**, at L11 and L14–17, uses a softmax over the provisional logits
   to average all 128 learned 64-dimensional expert descriptors. A linear
   projection adds that summary back to the logits. No expert has run yet.
3. **Sink feedback** at L11 and L17 uses the attention probability assigned
   to the sink instead of visible keys. A visit bank supplies offsets for
   24 heads. We average three heads per KV group and project eight means to
   128 logits. Final top-eight selection uses sigmoid scores plus Mini’s
   correction bias.

| [Trainable component](scripts/run_tersheet_v3_full.py) | Scalars |
|---|---:|
| Attention LoRA factors | 23,150,592 |
| Physical routers | 7,077,888 |
| BLAP down and up projections | 365,568 |
| P1b/P1c residuals | 34,816 |
| iRou descriptors and refinement | 81,920 |
| Sink offsets and readouts | 2,192 |
| Message blends | 4 |
| **Total** | **30,712,980** |

The adapter stores another 3,072 correction-bias values outside the
trainable count. A generic LoRA merge would lose the routing and schedule.

## Training and checkpoint choice

**Supervised fine-tuning (SFT).** On Modal we trained two arms independently
from the post-trained Mini assistant. Both saw 94 GPT-6.2 Astra targets
twice, 200 Sol/Sol Fast targets once and 150 general dialogues. Halo packed
538 rows into 321 sequences, training on assistant tokens only. The
[recipe](configs/cohort3_recipe.toml) uses seed 42, a 12,288-token cap,
three epochs, accumulation 8, 123 updates and cosine decay from `3e-5`
after 5% warmup. In the five-visit arm, iRou refinement, sink controls
and subpass residuals used 20× the base rate and the four blends used
100×. Physical routers and descriptors stayed at the base rate.

**[Direct preference optimization](https://arxiv.org/abs/2305.18290) (DPO).** Only ters-5P continued on
Hugging Face Jobs. The [90 pairs](generation/README.md#stage-2-preferences)
comprised 47 tool contrasts, 20 repairs that survived a template change,
eight long-article errors sampled from this SFT parent, three isolated
layout edits and 12 factual edits screened by White Circle. All 43 sheet
prompts appeared in SFT and 39 winners matched SFT verbatim. The contrasts
matter: “Less than 5,000 km²” and “Exactly 5,000 km²” both fit the page.
Only the first preserves the bound.

For each pair, `g` is chosen minus rejected **summed** completion log
probability. We cached the SFT reference. The [loss](scripts/run_tersheet_dpo.py)
uses `m = 0.1 × (g_policy − g_reference)` and the pair term
`weight × [softplus(−m) + 0.15 × mean chosen token NLL]`.
The 20 transferred weights sum to 18.5; the other 70 are 1 each.
Replay adds mean token negative log-likelihood at weight 0.25 over 200
dialogues and 41 first-call slices. White Circle filtered data offline.
Two epochs, 23 updates each, used accumulation 4, cosine decay from `5e-6`
and both learning-rate multipliers reset to 1×. Mean pre-update margin,
weighted by pair count, rose from +0.0429 to +0.5038. This describes
training relative to the reference, not held-out preference accuracy.

The second epoch moved attention and router weights about a third as far
as the first. Pooled L2 distances between successive saves were 0.21489
then 0.07258 for attention LoRA factors and 0.16086 then 0.05567 for
physical routers. Factor distance does not measure the change in the
effective LoRA product.

| Seed 42 only | Valid /48 | Strict /48 | Short + long Gold | Gold, no flags | Retention /200 |
|---|---:|---:|---:|---:|---:|
| Stock Mini | 7 | 7 | 0 + 0 | 0 | 170 |
| ters-BLAP · three-visit SFT | 24 | 20 | 7 + 5 | 1 | 143 |
| ters-5P · five-visit SFT | 30 | 25 | 14 + 5 | 15 | 135 |
| **ters-5Pd2 · DPO epoch 2** | **33** | **30** | **11 + 12** | **14** | **148** |

The net SFT difference was on short articles. After DPO the parent’s five
long Golds held and seven more appeared, while short Gold fell by three.
Total Gold rose from 19 to 23, yet unflagged Gold fell by one. We selected
epoch 2 for the three-seed evaluation. There is no matched epoch-1 score.

One preference moved a figure out of the full-width bottom band while
keeping text and graphic fixed. All three seed-42 articles with such
figures at SFT kept them elsewhere after DPO. Other apparent repairs
were omissions: *Portland Trail Blazers* and *Visigothic Kingdom* lost
their missing-asset errors by dropping the figure call.

The three-visit comparison trained 22,855,680 parameters. Of the 7,857,300
extra trainables in ters-5P, **7,716,864 went to attention**. Ranks, visits,
routing and learning rates changed together. To isolate the router, a
useful control would keep five visits, attention capacity, data and update
count fixed and simplify only the routing.

## What changed in routing?

The [generation counters](scripts/routing_telemetry.py) include prompt,
generation and padding. The suites and output lengths differ. These are
aggregates, not aligned tokens or evidence that a particular expert draws
charts.

**Does the transition follow the visit number?** At L17, Expert 124 went
from almost universal selection to about one position in twenty on visit
three in both models, even though that visit changed roles.

| Sheets, seed 42 · logged positions selecting Expert 124 | Visit 1 | Visit 2 | Visit 3 | Visit 4 | Visit 5 |
|---|---:|---:|---:|---:|---:|
| Stock Mini | P0 99.99% | P1 100% | **P2 4.90%** | — | — |
| ters-5Pd2 | P0 99.99% | P1a 100% | **P1b 4.81%** | P1c 4.90% | P2 4.57% |

Each expert takes at most one of eight slots. Multiply slot share by eight
to get the fraction of positions. Across seeds 17/42/73 the finalist’s
P1b sheet rates were 4.98%, 4.81% and 5.00%; on retention they were
13.02%, 14.17% and 11.85%. The shift already exists in Stock. Masking
padding and matching identical prefixes would help test the pattern.

**Could the revisits share a correction?** We measured cosine similarity
between effective BLAP up projections, flattened and concatenated across
L6–17. The last two columns show the separately learned message blends.

| Checkpoint | P1a:P1b | P1b:P1c | P1b α lower / upper | P1c α lower / upper |
|---|---:|---:|---:|---:|
| ters-5P | 0.35519 | 0.96955 | 0.145968 / 0.049695 | 0.145193 / 0.050882 |
| ters-5Pd2 | 0.35472 | 0.96957 | 0.146012 / 0.049668 | 0.145233 / 0.050855 |

P1b and P1c look alike in weight space. The lower block admits about
three times as much of the candidate difference as the upper block.
Neither observation establishes redundant work. Tying the residuals,
zeroing a blend and skipping a visit are three different experiments.

### Do the same experts stay selected?

We replayed all 48 finalist Showcase-16 drafts on an H200, feeding each
saved sequence in full instead of sampling a new continuation.
For each visible prediction in each physical layer L6–17,
we counted the expert IDs shared by two visits and divided by eight,
ignoring rank. These teacher-forced, unpadded measurements are separate
from the generation counters above.

| [Transition](https://krymzonn-tersheet.static.hf.space/visit-overlap.json) | IDs retained | Expected under shuffled alignment |
|---|---:|---:|
| P1a → P1b | 48.4% | 13.5% |
| P1b → P1c | 94.6% | 15.8% |

Retention rose in **all 576 draft/layer comparisons**. We weighted drafts
by their prediction counts (70,336 predictions total), then averaged the
12 layers equally. The shuffled expectation pairs positions independently
within each draft and layer, preserving how often each expert was picked
on each visit. The last two middle visits often select the same IDs. Their
weights, inputs and outputs can still differ.

**Inspect one prediction in [Filaments](https://tersheet-filaments.lovable.app/).**
The eight-card Lovable demo uses the *Espresso* article. Its *Four readers*
view holds the finalist’s seed-42 text fixed across four checkpoints, covering
1,151 predictions. In Card 7, at L17 on the prediction of “65”, all eight
picks change from P1a to P1b, then the same eight recur at P1c in a different
order. Across that draft at L17 the corresponding averages are 27.1% and
95.0%. These are saved measurements, not live inference or a test of
what would happen if we removed a visit.

### Routing refinement and final dispatch

**How often did iRou revise the selection?** A flip means that refinement
changed at least one top-eight ID *within* a forward pass, before sink
feedback. From SFT to DPO at L16 P1a, seed 42, the flip rate fell from
**2.06% to 0.17%** on retention (both 200/200). On sheets it fell from
**2.86% to 0.35%**, but the resumed SFT run logged only batches 3–6
(32/48) against 48/48 for the finalist. All 48 drafts were graded in
both runs.

Final dispatch can still move elsewhere. On retention, P1a’s mean total
variation between SFT and DPO expert histograms was 8.12% across the core
(half the L1 distance between normalized counts per layer). It peaked at
L9, 11.72%, versus 5.83% at L16. The finalist’s L17 P1a sink mass also
differed by task: 25.50% on retention versus 9.62% on sheets at seed 42.
Neither the within-run flips nor the between-run distributions identify
the cause of a lost tool call or a better page.

See [the evidence guide](COHORT3.md#reading-the-historical-measurements)
to recount the saved results and [the telemetry instructions](COHORT3.md#read-routing-counters)
to collect new counters.
