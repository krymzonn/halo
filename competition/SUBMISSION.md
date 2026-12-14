# Tersheet: A4 handouts from Wikipedia with Inkling-2-Mini

Team lead: @krymzonn

- Track: `ft-inkling` · Model: `thinkingmachines/Inkling-2-Mini` · Public fork branch: `work`
- Best-use tracks: `white-circle`, `modal`, `openrouter`, `firecrawl`, `baseten`, `nebius`, `lovable`
- [Interactive writeup](https://krymzonn-tersheet.static.hf.space/) · [Filaments demo](https://tersheet-filaments.lovable.app/) ([source](https://github.com/krymzonn/tersheet-filament-hub)) · [Model](https://huggingface.co/krymzonn/inkling2-tersheet-cohort3) · [Dataset](https://huggingface.co/datasets/krymzonn/inkling2-tersheet-cohort3-data)

## What changed and why

Tersheet turns a Wikipedia article into an editable Kospec outline and a Typst draft for a one-page classroom handout. The renderer draws optional charts and compiles a PDF for review. We [extended Mini’s core from three passes to five](broadsheet/METHODS.md), training routers and attention adapters in Halo with frozen experts. After 538 supervised examples, we used [90 preference pairs and 241 replay rows](broadsheet/generation/README.md) to target errors such as misplaced figures and dropped qualifiers.

## Result

**Stock Mini → ters-5Pd2 (+DPO): 0 → 22.33/48 Gold pages per run** (three-seed mean). Gold means every layout check passed. With three tries, **38/48 articles** earned Gold at least once, up from zero. All 38 had an [illustrated Gold page](broadsheet/artifacts/eval_48_figures.csv).

| [Seed](broadsheet/artifacts/historical_seeds.csv) | Gold /48 | Silver+ /48 | Bronze+ /48 | Retention /200 | WC Sheet /100 |
|---|---:|---:|---:|---:|---:|
| 17 | 0 → 21 | 9 → 27 | 9 → 32 | 168 → 149 | 9.17 → 51.72 |
| 42 | 0 → 23 | 7 → 30 | 7 → 33 | 170 → 148 | 7.03 → 55.89 |
| 73 | 0 → 23 | 8 → 27 | 8 → 32 | 167 → 148 | 8.18 → 53.02 |
| **Mean** | **0 → 22.33** | **8 → 28** | **8 → 32.33** | **168.33 → 148.33** | **8.13 → 53.54** |

We sealed [Eval-48](broadsheet/artifacts/historical_sheets.csv) before training: 24 short and 24 long articles. Same items, separate jobs; seed 42 informed selection. Sheets/retention: temperature 0.7, batches 8/32, output caps 3,072/1,024 tokens.

Bronze+ counts portrait A4 PDFs, including spills. Silver+ requires one warning-free page. Failures count. Sheet adds saved White Circle (WC) audits to layout points. Only **36/67** tuned Gold drafts had no flags. The writeup’s [Print Fit](broadsheet/METHODS.md#print-fit) is a retrospective preference for fuller, illustrated pages. It does not change these grades.

**[Showcase-16](broadsheet/artifacts/showcase_16_comparison.csv)** (curated after training): **37 illustrated PDFs in 48 tuned attempts**, three plots beyond page one. Check figures against the source: an unflagged Gold page (*Bicycle*, seed 17) plotted “exceeding 500 million” as 500 million.

**Inside the model.** [Filaments](https://tersheet-filaments.lovable.app/) replays H200 measurements from four checkpoints reading the same *Espresso* draft. Follow the finalist’s prediction of “65” through three middle visits at layer 17: all eight expert picks change, then all eight stay.

**Limits.** Mean passes /50: **tools 45.0 → 28.33**, knowledge 44.0 → 43.67, math 35.67 → 33.67, IFEval 43.67 → 42.67. Generating both suites took 42m22s → 1h43m40s per seed on average, excluding setup and grading.

## How to reproduce

From the repo root, one H200, `halo:hopper-1.3.0`, [recipe](broadsheet/configs/cohort3_recipe.toml) seed 42, 12,288-token cap. [Stage inputs](broadsheet/COHORT3.md) at `/data` and writable scratch at `/store`.

```bash
python -m competition.broadsheet.scripts.run_cohort3_reproduce \
  --recipe competition/broadsheet/configs/cohort3_recipe.toml \
  --data-dir /data --cache-dir /store/hub --out-dir /store/retrain
```

[Prepare the renderer](broadsheet/RENDERER.md), then run [finetune.eval_command](submission.yaml) per model and seed with a new output path. Omit `--skip-stock --adapter /data/adapter` for Stock Mini.

**[Brev](broadsheet/artifacts/brev_rehearsal.json)** paired Stock and the released adapter only at seed 73. A separate warm-cache retrain (`--no-fetch`) took **132.34 minutes** excluding setup, export and evaluation. Host permissions blocked export; the rebuilt adapter was never scored. The rehearsal and an aborted attempt used $43.53 of the $100.00 grant, before two routing replays.

## What it builds on

[White Circle Halo](https://github.com/whitecircle/halo/tree/b33183caa566f75af85d7d9d71b53f28ac91bd47) · [Thinking Machines Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [LoRA](https://arxiv.org/abs/2106.09685) · [DPO](https://arxiv.org/abs/2305.18290) · [English Wikipedia contributors](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) · [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) · [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Typst 0.15.1](https://github.com/typst/typst/releases/tag/v0.15.1) · [justif 0.10.0](https://github.com/lyallcooper/justif)

## Acknowledgment

- Rules read and accepted by: @krymzonn, 2026-12-02
