# Inkling-2-Mini Broadsheet experiments

These development runs used external v1 inputs, including a retired retention
proxy. See [Cohort 3](COHORT3.md) for the submitted recipe and evaluation.

## Three-epoch supervised reference (`E_blap`)

On the Dec 3 development run the adapter passed the Broadsheet grader on 17 of 24 sheets; stock Mini passed on none. Mean deterministic score (rejections count as zero) was 0.4685 versus 0.0000. On the 100-item general retention check the adapter passed 62 and stock Mini passed 53. These are historical development measurements from one training seed and greedy evaluation (seed 17, 3,072-token generation cap). They have not been remeasured on the merged Halo base and are not final held-out results.

The [architecture recipe](../configs/inkling2-E_blap.yaml) trains the gates and rank-16 attention LoRA, with separate attention adapters for each core visit. BLAP adds a low-rank update to router logits: the down projection is shared across visits and the up projection is pass-specific. Ranks are 8 at layers 6–13 and 16 at layers 14–17. Experts stay frozen. The checked-in YAML defaults to the 20-step pilot. For the three-epoch run the worker overrides both learning rates, the schedule and the step limit.

The historical worker used `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H200, a read-only `/sealed` mount of the private v1 dataset at `7b3246af0a664875d3d31f0cb4f6da5e3252d17e`, writable storage at `/store`, and separate local scratch. This reconstructs the invocation from the recorded settings:

```sh
PYTHONPATH="$PWD" python competition/broadsheet/scripts/run_hf_job.py sft \
  --run sft3e-lr3e5-20261203 --arm E_blap \
  --sealed-dir /sealed --store-dir /store --work-dir /tmp/inkling \
  --epochs 3 --max-steps -1 --seed 42 \
  --lr 3e-5 --lr-scheduler cosine --warmup-ratio 0.05
```

Use a fresh output store. Add `--dry-run` to inspect the resolved recipe before training. The worker checks the input file hashes and pins Mini to `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. It stages 377 rows including 48 rehearsal rows. The length audit found 314 fit the 6,144-token packed training limit: 266 sheets and all 48 rehearsal rows. The training ledger records 102 updates over three epochs. The original resolved training config and trainer state were not available for comparison with this reconstruction.

## Preference training on the supervised adapter

The first DPO round used 97 chosen/rejected pairs and the frozen `E_blap` parent to compute reference log probabilities. On the same development evaluation, mean score moved from 0.4685 to 0.4697 with the same 17 passes; general retention fell from 62 to 60. The small difference does not settle the choice of checkpoint. The original input-length setting still needs verification before this round has a reproducible recipe.

## Auditing expanded SFT data

With a local copy of the frozen v1 dataset, the v2 expansion, and the pinned Mini tokenizer in the Hugging Face cache, replay the audit without a provider call:

```sh
python competition/broadsheet/scripts/verify_v2_dataset.py "$V2_DIR" \
  --sealed-dir "$V1_DIR" --hf-cache-dir "$HF_HUB_CACHE" \
  --expect-sheets 273 --expect-rehearsal 51
```

The audit checks the v1 file hashes, compares source families and text for overlap, regrades new sheets and renders the training messages to measure token counts. It verifies the recorded policy verdicts without requesting new ones.

## One-page Tersheet assessment

The [v0.3.5 generation prompt](prompts/tersheet/v0.3.5.kos) asks for an outline and a printable Typst sheet. The [template](scripts/tersheet/tersheet.typ) enforces the one-page contract in strict mode. Assessment mode renders spill pages so lost content can be measured. These are separate checks; rendering in assessment mode does not imply a strict pass.

```sh
python competition/broadsheet/scripts/assess_tersheet.py completion.txt \
  --strict-check --out-dir /tmp/tersheet-report
```

Supply a fenced completion or a predictions JSONL with `id` and `completion`. The output directory must be new. The report counts actual PDF pages, measures occupied height in both columns including figure ink, and reports overflow and masthead wrapping. Layout does not measure factual support. This local CLI uses the [bounded Broadsheet worker](scripts/broadsheet/README.md), NumPy, Typst 0.15.x, and Poppler including `pdftoppm`; bar and timeline labels need IBM Plex Sans Regular.
