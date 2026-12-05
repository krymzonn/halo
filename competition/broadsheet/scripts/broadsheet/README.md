# Broadsheet grader v1

```sh
python3 competition/broadsheet/scripts/grade_broadsheet.py --item item.json --completion response.txt --json
python3 competition/broadsheet/scripts/grade_broadsheet.py --suite competition/broadsheet/tests/fixtures/broadsheet/manifest.json
```

* Item: `{"source":"…","mode":"handbook"}`; `mode` may be `briefing`. Response: four-backtick `kos` fence, then three-backtick `typst` body fence; see the [thermal response fixture](../../tests/fixtures/broadsheet/thermal.response.txt).
* Scoring stdout: `D/F/X/S/L`, gate reason, caps, warnings, raw/effective page measurements, evidence diagnostics, and replay digests. Candidate rejection scores `0` (CLI status `0`); invalid item/toolchain exits `2`; failed fixture assertions exit `1`. Timing lives only in the suite report.
* Runtime: non-root user on Linux x86-64/aarch64 with Landlock ABI ≥3 and seccomp, Python ≥3.10 + Pillow, Typst `0.15.1`, and Poppler `pdfinfo`, `pdftotext`, `pdftohtml` on `PATH`. One serial worker; use distinct processes for parallel scoring, not threads.
  * Local fonts discovered under `fonts/` beside this README, per-user font roots, and `/usr/{local/,}share/fonts`; `--font-path DIR` (repeatable) overrides discovery. Typst-embedded Libertinus Serif is supported; provide IBM Plex Sans (incl. Condensed faces) and Mono. GoMono Nerd Font Mono optional; preamble falls back to IBM Plex Mono. No ambient system-font search in the renderer.
  * v0.5.3 preamble copied byte-for-byte from the skill (SHA-256 checked at startup); only the title and fixed brand setting substituted. Plot data → escaped SVG using bounded primitives, never candidate SVG or executable plot code. The worker has read-only tool/font paths, disposable scratch, no sockets, no credentials, and resource/time limits. No sandbox opt-out.
  * Text and geometry come from the PDF. Pillow reads Typst-native 150 PPI PNGs from the **same pinned inputs**; PDF/PNG page count and A4 dimensions must agree. No extra PDF rasterizer dependency. Replay claims apply to the reported toolchain/font profile; save the `toolchain` object and pass it via `--toolchain-lock profile.json` to enforce it. Judge-image bundle and portability test remain release work.
* Evidence checks are deliberately conservative, lexical proxies: typed quantities, nearby fields/scope, literal equation normalization, grounded visual roles, and one-to-one visible text mapping. Not a semantic entailment or general mathematical equivalence checker. Use blinded review before freezing a judge dataset.
* White Circle policy draft: [`configs/whitecircle_policies.json`](../../configs/whitecircle_policies.json); six policies, locally schema-checked. The deterministic grader makes no API calls.
* Suite default: two fresh-scratch replays per candidate; compare complete results, including PDF and score digests. Reports nearest-rank p95 and median p50 for CPU (Python + child tools) and elapsed time, separately for all candidates and those reaching PDF extraction. One-time worker/font preflight excluded.
