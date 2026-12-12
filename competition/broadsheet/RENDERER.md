# Cohort-3 renderer

Run from the submission checkout root in **Halo 1.3.0**, Linux x86_64
(`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for H200). The bootstrap uses
Python 3.12, Pillow 13.0.0 and NumPy 2.4.6 from [the image lock](../../uv.lock),
the system CA certificates and `libzstd.so.1`. It needs no model, GPU, token,
package installation or system writes.

## Prepare once

Use a writable `/data` mount with execution enabled and 1 GiB free. The dataset
and adapter can already be there. The bootstrap requires three new paths:
`/data/renderer`, `/data/fonts` and `/data/DejaVuSansMono.ttf`. Keep `/data`
traversable by UID 65534. Use `--allow-root` only inside an isolated container.

```bash
export PATH="/data/renderer/bin:$PATH"
python -m competition.broadsheet.scripts.prepare_cohort3_renderer \
  --data-dir /data --allow-root --out-dir /store/renderer-sample
```

This downloads 262,350,341 bytes by anonymous HTTPS, checks each archive
before decoding it, and writes only the selected files. All 188 installed
files have individual SHA-256 pins in [renderer_lock.json](configs/renderer_lock.json).
The 41 Typst fonts go in `fonts/`. Pillow's separate DejaVu face must stay
outside that directory: the scorer hashes the entire override pack.

## Check offline, then evaluate

Mount the prepared `/data` read-only. In each new shell:

```bash
export PATH="/data/renderer/bin:$PATH"
python -m competition.broadsheet.scripts.prepare_cohort3_renderer \
  --data-dir /data --allow-root --check
```

Both commands run the [scorer's probe](scripts/score_cohort3_sheets.py)
and grade a [saved timeline](configs/renderer_sample.jsonl). Success requires
`valid = strict = clean = total = 1`, portrait A4 in both modes, no warnings
or findings, layout extraction, a raster and byte-matching SVG and PDFs.
With `--out-dir`, inspect `001/figure.svg`, `001/strict.pdf`, `001/sheet.pdf`,
`001/page-1.png` and `001/report.json` in that new directory. The JSON receipt
reports the elapsed time, child UID, Landlock ABI and renderer lock hash.
Continue with [the evaluation commands](COHORT3.md#finetuneeval_command)
in the same shell. The training command needs no renderer.

## Why the private loader

The exact Typst 0.15.1 (`9dfd3a08`) executable is Arch's `1:0.15.1-2`
build. It requires `GLIBC_2.43`; Ubuntu 24.04 has glibc 2.39. The upstream
musl build has different bytes. The [renderer](scripts/renderer_runtime.py)
checks the four programs on `PATH` and passes their original files to a
private Debian loader with a process-local library search path. The existing
worker applies its resource limits, network filter and available Landlock
rules. The loader gets execute permission and only the pinned library files
are added for reading. The image's libraries and Python process keep their
own loader. To query the binary directly on Ubuntu, use:

```bash
/data/renderer/lib/ld-linux-x86-64.so.2 --inhibit-cache \
  --library-path /data/renderer/lib /data/renderer/bin/typst --version
```

## Sources and terms

The lock maps each file to its exact public package or release URL and
archive member. Notices are installed under `/data/renderer/notices/`.

| Input | Source and terms |
|---|---|
| Typst | [Arch archive](https://archive.archlinux.org/packages/t/typst/), [Typst v0.15.1](https://github.com/typst/typst/tree/v0.15.1). Apache-2.0 plus `typst-NOTICE` for bundled components. |
| IBM Plex Sans, Sans Condensed and Mono | [Arch `ttf-ibm-plex`](https://archive.archlinux.org/packages/t/ttf-ibm-plex/) 6.4.0-2. IBM, SIL OFL 1.1. |
| Iosevka Slab Regular | [Renzhi Li, 34.9.2](https://github.com/be5invis/Iosevka/releases/tag/v34.9.2), hinted TTF release. SIL OFL 1.1. |
| GoMono Nerd Font Mono | [Arch `ttf-go-nerd`](https://archive.archlinux.org/packages/t/ttf-go-nerd/) 3.5.1-2. Bigelow & Holmes' Go font terms, Nerd Fonts' license and [glyph audit](https://github.com/ryanoasis/nerd-fonts/blob/v3.5.1/license-audit.md). |
| DejaVu Sans Mono | [Arch `ttf-dejavu`](https://archive.archlinux.org/packages/t/ttf-dejavu/) 2.37+18+g9b5d1b2f-8. Bitstream Vera terms and public-domain DejaVu changes; see the package notice. |
| `pdfinfo`, `pdftoppm`, `pdftohtml` and shared libraries | [Debian snapshot](https://snapshot.debian.org/archive/debian/20261210T000000Z/), amd64 trixie Poppler 25.03.0-5+deb13u4 and dependencies, sid libc6 2.43-9. Package copyright files and referenced common licenses accompany them. `gcc-14-base` supplies the notice for libgcc and libstdc++. |

The fork distributes the fetcher and hashes. It does not redistribute the
binary pack. The Nerd Fonts audit lists Font Logos as unlicensed; review icon
rights before mirroring patched fonts. Redistribution of the Debian binaries
would also require meeting their individual terms, including applicable
corresponding-source obligations. No binary mirror is needed here.

**Fixture attribution.** English Wikipedia contributors,
[X'Trapolis 100](https://en.wikipedia.org/w/index.php?title=X%27Trapolis_100&action=history)
(page 7003598), [20231101.en snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa).
The sample is a machine-generated summary, timeline and Typst adaptation
from `v5_dpo_ep2`, seed 42, `wp-x-trapolis-100`, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
It tests rendering, not factual accuracy.
