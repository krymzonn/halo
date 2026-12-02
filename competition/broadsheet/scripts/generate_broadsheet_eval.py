#!/usr/bin/env python3
"""Generate the keyless broadsheet judge partition from local inputs."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    from dataset_pipeline.fresh import DEFAULT_COUNT, generate
else:
    from .dataset_pipeline.fresh import DEFAULT_COUNT, generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Judge intake: UTF-8 JSONL objects with source and provenance, plus optional mode
(handbook by default), domain, shape, quantitative, page_demand and format.
Without a quantitative tag, a standalone numeric literal is used as a cue.
Provenance must declare a redistribution-cleared license (SPDX preferred) or
owned text (owned: true or kind: judge-authored). Include canonical work or
guide lineage when known. The source size guard is 5,600 UTF-8 bytes.

Up to floor(count/2) accepted judge excerpts are used; synthetic programs fill
the rest. Omit --sources for all-synthetic output. --train-index must cover
training (inputs and outputs), dev, and held-out families and text.

Replay with the same nonce, count, source/index bytes, and code. The manifest
at <out>.manifest.json records hashes, actual mix and individual rejections.
If the finite catalog is exhausted, the command writes a failure manifest,
leaves the JSONL untouched and exits nonzero.
""",
    )
    parser.add_argument("--seed", required=True, help="opaque judge nonce")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="accepted item count (default: %(default)s)")
    parser.add_argument("--train-index", type=Path, required=True, help="frozen overlap index JSON")
    parser.add_argument("--sources", type=Path, help="optional local judge sources JSONL")
    parser.add_argument("--out", required=True, type=Path, help="destination for canonical evaluation items JSONL")
    args = parser.parse_args(argv)
    try:
        manifest = generate(
            seed=args.seed, count=args.count, out=args.out, train_index=args.train_index, sources=args.sources
        )
    except (OSError, ValueError) as error:
        print(f"fresh generation failed: {error}", file=sys.stderr)
        return 1
    mix = manifest["mix"]
    if manifest["status"] != "complete":
        print(
            f"fresh generation exhausted candidates at {manifest['accepted_count']}/{args.count} items; "
            f"see {args.out}.manifest.json",
            file=sys.stderr,
        )
        return 1
    rejected = sum(manifest["rejection_counts"].values())
    print(f"{args.out}: {manifest['accepted_count']} items "
          f"({mix['synthetic']} synthetic, {mix['judge']} judge); {rejected} rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
