"""Stage the pinned Broadsheet SFT train and dev files for the six Inkling recipes."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download

DATASET = "krymzonn/inkling2-broadsheet-v1"
REVISION = "7b3246af0a664875d3d31f0cb4f6da5e3252d17e"
OUTPUT = Path("/scratch/data") / DATASET / "sealed-v1-sft"
DIGESTS = {
    "sft_halo_messages.jsonl": "7dd4f68c42fc8a5e0a19609628f191a896c19d64362a1fa5da6e1a25d9acf21e",
    "dev_halo_messages.jsonl": "c18eb4ad6728fdb1ad0f41f1f972dfd73c3ffaaf17a3835b3401cd5dc84232f1",
    "sft_general_rehearsal.jsonl": "3fb2879b28feea83cd2d28ccecc83dc7a8b959f925ba56da528c52447d049eb8",
}


def read_rows(filename, source):
    if source is None:
        path = Path(hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION))
    else:
        path = source / filename
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[filename]:
        raise ValueError(f"{path} does not match {DATASET}@{REVISION}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def build_splits(train, dev, rehearsal):
    tools = {row["id"]: row["tools"] for row in rehearsal}
    splits = DatasetDict()
    seen = set()
    for name, rows in (("train", train), ("test", dev)):
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate Broadsheet ID within or across train/dev")
        if name == "train" and tools.keys() - set(ids):
            raise ValueError("Rehearsal declarations must belong to training rows")
        seen.update(ids)
        splits[name] = Dataset.from_dict(
            {
                "id": ids,
                "messages": [json.dumps(row["messages"], ensure_ascii=False) for row in rows],
                "tools": [json.dumps(tools.get(key, []), ensure_ascii=False) for key in ids],
                "reasoning_effort": ["none"] * len(ids),
            }
        )
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Verified local JSONL directory instead of the pinned Hub snapshot"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    splits = build_splits(
        read_rows("sft_halo_messages.jsonl", args.source),
        read_rows("dev_halo_messages.jsonl", args.source),
        read_rows("sft_general_rehearsal.jsonl", args.source),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "dataset"
        splits.save_to_disk(str(staged))
        staged.rename(args.output)


if __name__ == "__main__":
    main()
