#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077

usage() {
  echo "Usage: ${0##*/} [--dry-run] NAME FLAVOR TIMEOUT COMMAND [ARG ...]"
}

dry_run=false
case "${1:-}" in
  --dry-run) dry_run=true; shift ;;
  --help|-h) usage; exit 0 ;;
esac
if (( $# < 4 )) || [[ $1 == -* ]]; then
  usage >&2
  exit 2
fi
name=$1 flavor=$2 timeout=$3
shift 3

ns=krymzonn
bucket="$ns/inkling2-broadsheet-runs"
data_sha=7b3246af0a664875d3d31f0cb4f6da5e3252d17e
model_sha=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
image=public.ecr.aws/whitecircle/halo:hopper-1.3.0

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd -- "$(git rev-parse --show-toplevel)"
origin=$(git remote get-url origin)
case "${origin%.git}" in
  https://github.com/krymzonn/halo-private|git@github.com:krymzonn/halo-private|ssh://git@github.com/krymzonn/halo-private) ;;
  *) echo 'Expected origin to point to krymzonn/halo-private.' >&2; exit 1 ;;
esac
code_sha=$(git rev-parse --verify 'HEAD^{commit}')
remote_work=$(gh api "repos/$ns/halo-private/branches/work" --jq .commit.sha)
if [[ $remote_work != "$code_sha" ]]; then
  echo 'HEAD differs from the pushed origin/work; refusing to package it.' >&2
  exit 1
fi

archive() {
  git archive --format=tar.gz "$code_sha"
}

if "$dry_run"; then
  archive_sha=$(archive | sha256sum)
  archive_sha=${archive_sha%% *}
  job_flags=(--dry-run)
else
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  archive > "$tmp/src.tgz"
  archive_sha=$(sha256sum < "$tmp/src.tgz")
  archive_sha=${archive_sha%% *}
  mv -- "$tmp/src.tgz" "$tmp/$archive_sha.tgz"

  hf buckets create "$bucket" --private --exist-ok >&2
  if ! hf buckets info "$bucket" --json | jq -e '.private == true' >/dev/null; then
    echo "Cannot verify that $bucket is private; refusing to upload or submit." >&2
    exit 1
  fi
  hf buckets sync "$tmp" "hf://buckets/$bucket/code/$code_sha" --ignore-existing >&2
  job_flags=(--detach --quiet)
fi

# The worker's shell expands this block after the bucket is mounted.
# shellcheck disable=SC2016
boot='
  umask 077
  mkdir -p /tmp/inkling/{src,tmp,hf}
  df -h /tmp/inkling /store
  cp "/store/code/$CODE_SHA/$ARCHIVE_SHA.tgz" /tmp/inkling/src.tgz
  cd /tmp/inkling
  printf "%s  src.tgz\n" "$ARCHIVE_SHA" | sha256sum -c -
  tar -xzf src.tgz -C src
  cd src
  export PYTHONPATH="$PWD" HF_HOME=/tmp/inkling/hf
  export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
  export HF_DATASETS_CACHE="$HF_HOME/datasets" TMPDIR=/tmp/inkling/tmp
  export HALO_DATA_ROOT=/tmp/inkling
  exec "$@"
'
hf jobs run "${job_flags[@]}" --namespace "$ns" --name "$name" \
  --flavor "$flavor" --timeout "$timeout" --attempts 1 \
  -e "CODE_SHA=$code_sha" -e "ARCHIVE_SHA=$archive_sha" -e "MODEL_SHA=$model_sha" \
  -e MODEL=thinkingmachines/Inkling-2-Mini -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "hf://datasets/$ns/inkling2-broadsheet-v1@$data_sha:/sealed:ro" \
  -v "hf://buckets/$bucket:/store:rw" \
  "$image" -- bash -euc "$boot" job-entry "$@"
