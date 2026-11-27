#!/bin/zsh
# Code + data bundle for a GPU pod: src/, pyproject.toml, cloud/, the training questions and the exported test questions.
# The data holds WDC and DeepMatcher text (no stated licence): it goes only to the rented pod and is deleted with it.
# Usage: cloud/make_bundle.sh [out.tgz]   (default /tmp/matchev-bundle.tgz)
set -eu
cd "${0:A:h}/.."
out=${1:-/tmp/matchev-bundle.tgz}; DATA=${DATA:-data/fast/train.jsonl.gz}   # the one training file pod_run trains on
[ -f $DATA ] && [ -f data/fast/eval.jsonl.gz ] || { echo "run: python -m matchev.fast train-data && python -m matchev.fast export-eval"; exit 1; }
git rev-parse --short HEAD > cloud/COMMIT
[ -z "$(git status --porcelain --untracked-files=no -- . ':!reports')" ] || echo "$(cat cloud/COMMIT)-dirty" > cloud/COMMIT
COPYFILE_DISABLE=1 tar czf "$out" src pyproject.toml cloud $DATA data/fast/eval.jsonl.gz
rm cloud/COMMIT
shasum -a 256 "$out"; ls -la "$out"
