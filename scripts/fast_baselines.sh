#!/bin/zsh
# Fast-tier baselines on every test set: rules, Splink (identity sets only) and untrained Qwen3.5-2B, 300 sampled questions
# each, same sample for every chooser. Reports go to reports/fast/. Usage: scripts/fast_baselines.sh [n]
set -u
cd "${0:A:h}/.."
n=${1:-300}
sets=(${(f)"$(.venv/bin/python -c "from matchev import public; print('\n'.join(k for k, s in sorted(public.REGISTRY.items()) if not s['training_admitted'] and k != 'deepmatcher-company'))")"})  # Company: page-length records, blocking too slow (plan, to-do 5)
run() { .venv/bin/python -m matchev.fast eval --n $n "$@" 2>&1 | grep -v "PyTorch was not found\|Fetching" | tail -1 }
for chooser in rules splink qwen; do
  [[ $chooser != splink ]] && run --kind settlement --chooser $chooser
  run --kind identity --real-names --size 300 --cases 3 --chooser $chooser
  for s in $sets; do run --dataset $s --chooser $chooser; done
done
