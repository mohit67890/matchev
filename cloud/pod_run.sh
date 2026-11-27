#!/usr/bin/env bash
# Matchev fast-tier fine-tune on a bootstrapped multi-GPU pod, in resumable stages (each skipped once its DONE marker exists):
#   smoke     : 10 steps on every GPU without gradient checkpointing (falls back to checkpointing on out-of-memory); the
#               steady-state examples/s gives the full run's hours, written to $O/estimate.txt
#   train     : LoRA r16/a32 from the base model, EPOCHS over DATA (default data/fast/train.jsonl.gz); best = dev accuracy; retries resume
#               from the last checkpoint and never skip data; MAX_HOURS stops it cleanly (cost cap)
#   calibrate : one temperature on the training file's calibration fold (never trained on)
#   eval      : tuned (then untrained, unless SKIP_BASE_EVAL=1) 4B on every exported test set (300 questions each),
#               EVAL_PER_GPU workers per GPU (default 2), each loading the model once (cloud/eval_many.py)
#   pack      : /workspace/matchev-results.tgz (reports, logs, best/ adapter without optimizer state)
# Env: TAG (report name prefix) GPUS DATA EPOCHS LR WARMUP TOKEN_BUDGET ACCUMULATE MAX_HOURS MAX_RETRIES SKIP_STAGES DEV_CASES DEV_EVERY CALIBRATE_N SKIP_BASE_EVAL EVAL_PER_GPU
set -uo pipefail
. /workspace/venv/bin/activate; cd /workspace/matchev
export HF_HOME=/root/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MATCHEV_COMMIT=$(cat cloud/COMMIT) HF_HUB_OFFLINE=1
M=$(cat /workspace/model_path); O=/workspace/out; TAG=${TAG:-qwen4b-ft}; GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
DATA=${DATA:-data/fast/train.jsonl.gz}; EPOCHS=${EPOCHS:-1}; LR=${LR:-1.5e-4}; WARMUP=${WARMUP:-50}; ACCUMULATE=${ACCUMULATE:-2}; MAX_HOURS=${MAX_HOURS:-6}; MAX_RETRIES=${MAX_RETRIES:-6}
skip(){ [[ " ${SKIP_STAGES:-} " == *" $1 "* ]] || [ -f $O/$1.DONE ]; }; log(){ echo "$(date -u +%H:%M:%S)Z $*"; }
cleanup(){ pkill -9 -f "matchev.train" 2>/dev/null; sleep 3
  for _ in $(seq 1 20); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; pkill -9 -f "venv/bin/python" 2>/dev/null; sleep 3; done; }
train_cmd(){ local out=$1; shift
  python -m torch.distributed.run --nproc_per_node=$GPUS -m matchev.train --model $M --data $DATA --output $out --epochs $EPOCHS --lr $LR \
    --warmup $WARMUP --accumulate $ACCUMULATE --token-budget $TOKEN_BUDGET --workers 6 $( [ "$CKPT" = 1 ] && echo --checkpointing ) "$@"; }

CKPT=$(cat $O/checkpointing 2>/dev/null || echo 0); TOKEN_BUDGET=${TOKEN_BUDGET:-$(cat $O/token_budget 2>/dev/null || echo 8000)}
if ! skip smoke; then log "stage smoke on $GPUS GPUs"
  for try in "0 8000" "1 16000" "1 8000"; do set -- $try; CKPT=$1; TOKEN_BUDGET=$2; cleanup; rm -rf $O/smoke
    train_cmd $O/smoke --max-steps 10 --dev-cases 64 --dev-every 1000 > $O/smoke.log 2>&1 && break
    grep -q "OutOfMemory\|out of memory" $O/smoke.log || { tail -n 20 $O/smoke.log; echo SMOKE_FAILED; exit 1; }
    log "out of memory at checkpointing=$CKPT budget=$TOKEN_BUDGET"; CKPT=; done
  [ -n "$CKPT" ] || { echo SMOKE_FAILED_MEMORY; exit 1; }
  echo $CKPT > $O/checkpointing; echo $TOKEN_BUDGET > $O/token_budget; grep "padding check" $O/smoke.log
  python - $O/smoke/log.jsonl $EPOCHS $DATA <<'PY' | tee $O/estimate.txt
import json,sys,gzip
rows=[json.loads(l) for l in open(sys.argv[1]) if '"loss"' in l]; eps=rows[-1]['examples_per_second']
n=sum(1 for _ in gzip.open(sys.argv[3]))*0.96*float(sys.argv[2])
print(f"examples/s {eps}; {n:.0f} examples -> {n/eps/3600:.2f} h of training")
PY
  touch $O/smoke.DONE; fi; echo "SMOKE_OK checkpointing=$CKPT budget=$TOKEN_BUDGET"

if ! skip train; then log "stage train"
  for attempt in $(seq 1 $MAX_RETRIES); do cleanup
    train_cmd $O/train --dev-cases ${DEV_CASES:-400} --dev-every ${DEV_EVERY:-500} --max-hours $MAX_HOURS >> $O/train.log 2>&1 && { touch $O/train.DONE; break; }
    echo "TRAIN_ATTEMPT_${attempt}_FAILED (resuming from the last checkpoint)"; tail -n 5 $O/train.log
    [ "$attempt" = "$MAX_RETRIES" ] && { echo TRAIN_FAILED; exit 1; }; sleep 5; done; fi; echo TRAIN_OK

A=$O/train/best
if ! skip calibrate; then log "stage calibrate"; cleanup
  CUDA_VISIBLE_DEVICES=0 python -m matchev.fast calibrate --adapter $A --train-file $DATA --model 4b --backend torch --rotations 1 --n ${CALIBRATE_N:-1000} > $O/calibrate.log 2>&1 || { tail -5 $O/calibrate.log; echo CALIBRATE_FAILED; exit 1; }
  tail -1 $O/calibrate.log; touch $O/calibrate.DONE; fi; echo CALIBRATE_OK

if ! skip eval; then log "stage eval"; cleanup
  sets=($(python -c "import gzip,json;print(' '.join(sorted({json.loads(l)['eval_set'] for l in gzip.open('data/fast/eval.jsonl.gz')})))"))
  # reports from an earlier run on this disk would be skipped by eval_many and packed as new: clear them once per run
  [ -f $O/eval.STARTED ] || { rm -f reports/fast/$TAG-*.json reports/fast/qwen4b-torch-*.json; touch $O/eval.STARTED; }
  W=$((GPUS*${EVAL_PER_GPU:-2})); runs=("$TAG $A"); [ "${SKIP_BASE_EVAL:-0}" = 1 ] || runs+=("qwen4b-torch -")
  for run in "${runs[@]}"; do set -- $run; tag=$1; ad=$( [ "$2" = - ] || echo "--adapter $2" )
    for w in $(seq 0 $((W-1))); do mine=(); for k in $(seq $w $W $((${#sets[@]}-1))); do mine+=(${sets[$k]}); done
      [ ${#mine[@]} = 0 ] || CUDA_VISIBLE_DEVICES=$((w%GPUS)) python cloud/eval_many.py --tag $tag $ad "${mine[@]}" > $O/eval-$tag-$w.log 2>&1 &
    done; wait; done
  jobs=$(( ${#runs[@]} * ${#sets[@]} )); n=0; for run in "${runs[@]}"; do n=$((n + $(ls reports/fast/${run%% *}-*.json 2>/dev/null | wc -l))); done
  grep -h "accuracy" $O/eval-*.log; echo "$n of $jobs reports"
  [ "$n" = $jobs ] || { echo EVAL_INCOMPLETE; exit 1; }; touch $O/eval.DONE; fi; echo EVAL_OK

log pack; cd /workspace && tar czf /workspace/matchev-results.tgz --exclude='trainer.pt' --exclude='smoke' out matchev/reports/fast/qwen4b-* && ls -la /workspace/matchev-results.tgz; echo ALL_DONE
