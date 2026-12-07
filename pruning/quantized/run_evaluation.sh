#!/bin/bash
# Waits for QAT to finish, then the 4 validation sessions (CPU) and their test twins (GPU accuracy, CPU efficiency
# copied from validation). Sessions: evaluation/test_protocol.md, addendum "pruning x quantization".
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
until grep -q "^EXIT" pruning/quantized/results/quantize_qat.log; do sleep 30; done
grep -q "^EXIT 0" pruning/quantized/results/quantize_qat.log || { echo "QAT failed"; exit 1; }
declare -A RUNS=([unstructured]="sparse30 sparse50 sparse70 sparse90" [filter]="pruned10 pruned20 pruned30 pruned40"
                 [blocks]="blocks1 blocks2 blocks3 blocks4 blocks5" [branches]="branches5 branches6 branches7 branches8")
for s in unstructured filter blocks branches; do
  models="fp32 ptq_static"
  for r in ${RUNS[$s]}; do models="$models ${r}_seed42_wo ${r}_seed42_ptq ${r}_seed42_qat"; done
  dir=pruning/quantized/results/evaluation_$s
  echo "$(date -u +%H:%M) validation $s: $models"
  CUDA_VISIBLE_DEVICES="" $PY evaluation/evaluate.py --results-dir $dir --models $models > $dir.log 2>&1 \
    || { echo "FAIL validation $s"; exit 1; }
  echo "$(date -u +%H:%M) test $s"
  $PY evaluation/evaluate.py --split test --device cuda --efficiency-from $dir --results-dir ${dir}_test \
    --models $models > ${dir}_test.log 2>&1 || { echo "FAIL test $s"; exit 1; }
done
echo "$(date -u +%H:%M) ALL DONE"
