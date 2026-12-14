#!/usr/bin/env bash
# 生徒 LLM: 学習前の評価 → LoRA で系列レベルの蒸留 → 学習後の評価 (TinySwallow-1.5B と Sarashina2.2-3B)
set -uo pipefail
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
P="$ENV_DIR/python.exe"
SRC="$(cd "$(dirname "$0")/.." && pwd)/src/findings"
D=D:/data/brain_tumor_report
mkdir -p /d/data/brain_tumor_report/llm
for M in TinySwallow-1.5B-Instruct sarashina2.2-3b-instruct-v0.1; do
  if [ ! -s /d/data/brain_tumor_report/llm/${M}_zeroshot_val.jsonl ]; then
    echo "=== $M zero-shot $(date)"
    $P -I $SRC/student_llm.py eval D:/data/hf/$M none $D/facts/facts_val.jsonl $D/llm/${M}_zeroshot_val.jsonl
  fi
  echo "=== $M train $(date)"
  $P -I $SRC/student_llm.py train D:/data/hf/$M $D/llm/${M}_lora $D/teacher_train_checked.jsonl
  tail -2 $D/llm/${M}_lora/train_log.txt
  echo "=== $M distilled eval $(date)"
  $P -I $SRC/student_llm.py eval D:/data/hf/$M $D/llm/${M}_lora $D/facts/facts_val.jsonl $D/llm/${M}_lora_val.jsonl
done
echo "=== DONE $(date)"
