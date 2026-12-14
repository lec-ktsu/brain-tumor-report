#!/usr/bin/env bash
# RTX 5090 での nnU-Net の 1 エポックの時間を測る (付属の 5 エポックのベンチマーク用 trainer)
set -uo pipefail
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
S="$ENV_DIR/Scripts"
export nnUNet_raw="D:/data/nnunet/raw" nnUNet_preprocessed="D:/data/nnunet/preprocessed" nnUNet_results="D:/data/nnunet/results_benchmark"
export nnUNet_n_proc_DA=16
mkdir -p /d/data/nnunet/results_benchmark
echo "=== 元の構成 $(date)"
"$S/nnUNetv2_train.exe" 1 3d_fullres 0 -tr nnUNetTrainerBenchmark_5epochs
echo "=== ResEnc M $(date)"
"$S/nnUNetv2_train.exe" 1 3d_fullres 0 -tr nnUNetTrainerBenchmark_5epochs -p nnUNetResEncUNetMPlans
echo "=== DONE $(date)"
