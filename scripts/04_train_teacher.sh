#!/usr/bin/env bash
# 教師: nnU-Net 元の構成 (3d_fullres, region-based), 1000 エポック, 分割 0
set -uo pipefail
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
S="$ENV_DIR/Scripts"
export nnUNet_raw="D:/data/nnunet/raw" nnUNet_preprocessed="D:/data/nnunet/preprocessed" nnUNet_results="D:/data/nnunet/results"
export nnUNet_n_proc_DA=12 TEACHER_EPOCHS=1000
"$S/nnUNetv2_train.exe" 1 3d_fullres 0 -tr nnUNetTrainer_Teacher -p nnUNetPlans --npz
