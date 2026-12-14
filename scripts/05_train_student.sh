#!/usr/bin/env bash
# 生徒 (チャネル 1/4, nnUNetPlansSmall) を蒸留の方式 $1 (none / kd / cwd / kd_fitnet) で学習する。分割 0、250 エポック
set -uo pipefail
MODE=${1:?mode}
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
S="$ENV_DIR/Scripts"
export nnUNet_raw="D:/data/nnunet/raw" nnUNet_preprocessed="D:/data/nnunet/preprocessed"
export nnUNet_results="D:/data/nnunet/results_student_${MODE}"
export nnUNet_n_proc_DA=${N_PROC_DA:-8} KD_MODE=$MODE KD_EPOCHS=${KD_EPOCHS:-250}
export KD_TEACHER_DIR="D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres"
"$S/nnUNetv2_train.exe" 1 3d_fullres 0 -tr nnUNetTrainerKD -p nnUNetPlansSmall --npz
