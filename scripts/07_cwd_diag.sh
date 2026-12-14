#!/usr/bin/env bash
# CWD の発散の原因を調べる。(c) CWD の 199 エポック目のチェックポイントから、診断の記録つきの学習クラスで 250 エポックまで再開する。
#   $1 = 名前 (結果のフォルダの接尾辞)。KD_AMP (fp16 / bf16 / fp32)、KD_WD (重み減衰) などは環境変数で渡す
#   例: KD_AMP=fp16 bash scripts/07_cwd_diag.sh fp16
set -uo pipefail
NAME=${1:?name}
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
S="$ENV_DIR/Scripts"
export nnUNet_raw="D:/data/nnunet/raw" nnUNet_preprocessed="D:/data/nnunet/preprocessed"
export nnUNet_results="D:/data/nnunet/results_cwd_diag_${NAME}"
export nnUNet_n_proc_DA=${N_PROC_DA:-8} KD_MODE=cwd KD_EPOCHS=250
export KD_TEACHER_DIR="D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres"
OUT="$nnUNet_results/Dataset001_BrainTumour/nnUNetTrainerKDDiag__nnUNetPlansSmall__3d_fullres/fold_0"
SRC="D:/data/nnunet/results_student_cwd/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0/checkpoint_best.pth"
mkdir -p "$OUT"
[ -f "$OUT/checkpoint_latest.pth" ] || cp "$SRC" "$OUT/checkpoint_latest.pth"
"$S/nnUNetv2_train.exe" 1 3d_fullres 0 -tr nnUNetTrainerKDDiag -p nnUNetPlansSmall --c
