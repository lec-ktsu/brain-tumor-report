#!/usr/bin/env bash
# MSD Task01 を nnU-Net v2 の形式に変換し、領域 (WT/TC/ET) で学習する設定にして前処理する
set -euo pipefail
ENV_DIR="${MEDIMG_ENV:-$HOME/.conda/envs/medimg}"   # conda の medimg 環境の場所 (環境変数 MEDIMG_ENV で変えられる)
S="$ENV_DIR/Scripts"
P="$ENV_DIR/python.exe"
export nnUNet_raw="D:/data/nnunet/raw"
export nnUNet_preprocessed="D:/data/nnunet/preprocessed"
export nnUNet_results="D:/data/nnunet/results"
mkdir -p /d/data/nnunet/raw /d/data/nnunet/preprocessed /d/data/nnunet/results

# 1. MSD 形式 → nnU-Net 形式 (Dataset001_BrainTumour、4 チャネルを _0000〜_0003 に分割)
if [ ! -d /d/data/nnunet/raw/Dataset001_BrainTumour ]; then
  "$S/nnUNetv2_convert_MSD_dataset.exe" -i "D:/data/msd/Task01_BrainTumour" -overwrite_id 1 -np 16
fi

# 2. ラベルを領域に書き換える: WT = {1,2,3}, TC = {2,3}, ET = {3}。sigmoid で 3 領域を出力する学習になる
"$P" -I - <<'PY'
import json
p = "D:/data/nnunet/raw/Dataset001_BrainTumour/dataset.json"
d = json.load(open(p))
d["labels"] = {"background": 0, "whole_tumor": [1, 2, 3], "tumor_core": [2, 3], "enhancing_tumor": 3}
d["regions_class_order"] = [1, 2, 3]
json.dump(d, open(p, "w"), indent=2)
print(json.dumps({k: v for k, v in d.items() if k != "training"}, ensure_ascii=False))
PY

# 3. 計画と前処理 (元の構成と ResEnc M の 2 通り)
"$S/nnUNetv2_plan_and_preprocess.exe" -d 1 -c 3d_fullres --verify_dataset_integrity -np 12
"$S/nnUNetv2_plan_experiment.exe" -d 1 -pl nnUNetPlannerResEncM
"$S/nnUNetv2_preprocess.exe" -d 1 -plans_name nnUNetResEncUNetMPlans -c 3d_fullres -np 12
echo "DONE"
