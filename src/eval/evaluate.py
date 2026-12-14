"""セグメンテーションの評価: 領域 (WT/TC/ET) とラベルごとの Dice、HD95

Dice は 2 つの規約で計算する (1.4 節):
  - BraTS の規約: 正解と予測の両方が空なら 1、片方だけ空なら 0
  - nnU-Net の規約: 両方が空なら NaN として平均から外す (nnunetv2/evaluation/evaluate_predictions.py と同じ)
HD95: 予測と正解の境界の間の距離の 95% 分位点 [mm]。両方向 (予測→正解、正解→予測) の 95% 点の大きい方をとる。
      両方が空なら 0、片方だけ空なら 373.13 (BraTS の評価で使われる最悪値, Isensee ら 2020, p.3)。

後処理 (3 章): --et_threshold T を与えると、予測の造影腫瘍 (ラベル 3) の総ボクセル数が T 未満のとき、
それを非造影腫瘍 (ラベル 2) に置き換える。MSD のラベル番号での「ET → NCR」(BraTS では 4 → 1) にあたる。

使い方: python evaluate.py <予測のフォルダ> <正解のフォルダ> <出力の json> [--et_threshold T]
"""
import argparse, glob, json, os
from multiprocessing import Pool

import numpy as np
import nibabel as nib
from scipy import ndimage

REGIONS = {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)}
LABELS = {"edema": (1,), "non_enhancing": (2,), "enhancing": (3,)}
HD_WORST = 373.13


def postprocess_et(pred, thr):
    if thr and 0 < (pred == 3).sum() < thr:
        pred = pred.copy()
        pred[pred == 3] = 2
    return pred


def dice(a, b):
    sa, sb = a.sum(), b.sum()
    if sa + sb == 0:
        return 1.0, np.nan
    d = 2.0 * (a & b).sum() / (sa + sb)
    return d, d


def hd95(a, b, spacing=(1, 1, 1)):
    if a.sum() == 0 and b.sum() == 0:
        return 0.0
    if a.sum() == 0 or b.sum() == 0:
        return HD_WORST
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]   # 予測の境界から正解の境界まで
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(max(np.percentile(da, 95), np.percentile(db, 95)))


def eval_case(args):
    pred_path, gt_path, thr = args
    pred = np.asarray(nib.load(pred_path).dataobj).astype(np.uint8)
    gt = np.asarray(nib.load(gt_path).dataobj).astype(np.uint8)
    pred = postprocess_et(pred, thr)
    out = {"case": os.path.basename(gt_path)[:-7]}
    for name, labs in {**REGIONS, **LABELS}.items():
        a, b = np.isin(pred, labs), np.isin(gt, labs)
        d_brats, d_nnunet = dice(a, b)
        out[f"{name}_dice_brats"] = d_brats
        out[f"{name}_dice_nnunet"] = d_nnunet
        if name in REGIONS:
            out[f"{name}_hd95"] = hd95(a, b)
        out[f"{name}_gt_empty"] = bool(b.sum() == 0)
        out[f"{name}_pred_empty"] = bool(a.sum() == 0)
    return out


def summarize(rows):
    s = {"n": len(rows)}
    for k in rows[0]:
        if k == "case" or k.endswith("_empty"):
            continue
        v = np.array([r[k] for r in rows], dtype=float)
        s[k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)), "n_valid": int(np.isfinite(v).sum())}
    for name in REGIONS:
        s[f"{name}_gt_empty_cases"] = [r["case"] for r in rows if r[f"{name}_gt_empty"]]
        s[f"{name}_false_positive_on_empty"] = [r["case"] for r in rows if r[f"{name}_gt_empty"] and not r[f"{name}_pred_empty"]]
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir"); ap.add_argument("gt_dir"); ap.add_argument("out_json")
    ap.add_argument("--et_threshold", type=int, default=0); ap.add_argument("--nproc", type=int, default=6)
    a = ap.parse_args()
    preds = sorted(glob.glob(os.path.join(a.pred_dir, "*.nii.gz")))
    jobs = [(p, os.path.join(a.gt_dir, os.path.basename(p)), a.et_threshold) for p in preds]
    with Pool(a.nproc) as pool:
        rows = pool.map(eval_case, jobs)
    res = {"summary": summarize(rows), "cases": rows, "et_threshold": a.et_threshold}
    json.dump(res, open(a.out_json, "w"), indent=1)
    s = res["summary"]
    print(json.dumps({k: round(s[f"{k}"]["mean"], 4) for k in
                      ["WT_dice_brats", "TC_dice_brats", "ET_dice_brats", "ET_dice_nnunet", "WT_hd95", "TC_hd95", "ET_hd95",
                       "edema_dice_nnunet", "non_enhancing_dice_nnunet", "enhancing_dice_nnunet"]}))
