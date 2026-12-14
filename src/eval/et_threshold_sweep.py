"""造影腫瘍 (ET) の後処理のしきい値 T を変えたときの Dice の変化 (3 章)

後処理: 予測の ET (ラベル 3) の総ボクセル数が T 未満なら、すべて非造影腫瘍 (ラベル 2) に置き換える。
WT と TC は変わらず、ET だけが変わる。症例を次の 3 群に分けて集計する:
  no_et   : 正解に ET がない症例 (後処理で改善しうる)
  small_et: 正解の ET が 1 mL 未満の症例 (本物の ET を消して悪化しうる)
  other   : それ以外
Dice は BraTS の規約 (両方空なら 1) と nnU-Net の規約 (両方空なら平均から除外) の両方で計算する。

使い方: python et_threshold_sweep.py <予測のフォルダ> <正解のフォルダ> <出力の json>
"""
import glob, json, os, sys
from multiprocessing import Pool

import numpy as np
import nibabel as nib

THRESHOLDS = [0, 25, 50, 100, 200, 300, 500, 750, 1000]


def one(args):
    pred_path, gt_path = args
    pred = np.asarray(nib.load(pred_path).dataobj)
    gt = np.asarray(nib.load(gt_path).dataobj)
    p_et, g_et = pred == 3, gt == 3
    n_pred, n_gt = int(p_et.sum()), int(g_et.sum())
    inter = int((p_et & g_et).sum())
    group = "no_et" if n_gt == 0 else ("small_et" if n_gt < 1000 else "other")
    res = {}
    for T in THRESHOLDS:
        removed = 0 < n_pred < T
        np_, it = (0, 0) if removed else (n_pred, inter)
        if np_ + n_gt == 0:
            res[T] = (1.0, np.nan)
        else:
            d = 2 * it / (np_ + n_gt)
            res[T] = (d, d)
    return {"case": os.path.basename(gt_path)[:-7], "group": group, "n_pred_et": n_pred, "n_gt_et": n_gt, "dice": res}


if __name__ == "__main__":
    pred_dir, gt_dir, out = sys.argv[1:4]
    preds = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))
    with Pool(6) as p:
        rows = p.map(one, [(f, os.path.join(gt_dir, os.path.basename(f))) for f in preds])
    summary = {}
    for T in THRESHOLDS:
        s = {}
        for g in ("all", "no_et", "small_et", "other"):
            sel = [r for r in rows if g == "all" or r["group"] == g]
            if not sel:
                continue
            b = np.array([r["dice"][T][0] for r in sel]); n = np.array([r["dice"][T][1] for r in sel], dtype=float)
            s[g] = {"n": len(sel), "dice_brats": float(b.mean()), "dice_nnunet": float(np.nanmean(n)) if np.isfinite(n).any() else None}
        summary[T] = s
    json.dump({"thresholds": THRESHOLDS, "summary": summary,
               "cases": [{**r, "dice": {str(k): v for k, v in r["dice"].items()}} for r in rows]}, open(out, "w"), indent=1)
    for T in THRESHOLDS:
        s = summary[T]
        print(T, {g: round(v["dice_brats"], 4) for g, v in s.items()})
