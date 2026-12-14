"""4 章の結果: 教師と生徒 4 通りの Dice・HD95 (47 症例と 97 症例)、対応のある検定、学習の経過と時間、計算コスト"""
import glob, json, os, re, sys
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
E = "D:/data/brain_tumor_report/eval/"
DUP = json.load(open("D:/data/brain_tumor_report/duplicates.json"))
OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
MODELS = {"teacher": "教師", "none": "(a) 蒸留なし", "kd": "(b) Hinton 型", "cwd": "(c) CWD", "kd_fitnet": "(d) Hinton 型 + FitNets 型"}
SUBSETS = {"clean_patient47": set(DUP["patient"]["val_clean"]), "all97": None}
KEYS = ["WT_dice_brats", "TC_dice_brats", "ET_dice_brats", "ET_dice_nnunet", "WT_hd95", "TC_hd95", "ET_hd95"]
fname = lambda m, suf="": E + ("teacher_val" if m == "teacher" else f"student_{m}_val") + suf + ".json"
models = [m for m in MODELS if os.path.exists(fname(m))]
cases = {m: {c["case"]: c for c in json.load(open(fname(m)))["cases"]} for m in models}
stats = {"models": models}

# --- 成績 (後処理なし / T=200)
for suf, tag in (("", "raw"), ("_T200", "T200")):
    for s, sub in SUBSETS.items():
        for m in models:
            if not os.path.exists(fname(m, suf)):
                continue
            cs = [c for c in json.load(open(fname(m, suf)))["cases"] if sub is None or c["case"] in sub]
            stats[f"{tag}_{s}_{m}"] = {k: round(float(np.nanmean([c[k] for c in cs])), 4) for k in KEYS} | {"n": len(cs)}

# --- 対応のある比較 (症例ごとの Dice の差、Wilcoxon の符号順位検定、両側)。蒸留なし (a) を基準にする
def paired(a, b, s):
    ids = sorted(set(cases[a]) if SUBSETS[s] is None else SUBSETS[s])
    r = {}
    for reg in ("WT", "TC", "ET"):
        d = np.array([cases[b][i][f"{reg}_dice_brats"] - cases[a][i][f"{reg}_dice_brats"] for i in ids])
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        r[reg] = dict(mean_diff=round(float(d.mean()), 4), median_diff=round(float(np.median(d)), 4),
                      better=int((d > 0).sum()), worse=int((d < 0).sum()), p=round(p, 4))
    return r
for s in SUBSETS:
    for b in models:
        if b != "none" and "none" in models:
            stats[f"paired_{s}_{b}_vs_none"] = paired("none", b, s)

# --- 学習の経過 (nnU-Net の training_log): エポック時間、擬似 Dice、蒸留の損失
def read_log(m):
    d = (f"D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres/fold_0" if m == "teacher"
         else f"D:/data/nnunet/results_student_{m}/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0")
    lines = open(sorted(glob.glob(d + "/training_log_*.txt"))[-1], encoding="utf-8").read().splitlines()
    ep = [float(l.split()[-2]) for l in lines if "Epoch time" in l]
    pdice = np.array([[float(x) for x in re.findall(r"float32\(([-\d.]+)\)", l)] for l in lines if "Pseudo dice" in l])
    kd = [tuple(float(x) for x in re.findall(r"loss_(?:seg|kd|feat) ([-\d.]+)", l)) for l in lines if l.split(": ", 1)[-1].startswith("KD: loss_seg")]
    # 発散 (損失が NaN) したエポック以降は除く (CWD)
    nan_ep = next((i for i, l in enumerate(x for x in lines if "train_loss" in x) if "nan" in l), None)
    if nan_ep is not None:
        pdice, kd = pdice[:nan_ep], kd[:nan_ep]
    return ep, pdice, kd, nan_ep
logs = {m: read_log(m) for m in models}
for m, (ep, pdice, kd, nan_ep) in logs.items():
    stats[f"train_{m}"] = dict(epochs=len(ep), diverged_at_epoch=nan_ep, epoch_s_median=round(float(np.median(ep)), 1), hours=round(sum(ep) / 3600, 2),
                               pseudo_dice_last20=pdice[-20:].mean(0).round(4).tolist(),
                               kd_loss_first_last=[kd[0], kd[-1]] if kd else None)

# --- 計算コスト (src/eval/benchmark.py の出力)
if os.path.exists(E + "benchmark.json"):
    stats["benchmark"] = json.load(open(E + "benchmark.json"))
print(json.dumps(stats, ensure_ascii=False, indent=1))
json.dump(stats, open(os.path.join(OUT, "ch4_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# --- 図 4-1: 生徒の学習中の擬似 Dice (ET) の推移
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
sm = lambda x: np.convolve(x, np.ones(10) / 10, mode="valid")
for i, reg in enumerate(("WT", "TC", "ET")):
    for j, m in enumerate(models):
        if m == "teacher":
            continue
        p = logs[m][1][:, i]; ax[i].plot(np.arange(9, len(p)), sm(p), lw=1.2, color=f"C{j}", label=MODELS[m])
    t = logs["teacher"][1][:, i] if "teacher" in logs else None
    if t is not None:
        ax[i].axhline(t[-50:].mean(), color="k", ls="--", lw=.8, label="教師 (最後の 50 エポック)")
    ax[i].set_title(reg); ax[i].set_xlabel("エポック"); ax[i].grid(alpha=.3)
    ax[i].set_ylim({"WT": (0.85, 0.94), "TC": (0.75, 0.9), "ET": (0.75, 0.9)}[reg])
ax[0].set_ylabel("検証の擬似 Dice (10 エポックの移動平均)"); ax[2].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "ch4_student_curves.png"), dpi=130)
