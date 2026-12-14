"""2 章の結果: 教師 (nnU-Net) の学習曲線、検証症例の評価 (重複を除いた症例を含む)、重複の分析"""
import glob, json, os, re, sys
from datetime import datetime
import numpy as np, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
FOLD = "D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres/fold_0"
EVAL = "D:/data/brain_tumor_report/eval/teacher_val.json"       # src/eval/evaluate.py の出力
DUP = "D:/data/brain_tumor_report/duplicates.json"              # src/eval/find_duplicates.py の出力
GT = "D:/data/brain_tumor_report/findings_gt_lobes.jsonl"
LAB = "D:/data/msd/Task01_BrainTumour/labelsTr/"
OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
stats = {}

# --- 学習の記録 (nnU-Net の training_log) を読む
log = open(sorted(glob.glob(f"{FOLD}/training_log_*.txt"))[-1], encoding="utf-8").read().splitlines()
ts = lambda l: datetime.strptime(l[:26], "%Y-%m-%d %H:%M:%S.%f")
tr, va, pd_, et = [], [], [], []
for l in log:
    if "train_loss" in l: tr.append(float(l.split()[-1]))
    elif "val_loss" in l: va.append(float(l.split()[-1]))
    elif "Pseudo dice" in l: pd_.append([float(x) for x in re.findall(r"float32\(([-\d.]+)\)", l)])
    elif "Epoch time" in l: et.append(float(l.split()[-2]))
pd_ = np.array(pd_)
start = ts(next(l for l in log if l[:4] == "2026")); end = ts(next(l for l in log if "Training done" in l))
stats["training"] = dict(epochs=len(tr), hours=(end - start).total_seconds() / 3600, epoch_time_median=float(np.median(et)),
                         final_train_loss=tr[-1], final_val_loss=va[-1], pseudo_dice_last50=pd_[-50:].mean(0).round(4).tolist(),
                         pseudo_dice_ep250_mean=pd_[240:260].mean(0).round(4).tolist(), pseudo_dice_ep500_mean=pd_[490:510].mean(0).round(4).tolist())

# --- 評価の集計 (検証 97 症例と、重複を除いた部分集合)
dup = json.load(open(DUP))
SUBSETS = {"all97": None, "clean_exact60": set(dup["exact"]["val_clean"]), "clean_patient47": set(dup["patient"]["val_clean"]),
           "leaked_exact37": set(dup["exact"]["val_with_train_twin"])}
cases = json.load(open(EVAL))["cases"]
KEYS = ["WT_dice_brats", "TC_dice_brats", "ET_dice_brats", "ET_dice_nnunet", "WT_hd95", "TC_hd95", "ET_hd95",
        "edema_dice_nnunet", "non_enhancing_dice_nnunet", "enhancing_dice_nnunet"]
def summarize(cs):
    r = {"n": len(cs)}
    for k in KEYS:
        a = np.array([c[k] for c in cs], dtype=float); a = a[~np.isnan(a)]
        r[k] = dict(mean=round(float(a.mean()), 4), median=round(float(np.median(a)), 4), n=int(a.size))
    return r
stats["eval"] = {s: summarize([c for c in cases if m is None or c["case"] in m]) for s, m in SUBSETS.items()}
stats["et_absent_in_subsets"] = {s: sorted(c["case"] for c in cases if c["ET_gt_empty"] and (m is None or c["case"] in m)) for s, m in SUBSETS.items()}
stats["et_fp_on_empty"] = sorted(c["case"] for c in cases if c["ET_gt_empty"] and not c["ET_pred_empty"])

# 正解の造影腫瘍の体積ごとの ET の Dice、成績の悪い症例
vol = {r["case"]: r["volumes_ml"] for r in map(json.loads, open(GT, encoding="utf-8"))}
for s, m in (("all97", None), ("clean_patient47", SUBSETS["clean_patient47"])):
    cs = [c for c in cases if m is None or c["case"] in m]
    etv = np.array([vol[c["case"]]["enhancing"] for c in cs]); etd = np.array([c["ET_dice_brats"] for c in cs])
    bins = {"0": etv == 0, "0-1": (etv > 0) & (etv < 1), "1-5": (etv >= 1) & (etv < 5), "5-": etv >= 5}
    stats[f"ET_by_volume_{s}"] = {k: dict(n=int(b.sum()), mean=round(float(etd[b].mean()), 4) if b.any() else None) for k, b in bins.items()}
    for reg, vk in (("WT", "whole_tumor"), ("TC", "tumor_core"), ("ET", "enhancing")):
        stats[f"{reg}_worst_{s}"] = [(c["case"], round(c[f"{reg}_dice_brats"], 3), vol[c["case"]][vk]) for c in sorted(cs, key=lambda c: c[f"{reg}_dice_brats"])[:5]]

# --- 重複の分析: 同じ撮像の 2 つのラベルの一致 (評価者間のばらつきの目安) と、漏れた症例での記憶
ex_pairs = [p for p in dup["pairs"] if p["exact"]]
stats["dup"] = dict(exact_pairs=len(ex_pairs), exact_cases=dup["exact"]["n_cases_in_groups"], identical_labels=sum(p["label_identical"] for p in ex_pairs),
                    patient_pairs=dup["patient"]["n_pairs"], patient_groups=len(dup["patient"]["groups"]), patient_cases=dup["patient"]["n_cases_in_groups"],
                    val_leaked_exact=len(dup["exact"]["val_with_train_twin"]), val_leaked_patient=len(dup["patient"]["val_with_train_twin"]),
                    corr_histogram=dup["corr_histogram"])
stats["twin_label_agreement"] = {k: dict(mean=round(float(np.mean([p["label_dice"][k] for p in ex_pairs])), 4),
                                         median=round(float(np.median([p["label_dice"][k] for p in ex_pairs])), 4)) for k in ("WT", "TC", "ET")}
twin = {}
for p in ex_pairs: twin[p["a"]] = p["b"]; twin[p["b"]] = p["a"]
reg = lambda l: {"WT": l > 0, "TC": (l == 2) | (l == 3), "ET": l == 3}
def dice(a, b):
    s = a.sum() + b.sum(); return 1.0 if s == 0 else float(2 * (a & b).sum() / s)
mem = {k: [] for k in ("WT", "TC", "ET")}
for v in dup["exact"]["val_with_train_twin"]:
    p = reg(np.asarray(nib.load(f"{FOLD}/validation/{v}.nii.gz").dataobj))
    g = reg(np.asarray(nib.load(LAB + v + ".nii.gz").dataobj)); t = reg(np.asarray(nib.load(LAB + twin[v] + ".nii.gz").dataobj))
    for k in mem: mem[k].append((dice(p[k], g[k]), dice(p[k], t[k])))
stats["memorization"] = {k: dict(vs_own_label=round(float(np.mean([x[0] for x in v])), 4), vs_train_twin_label=round(float(np.mean([x[1] for x in v])), 4),
                                 twin_closer=int(sum(x[1] > x[0] for x in v)), n=len(v)) for k, v in mem.items()}
print(json.dumps(stats, ensure_ascii=False, indent=1))
json.dump(stats, open(os.path.join(OUT, "ch2_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# --- 図 2-1: 学習曲線
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ep = np.arange(len(tr))
ax[0].plot(ep, tr, label="学習の損失", lw=1); ax[0].plot(ep, va, label="検証の損失", lw=1)
ax[0].set_xlabel("エポック"); ax[0].set_ylabel("損失 (Dice + BCE、低いほど良い)"); ax[0].legend(); ax[0].grid(alpha=.3)
sm = lambda x: np.convolve(x, np.ones(20) / 20, mode="valid")
for i, n in enumerate(("WT", "TC", "ET")):
    ax[1].plot(ep, pd_[:, i], lw=.5, alpha=.3, color=f"C{i}"); ax[1].plot(ep[19:], sm(pd_[:, i]), lw=1.5, color=f"C{i}", label=n)
ax[1].set_xlabel("エポック"); ax[1].set_ylabel("検証の擬似 Dice (20 エポックの移動平均)"); ax[1].set_ylim(0.5, 1); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "ch2_training_curve.png"), dpi=130)
