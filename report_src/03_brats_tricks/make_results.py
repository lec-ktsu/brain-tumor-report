"""3 章の結果: 造影腫瘍の後処理 (しきい値の掃引) と鏡映 TTA の効果 (教師、検証症例)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
E = "D:/data/brain_tumor_report/eval/"
DUP = json.load(open("D:/data/brain_tumor_report/duplicates.json"))
OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
SUBSETS = {"all97": None, "clean_patient47": set(DUP["patient"]["val_clean"])}
pick = lambda cs, m: [c for c in cs if m is None or c["case"] in m]
stats = {}

# --- しきい値の掃引 (src/eval/et_threshold_sweep.py の出力)
sw = json.load(open(E + "teacher_et_sweep.json")); T = [str(t) for t in sw["thresholds"]]
for s, m in SUBSETS.items():
    cs = pick(sw["cases"], m); r = {}
    for t in T:
        row = {}
        for grp in ("all", "no_et", "small_et", "other"):
            g = [c for c in cs if grp == "all" or c["group"] == grp]
            row[grp] = dict(n=len(g), dice_brats=round(float(np.mean([c["dice"][t][0] for c in g])), 4) if g else None)
        # 本物の造影腫瘍を消してしまった症例 (正解に ET があり、後処理前は予測にもあった)
        row["removed_true_et"] = sum(1 for c in cs if c["n_gt_et"] > 0 and 0 < c["n_pred_et"] < int(t))
        row["removed_fp_et"] = sum(1 for c in cs if c["n_gt_et"] == 0 and 0 < c["n_pred_et"] < int(t))
        r[t] = row
    stats[f"sweep_{s}"] = r
stats["no_et_cases"] = [(c["case"], c["n_pred_et"]) for c in sw["cases"] if c["group"] == "no_et"]
stats["small_et_cases"] = sorted([(c["case"], c["n_gt_et"], c["n_pred_et"], round(c["dice"]["0"][0], 3)) for c in sw["cases"] if c["group"] == "small_et"], key=lambda x: x[1])

# --- 後処理 T=200 と、鏡映 TTA の有無 (src/eval/evaluate.py の出力)
KEYS = ["WT_dice_brats", "TC_dice_brats", "ET_dice_brats", "ET_dice_nnunet", "WT_hd95", "TC_hd95", "ET_hd95"]
for name in ("teacher_val", "teacher_val_T200", "teacher_val_notta"):
    cs_all = json.load(open(E + name + ".json"))["cases"]
    for s, m in SUBSETS.items():
        cs = pick(cs_all, m)
        stats[f"{name}_{s}"] = {k: round(float(np.nanmean([c[k] for c in cs])), 4) for k in KEYS}
# TTA の症例ごとの差 (ET の Dice)
a = {c["case"]: c for c in json.load(open(E + "teacher_val.json"))["cases"]}
b = {c["case"]: c for c in json.load(open(E + "teacher_val_notta.json"))["cases"]}
for r in ("WT", "TC", "ET"):
    d = np.array([a[k][f"{r}_dice_brats"] - b[k][f"{r}_dice_brats"] for k in a])
    stats[f"tta_diff_{r}"] = dict(mean=round(float(d.mean()), 4), better=int((d > 0.001).sum()), worse=int((d < -0.001).sum()), max_abs=round(float(np.abs(d).max()), 4))
print(json.dumps(stats, ensure_ascii=False, indent=1))
json.dump(stats, open(os.path.join(OUT, "ch3_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# --- 図 3-1: しきい値と ET の Dice
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = [int(t) for t in T]
for i, (s, title) in enumerate((("all97", "検証 97 症例"), ("clean_patient47", "同じ患者が学習側にいない 47 症例"))):
    r = stats[f"sweep_{s}"]
    for grp, lab, st in (("all", "全体", "-o"), ("small_et", "造影腫瘍が 1 mL 未満", "--s"), ("other", "それ以外 (1 mL 以上)", ":^")):
        n = r["0"][grp]["n"]
        ax[i].plot(x, [r[t][grp]["dice_brats"] for t in T], st, label=f"{lab} (n={n})")
    ax[i].axvline(200, color="gray", lw=.8, ls="--"); ax[i].text(215, 0.92, "T=200 (文献の値)", fontsize=8, color="gray")
    ax[i].set_xscale("symlog", linthresh=25); ax[i].set_xlim(-3, 1150); ax[i].set_xticks(x); ax[i].set_xticklabels(T, fontsize=8)
    ax[i].set_xlabel("しきい値 T (ボクセル = mm³)"); ax[i].set_ylabel("ET の Dice (BraTS の規約)"); ax[i].set_ylim(0, 1)
    ax[i].set_title(title, fontsize=10); ax[i].grid(alpha=.3); ax[i].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "ch3_et_threshold.png"), dpi=130)
