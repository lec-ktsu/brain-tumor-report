"""1 章の結果: データの統計と、撮像法・ラベルの例の図"""
import json, sys, os
import numpy as np, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
GT = "D:/data/brain_tumor_report/findings_gt_lobes.jsonl"
QC = "D:/data/brain_tumor_report/orientation_qc.json"
OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
rows = [json.loads(l) for l in open(GT, encoding="utf-8")]
qc = json.load(open(QC))
stats = {}
v = lambda k: np.array([r["volumes_ml"][k] for r in rows])
for k in ("whole_tumor", "tumor_core", "enhancing", "non_enhancing_or_necrotic", "edema_flair"):
    a = v(k); stats[k] = dict(median=float(np.median(a)), q1=float(np.percentile(a, 25)), q3=float(np.percentile(a, 75)), min=float(a.min()), max=float(a.max()))
stats["et_absent"] = int(sum(r["volumes_ml"]["enhancing"] == 0 for r in rows))
stats["net_absent"] = int(sum(r["volumes_ml"]["non_enhancing_or_necrotic"] == 0 for r in rows))
stats["tc_absent"] = int(sum(r["volumes_ml"]["tumor_core"] == 0 for r in rows))
stats["wt_fraction_of_volume_median"] = float(np.median(v("whole_tumor") * 1000 / (240 * 240 * 155)))
y = np.array([q["y_low_minus_all"] for q in qc]); xm = np.array([q["x_mid"] for q in qc])
z0 = np.array([q["z_range"][0] for q in qc]); z1 = np.array([q["z_range"][1] for q in qc])
stats["qc"] = dict(n=len(qc), y_neg=int((y < 0).sum()), y_min=float(y.min()), y_max=float(y.max()), xmid_min=float(xm.min()), xmid_max=float(xm.max()),
                   z0_max=int(z0.max()), z1_min=int(z1.min()), z1_max=int(z1.max()))
print(json.dumps(stats, ensure_ascii=False, indent=1))
json.dump(stats, open(os.path.join(OUT, "ch1_stats.json"), "w"), indent=1)

# 図: 1 症例の 4 撮像法とラベル (腫瘍の中心部の面積が最大の軸位断)
case = "BRATS_001"
img = np.asarray(nib.load(f"D:/data/msd/Task01_BrainTumour/imagesTr/{case}.nii.gz").dataobj, dtype=np.float32)
lab = np.asarray(nib.load(f"D:/data/msd/Task01_BrainTumour/labelsTr/{case}.nii.gz").dataobj)
k = int(np.argmax(((lab == 2) | (lab == 3)).sum(axis=(0, 1))))
names = ["FLAIR", "T1", "T1Gd (造影 T1)", "T2"]
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
fig, ax = plt.subplots(1, 5, figsize=(16, 3.6))
for c in range(4):
    sl = img[:, :, k, c]; vmax = np.percentile(sl[sl > 0], 99.5)
    # 表示: 放射線科の慣習どおり、画面の左が患者の右になるように (RAS の i 軸を反転)、上が前
    ax[c].imshow(np.rot90(sl)[:, ::-1], cmap="gray", vmin=0, vmax=vmax)
    ax[c].set_title(names[c]); ax[c].axis("off")
base = img[:, :, k, 2]; vmax = np.percentile(base[base > 0], 99.5)
ax[4].imshow(np.rot90(base)[:, ::-1], cmap="gray", vmin=0, vmax=vmax)
ov = np.zeros(base.shape + (4,))
for lv, col in ((1, (0.2, 0.9, 0.2, 0.45)), (2, (0.2, 0.4, 1.0, 0.6)), (3, (1.0, 0.2, 0.2, 0.7))):
    ov[lab[:, :, k] == lv] = col
ax[4].imshow(np.rot90(ov)[:, ::-1]); ax[4].set_title("ラベル (緑 浮腫 / 青 非造影・壊死 / 赤 造影)"); ax[4].axis("off")
fig.suptitle(f"{case}, 軸位断 k = {k} (画面の左が患者の右)", y=1.02)
fig.savefig(os.path.join(OUT, "ch1_example_case.png"), dpi=110, bbox_inches="tight")
print("slice", k)
