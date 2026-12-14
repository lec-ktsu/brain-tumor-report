"""5 章の結果: 正解ラベルからの構造化所見の分布、アトラスの重なりの確認、図"""
import json, os, sys, glob, collections
import numpy as np, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "findings"))
from lobes import load_atlas, LOBE_OF
from report_facts import make_facts

sys.stdout.reconfigure(encoding="utf-8")
FIG = os.path.join(os.path.dirname(__file__), "..", "figs")
rows = [json.loads(l) for l in open("D:/data/brain_tumor_report/findings_gt_lobes.jsonl", encoding="utf-8")]
facts = [make_facts(r) for r in rows]
C = collections.Counter
out = {}
for k in ("部位_左右", "正中線を越える", "病変の数", "造影効果", "リング状の造影", "主座の部位"):
    out[k] = dict(C(f[k] for f in facts).most_common())
out["及ぶ部位の数"] = dict(C(0 if f["及ぶ部位"] == "なし" else len(f["及ぶ部位"]) for f in facts))
# 正中線の基準 1% (当初) と 5% (採用) の比較
out["正中線_1%基準"] = int(sum(min(r["side_whole_tumor"]["fraction_right"], r["side_whole_tumor"]["fraction_left"]) > 0.01 for r in rows))
out["正中線_5%基準"] = int(sum(min(r["side_whole_tumor"]["fraction_right"], r["side_whole_tumor"]["fraction_left"]) > 0.05 for r in rows))
# 主座の部位の割合の分布 (主座が占める割合)
share = np.array([r["lobes"]["shares"][0][1] for r in rows])
out["主座の占める割合"] = {"median": float(np.median(share)), "q1": float(np.percentile(share, 25)), "lt_50%": int((share < 0.5).sum())}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(os.path.join(FIG, "ch5_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# アトラスの重なりの確認 (全症例): アトラスの脳 (LPBA40 > 0) と各症例の脳マスクの Dice、L_ / R_ の x 重心
img = nib.load("D:/data/atlas/sri24/labels/sri24/lpba40.nii")
a = np.asarray(img.dataobj); a = a[..., 0] if a.ndim == 4 else a
ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine), nib.orientations.axcodes2ornt(("R", "A", "S")))
a_ras = nib.orientations.apply_orientation(a, ornt)
A = a_ras > 0
xl = np.where(np.isin(a_ras, np.arange(21, 167, 2)))[0].mean(); xr = np.where(np.isin(a_ras, np.arange(22, 167, 2)))[0].mean()
ds = []
for f in sorted(glob.glob("D:/data/nnunet/raw/Dataset001_BrainTumour/imagesTr/*_0000.nii.gz")):
    m = np.asarray(nib.load(f).dataobj) > 0
    ds.append(2 * (m & A).sum() / (m.sum() + A.sum()))
ds = np.array(ds)
atlas = {"n": len(ds), "dice_mean": float(ds.mean()), "dice_min": float(ds.min()), "dice_q1": float(np.percentile(ds, 25)), "dice_max": float(ds.max()),
         "x_centroid_L": float(xl), "x_centroid_R": float(xr)}
print(json.dumps(atlas, indent=1))
json.dump(atlas, open(os.path.join(FIG, "ch5_atlas_check.json"), "w"), indent=1)

# 図: BRATS_001 の軸位断に、脳葉 (アトラス) と腫瘍の輪郭を重ねる
near = load_atlas("D:/data/atlas/sri24/labels/sri24/lpba40.nii")
names = ["前頭葉", "頭頂葉", "後頭葉", "側頭葉", "島", "帯状回", "基底核", "小脳", "脳幹"]
lobe_idx = np.zeros_like(near, dtype=np.int16)
for lab, nm in LOBE_OF.items():
    lobe_idx[near == lab] = names.index(nm) + 1
case = "BRATS_001"
im = np.asarray(nib.load(f"D:/data/msd/Task01_BrainTumour/imagesTr/{case}.nii.gz").dataobj, dtype=np.float32)[..., 2]
lab = np.asarray(nib.load(f"D:/data/msd/Task01_BrainTumour/labelsTr/{case}.nii.gz").dataobj)
brain = im > 0
k = 62
show = lambda x: np.rot90(x)[:, ::-1]
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
cols = plt.get_cmap("tab10")(np.arange(9))
fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
vmax = np.percentile(im[brain], 99.5)
for j in range(2):
    ax[j].imshow(show(im[:, :, k]), cmap="gray", vmin=0, vmax=vmax)
li = np.where(brain[:, :, k], lobe_idx[:, :, k], 0).astype(float); li[li == 0] = np.nan
ax[0].imshow(show(li), cmap=ListedColormap(cols), vmin=0.5, vmax=9.5, alpha=0.45, interpolation="nearest")
for j in range(2):
    ax[j].contour(show((lab[:, :, k] > 0).astype(float)), levels=[0.5], colors="yellow", linewidths=1.2)
    ax[j].contour(show(np.isin(lab[:, :, k], (2, 3)).astype(float)), levels=[0.5], colors="red", linewidths=1.2)
    ax[j].axis("off")
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=cols[i], label=n) for i, n in enumerate(names)], loc="lower left", fontsize=7, ncol=3, framealpha=0.8)
ax[0].set_title("アトラス (LPBA40 を脳葉にまとめたもの) と腫瘍の輪郭")
ax[1].set_title("造影 T1。黄: 腫瘍全体、赤: 腫瘍の中心部")
r = [x for x in rows if x["case"] == case][0]
fig.suptitle(f"{case} (軸位断 k = {k}、画面の左が患者の右)。主座 = {r['lobes']['epicenter']}、腫瘍の中心部の内訳 = "
             + ", ".join(f"{n} {s:.0%}" for n, s in r["lobes"]["shares"] if s >= 0.05), fontsize=10)
fig.savefig(os.path.join(FIG, "ch5_atlas_lobes.png"), dpi=110, bbox_inches="tight")
print(json.dumps({"example_measure": r, "example_facts": make_facts(r)}, ensure_ascii=False, indent=1)[:3000])
