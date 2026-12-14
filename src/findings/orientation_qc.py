"""全症例で画像の向き (前後・上下) が一貫しているかを調べる

MSD の論文 (Simpson et al. 2019) に「Task01 の一部は 180° 回転している」とあるため、左右の判定の前に確認する。
脳マスク (FLAIR > 0) について、下 1/4 のスライス (小脳を含む) の y 重心と、脳全体の y 重心の差を見る。
小脳は後方 (y が小さい側、RAS では A が + 方向) にあるので、差は全症例で同じ符号になるはず。
"""
import sys, glob, os, json
import numpy as np, nibabel as nib

raw = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(raw, "imagesTr", "*_0000.nii.gz"))):
    img = nib.load(f)
    m = np.asarray(img.dataobj) > 0
    zs = np.where(m.any(axis=(0, 1)))[0]
    z0, z1 = zs.min(), zs.max()
    low = m[:, :, z0: z0 + max(1, (z1 - z0) // 4)]
    yy = np.arange(m.shape[1])
    y_all = (m.sum(axis=(0, 2)) * yy).sum() / m.sum()
    y_low = (low.sum(axis=(0, 2)) * yy).sum() / max(low.sum(), 1)
    xs = np.where(m.any(axis=(1, 2)))[0]
    rows.append(dict(case=os.path.basename(f)[:-12], axcodes="".join(nib.aff2axcodes(img.affine)),
                     shape=list(m.shape), y_low_minus_all=float(y_low - y_all),
                     x_mid=float((xs.min() + xs.max()) / 2), z_range=[int(z0), int(z1)]))
d = np.array([r["y_low_minus_all"] for r in rows])
print("cases", len(rows), "| axcodes", sorted(set(r["axcodes"] for r in rows)), "| shapes", sorted(set(tuple(r["shape"]) for r in rows)))
print("y_low - y_all: min %.1f  median %.1f  max %.1f  | negative %d  positive %d" % (d.min(), np.median(d), d.max(), (d < 0).sum(), (d > 0).sum()))
xm = np.array([r["x_mid"] for r in rows]); print("x_mid: min %.1f median %.1f max %.1f" % (xm.min(), np.median(xm), xm.max()))
odd = [r for r in rows if np.sign(r["y_low_minus_all"]) != np.sign(np.median(d))]
print("inconsistent cases:", [(r["case"], round(r["y_low_minus_all"], 1)) for r in odd][:20])
json.dump(rows, open(sys.argv[2], "w"), indent=1)
