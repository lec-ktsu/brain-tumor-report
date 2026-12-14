"""SRI24 アトラスの LPBA40 ラベルで、腫瘍がどの脳葉にあるかを判定する (VASARI F1 に相当)

アトラス: T. Rohlfing et al., "The SRI24 Multichannel Atlas of Normal Adult Human Brain Structure,"
Human Brain Mapping 31(5):798-819, 2010 (CC BY-SA 3.0)。NITRC から sri24_labels_nifti.zip を入手して使う (再配布しない)。

BraTS / MSD の画像はもともと SRI24 空間にあり、格子 (240×240×155、1 mm) が同じなので、症例ごとの位置合わせはしない。
アトラスの向き (LAS) を affine に従って MSD と同じ RAS に変換して重ねる (L_ の領域が患者の左に来ることを確認済み)。
脳マスクとの一致は Dice 平均 0.78 程度で、症例ごとの解剖の違いは補正していない。脳葉の判定は目安である。
"""
import numpy as np
import nibabel as nib
from scipy import ndimage

LOBE_OF = {}
for k in range(21, 35): LOBE_OF[k] = "前頭葉"
for k in range(41, 51): LOBE_OF[k] = "頭頂葉"
for k in list(range(61, 69)) + [89, 90]: LOBE_OF[k] = "後頭葉"        # 舌状回は後頭葉に含める
for k in list(range(81, 89)) + [91, 92, 165, 166]: LOBE_OF[k] = "側頭葉"  # 海馬傍回・紡錘状回・海馬を含む
LOBE_OF.update({101: "島", 102: "島", 121: "帯状回", 122: "帯状回",
                161: "基底核", 162: "基底核", 163: "基底核", 164: "基底核", 181: "小脳", 182: "脳幹"})

_cache = {}


def load_atlas(path):
    """RAS にそろえ、ラベルのないボクセルには最も近いラベルを割り当てた配列を返す"""
    if path in _cache:
        return _cache[path]
    img = nib.load(path)
    a = np.asarray(img.dataobj)
    a = a[..., 0] if a.ndim == 4 else a
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine),
                                           nib.orientations.axcodes2ornt(("R", "A", "S")))
    a = nib.orientations.apply_orientation(a, ornt).astype(np.int16)
    idx = ndimage.distance_transform_edt(a == 0, return_distances=False, return_indices=True)
    nearest = a[tuple(idx)]
    _cache[path] = nearest
    return nearest


def lobes(mask, atlas_nearest, min_share=0.2):
    """mask のボクセルが各脳葉に占める割合。主座 (最大の脳葉) と、min_share 以上の脳葉を返す"""
    labs = atlas_nearest[mask]
    if labs.size == 0:
        return None
    names = np.array([LOBE_OF.get(int(x), "その他") for x in labs])
    u, c = np.unique(names, return_counts=True)
    share = sorted(((str(n), round(float(k) / labs.size, 3)) for n, k in zip(u, c)), key=lambda t: -t[1])
    return {"epicenter": share[0][0], "involved": [n for n, s in share if s >= min_share], "shares": share}
