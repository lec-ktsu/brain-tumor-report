"""腫瘍のラベルマップから、所見の元になる構造化データ (JSON) を計算する

VASARI-auto (Ruffle et al., NeuroImage: Clinical 2024) に倣い、マスクから決定的に計算できる項目だけを出す。
嚢胞・出血・皮質への進展など、マスクから決められない項目は出さない (所見文に書かせない)。

ラベル (MSD Task01): 1 = 浮腫 (ED, FLAIR 高信号域), 2 = 非造影腫瘍 (NET, 壊死を含む), 3 = 造影腫瘍 (ET)
領域: WT = {1,2,3} (腫瘍全体), TC = {2,3} (腫瘍の中心部), ET = {3}
MSD のラベル 2 は壊死と非造影の充実部分を区別しないので、VASARI の F6 (非造影) と F7 (壊死) は分けずに 1 つにまとめる。

座標: MSD の画像は RAS (ボクセル番号 i が大きいほど患者の右、j が大きいほど前、k が大きいほど上)、1 mm 等方。
全 484 症例で向きの一貫性を確認済み (orientation_qc.py)。正中は症例ごとに脳マスクの左右の端の中点とする。
"""
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

try:
    from lobes import lobes
except ImportError:
    from .lobes import lobes

VOX_ML = 1e-3  # 1 mm^3 = 0.001 mL


def _max_diameter_2d(mask2d):
    """2D マスクの最大径 (mm) とそれに直交する方向の最大幅 (mm)。RANO の二方向計測に近い"""
    pts = np.argwhere(mask2d).astype(float)
    if len(pts) < 3:
        return float(len(pts) > 0), float(len(pts) > 0)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:  # 一直線上に並ぶ場合など
        hull = pts
    d = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=-1)
    a, b = np.unravel_index(np.argmax(d), d.shape)
    longest = d[a, b] + 1.0  # 端のボクセルの幅を足す
    u = (hull[b] - hull[a]) / max(np.linalg.norm(hull[b] - hull[a]), 1e-6)
    perp = np.array([-u[1], u[0]])
    proj = pts @ perp
    width = proj.max() - proj.min() + 1.0
    return float(longest), float(width)


def bidimensional(mask3d):
    """軸位断ごとに最大径 × 直交径を求め、積が最大のスライスの値を返す"""
    best = (0.0, 0.0, -1)
    for k in np.where(mask3d.any(axis=(0, 1)))[0]:
        l, w = _max_diameter_2d(mask3d[:, :, k])
        if l * w > best[0] * best[1]:
            best = (l, w, int(k))
    return {"longest_mm": round(best[0], 1), "perpendicular_mm": round(best[1], 1), "axial_slice": best[2]}


def side_info(mask, x_mid, margin=2):
    """左右: 患者の右 = i > 正中。正中から margin ボクセル以内は中央とみなす"""
    ii = np.where(mask)[0]
    if len(ii) == 0:
        return None
    right = (ii > x_mid + margin).mean()
    left = (ii < x_mid - margin).mean()
    if right >= 0.9:
        side = "right"
    elif left >= 0.9:
        side = "left"
    else:
        side = "bilateral_or_center"
    return {"side": side, "fraction_right": round(float(right), 3), "fraction_left": round(float(left), 3),
            "crosses_midline": bool(right > 0.01 and left > 0.01)}


def ring_enhancement(lab):
    """造影域が非造影・壊死域を取り囲むか (リング状造影の目安)。NET の外側 1 ボクセルの殻のうち、ET の割合"""
    net = lab == 2
    if net.sum() < 50:
        return None
    shell = ndimage.binary_dilation(net, iterations=1) & ~net
    shell_tumor = shell & (lab > 0)
    if shell_tumor.sum() == 0:
        return None
    return round(float((lab[shell_tumor] == 3).mean()), 3)


def measure(lab, brain_mask, min_focus_ml=0.5, atlas_nearest=None):
    lab = lab.astype(np.uint8)
    wt, tc, et = lab > 0, (lab == 2) | (lab == 3), lab == 3
    ed, net = lab == 1, lab == 2
    if wt.sum() == 0:
        return {"tumor_present": False}
    xs = np.where(brain_mask.any(axis=(1, 2)))[0]
    ys = np.where(brain_mask.any(axis=(0, 2)))[0]
    zs = np.where(brain_mask.any(axis=(0, 1)))[0]
    x_mid = (xs.min() + xs.max()) / 2

    v = {k: round(float(m.sum()) * VOX_ML, 2) for k, m in
         (("whole_tumor", wt), ("tumor_core", tc), ("enhancing", et), ("non_enhancing_or_necrotic", net),
          ("edema_flair", ed))}
    # 多発: 腫瘍の中心部 (TC) の連結成分のうち min_focus_ml 以上のもの。TC がない場合は WT で数える
    base = tc if tc.sum() > 0 else wt
    cc, n = ndimage.label(base, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(base, cc, range(1, n + 1)) * VOX_ML if n else np.array([])
    foci = int((sizes >= min_focus_ml).sum())

    com = ndimage.center_of_mass(wt)
    rel = {  # 脳の範囲に対する重心の相対位置 (0〜1)。脳葉のアトラスが使えない場合の大まかな位置
        "left_to_right": round(float((com[0] - xs.min()) / max(xs.max() - xs.min(), 1)), 3),
        "posterior_to_anterior": round(float((com[1] - ys.min()) / max(ys.max() - ys.min(), 1)), 3),
        "inferior_to_superior": round(float((com[2] - zs.min()) / max(zs.max() - zs.min(), 1)), 3),
    }
    out = {
        "tumor_present": True,
        "volumes_ml": v,
        # VASARI F5/F6+F7/F14 に相当する割合 (腫瘍全体 WT に対する比)。医師の目分量のカテゴリには丸めない
        "proportions_of_whole_tumor": {
            "enhancing": round(v["enhancing"] / v["whole_tumor"], 3),
            "non_enhancing_or_necrotic": round(v["non_enhancing_or_necrotic"] / v["whole_tumor"], 3),
            "edema_flair": round(v["edema_flair"] / v["whole_tumor"], 3),
        },
        "enhancement_present": bool(et.sum() > 0),
        "ring_enhancement_fraction": ring_enhancement(lab),  # 1 に近いほど造影域が非造影・壊死域を囲む
        "side_whole_tumor": side_info(wt, x_mid),          # VASARI F2
        "side_tumor_core": side_info(tc, x_mid),
        "enhancing_crosses_midline": (side_info(et, x_mid) or {}).get("crosses_midline", False),      # F23
        "non_enhancing_crosses_midline": (side_info(net, x_mid) or {}).get("crosses_midline", False),  # F22
        "number_of_foci": foci,                             # VASARI F9 (多発) の目安
        "multifocal": foci >= 2,
        "bidimensional_tumor_core": bidimensional(tc) if tc.sum() else None,
        "bidimensional_whole_tumor": bidimensional(wt),
        "craniocaudal_extent_whole_tumor_mm": int(np.ptp(np.where(wt.any(axis=(0, 1)))[0]) + 1),
        "relative_position_in_brain": rel,
        # 脳葉 (VASARI F1): 腫瘍の中心部 (TC。なければ WT) の主座と、20% 以上を占める脳葉。SRI24 の LPBA40 による目安
        "lobes": lobes(base, atlas_nearest) if atlas_nearest is not None else None,
        "lobes_whole_tumor": lobes(wt, atlas_nearest, min_share=0.1) if atlas_nearest is not None else None,
    }
    return out


if __name__ == "__main__":
    import nibabel as nib
    lab_path, img_path = sys.argv[1], sys.argv[2]
    lab = np.asarray(nib.load(lab_path).dataobj)
    brain = np.asarray(nib.load(img_path).dataobj) > 0
    print(json.dumps(measure(lab, brain), ensure_ascii=False, indent=1))
