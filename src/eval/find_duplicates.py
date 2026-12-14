"""MSD Task01 の学習データ (484 症例) から、同じ撮像の重複と、同じ患者の別の撮像を見つける。

方法: 各症例の 4 撮像法の画像を 4 ボクセルおきに間引き、撮像法ごとに z-score にした「指紋」を作る。
全症例の組 (約 11.7 万組) で指紋の相関をとり、
  - 相関 >= 0.999 : 同じ撮像の重複 (exact)
  - 相関 >= 0.95  : 同じ患者 (別の時点の撮像を含むと考えられる) (patient)
とみなす。patient の組は連結成分でまとめて「患者のグループ」にする。

出力 (json): 組の一覧、グループ、nnU-Net の分割 0 の検証症例のうち学習側に同じ撮像 / 同じ患者がいる症例、
             評価に使う「重複のない検証症例」の一覧、相関の分布。
使い方: python find_duplicates.py <出力の json>
"""
import collections, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, nibabel as nib

IMG = "D:/data/msd/Task01_BrainTumour/imagesTr/"
LAB = "D:/data/msd/Task01_BrainTumour/labelsTr/"
SPLIT = "D:/data/nnunet/preprocessed/Dataset001_BrainTumour/splits_final.json"
EXACT, PATIENT = 0.999, 0.95


def fingerprint(f):
    x = np.asarray(nib.load(f).dataobj, dtype=np.float32)[::4, ::4, ::4, :].reshape(-1, 4)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return os.path.basename(f)[:9], x.ravel()


def components(pairs):
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in pairs:
        parent[find(a)] = find(b)
    g = collections.defaultdict(set)
    for a in list(parent):
        g[find(a)].add(a)
    return [sorted(v) for v in g.values()]


def region_dice(a, b):
    out = {}
    for k, m in (("WT", lambda l: l > 0), ("TC", lambda l: (l == 2) | (l == 3)), ("ET", lambda l: l == 3)):
        x, y = m(a), m(b); s = x.sum() + y.sum()
        out[k] = 1.0 if s == 0 else float(2 * (x & y).sum() / s)
    return out


def main(out_json):
    files = sorted(glob.glob(IMG + "BRATS_*.nii.gz"))
    with ThreadPoolExecutor(12) as ex:
        fp = dict(ex.map(fingerprint, files))
    names = sorted(fp)
    X = np.stack([fp[c] for c in names]); X -= X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True)
    C = X @ X.T
    iu = np.triu_indices(len(names), 1); allc = C[iu]
    val = set(json.load(open(SPLIT))[0]["val"])
    pairs = []
    for i, j in np.argwhere(np.triu(C >= PATIENT, 1)):
        a, b = names[i], names[j]
        la = np.asarray(nib.load(LAB + a + ".nii.gz").dataobj); lb = np.asarray(nib.load(LAB + b + ".nii.gz").dataobj)
        pairs.append(dict(a=a, b=b, corr=float(C[i, j]), exact=bool(C[i, j] >= EXACT),
                          label_identical=bool((la == lb).all()), label_dice=region_dice(la, lb),
                          split=["val" if c in val else "train" for c in (a, b)]))
    res = {}
    for kind, sel in (("exact", [p for p in pairs if p["exact"]]), ("patient", pairs)):
        groups = components([(p["a"], p["b"]) for p in sel])
        leaked = sorted(c for g in groups for c in g if c in val and any(x not in val for x in g))
        res[kind] = dict(n_pairs=len(sel), groups=groups, n_cases_in_groups=sum(map(len, groups)),
                         val_with_train_twin=leaked, val_clean=sorted(val - set(leaked)))
    hist_edges = [0, 0.5, 0.8, 0.9, 0.93, 0.95, 0.97, 0.99, 0.999, 1.0001]
    res["corr_histogram"] = dict(edges=hist_edges, counts=np.histogram(allc, bins=hist_edges)[0].tolist())
    res["pairs"] = pairs
    json.dump(res, open(out_json, "w"), indent=1)
    print({k: (v["n_pairs"], v["n_cases_in_groups"], len(v["val_with_train_twin"]), len(v["val_clean"])) for k, v in res.items() if k in ("exact", "patient")})
    print(res["corr_histogram"])


if __name__ == "__main__":
    main(sys.argv[1])
