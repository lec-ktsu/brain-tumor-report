"""4 章の結果: 蒸留した生徒は教師の誤りを受け継いだか (症例ごとの Dice の分析)

x = 教師 - 蒸留なし (a)、y = 蒸留あり - 蒸留なし (a) として、症例ごとに比べる。
- 単純な相関 (Spearman / Pearson)。x と y は同じ (a) を引くので、(a) の偶然のぶれだけで正の相関が出る点に注意
- その影響を除くため、蒸留ありの Dice を教師と (a) の Dice で回帰し (最小二乗)、教師の係数を見る。
  95% 区間は症例のブートストラップ (5000 回)
- 教師が (a) より 0.05 以上悪い症例と、それ以外の症例での y の平均と合計
評価は、学習側に同じ患者がいない 47 症例と、その中の重複の 3 組から 1 つずつだけを残した 44 症例の両方で行う。
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr

sys.stdout.reconfigure(encoding="utf-8")
E = "D:/data/brain_tumor_report/eval/"
DUP = json.load(open("D:/data/brain_tumor_report/duplicates.json"))
OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
STUDENTS = ["kd", "kd_fitnet", "cwd"]
MARGIN = 0.05

val47 = set(DUP["patient"]["val_clean"])
# 47 症例の中で、同じ患者 (同じ撮像) の組が両方とも入っているものは、番号の小さい方だけを残す
drop = set()
for g in DUP["patient"]["groups"]:
    inside = sorted(c for c in g if c in val47)
    drop |= set(inside[1:])
SUBSETS = {"clean_patient47": sorted(val47), "unique44": sorted(val47 - drop)}

fname = lambda m: E + ("teacher_val" if m == "teacher" else f"student_{m}_val") + ".json"
M = {m: {c["case"]: c for c in json.load(open(fname(m)))["cases"]} for m in ["teacher", "none"] + STUDENTS}
rng = np.random.default_rng(0)
r4 = lambda v: round(float(v), 4)
out = {"dropped_duplicates": sorted(drop), "margin": MARGIN}

for s, ids in SUBSETS.items():
    out[s] = {"n": len(ids)}
    for reg in ("WT", "TC", "ET"):
        k = f"{reg}_dice_brats"
        T = np.array([M["teacher"][i][k] for i in ids])
        A = np.array([M["none"][i][k] for i in ids])
        x = T - A
        worse = x <= -MARGIN
        out[s][reg] = {"n_teacher_worse": int(worse.sum())}
        for b in STUDENTS:
            B = np.array([M[b][i][k] for i in ids])
            y = B - A
            X = np.column_stack([np.ones_like(T), T, A])
            coef = np.linalg.lstsq(X, B, rcond=None)[0]
            boots = []
            for _ in range(5000):
                j = rng.integers(0, len(ids), len(ids))
                boots.append(np.linalg.lstsq(X[j], B[j], rcond=None)[0][1])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out[s][reg][b] = dict(
                spearman=[r4(v) for v in spearmanr(x, y)],
                pearson=[r4(v) for v in pearsonr(x, y)],
                coef_teacher=r4(coef[1]), coef_none=r4(coef[2]), coef_teacher_ci95=[r4(lo), r4(hi)],
                mean_y_teacher_worse=r4(y[worse].mean()) if worse.any() else None,
                mean_y_others=r4(y[~worse].mean()),
                sum_y_teacher_worse=r4(y[worse].sum()), sum_y_total=r4(y.sum()),
                teacher_worse_cases=[(ids[j], r4(x[j]), r4(y[j])) for j in np.argsort(x) if worse[j]],
            )

print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(os.path.join(OUT, "ch4_teacher_error.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
