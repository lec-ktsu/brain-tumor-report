"""予測マスクから計算した構造化所見 (事実の一覧) を、正解マスクからのものと比べる (5 章)

各モデルの検証症例の予測ラベルについて measure() → make_facts() を計算し、正解ラベルからの事実の一覧
(findings_gt_lobes.jsonl) と項目ごとに比べる。参考として、同じ撮像に付けられた 2 つの正解ラベル (重複の組) どうしの
一致も計算する (人間のラベルのばらつきが、所見の項目にどれだけ響くかの目安)。

使い方: python compare_findings.py <出力の json>
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib
sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(__file__))
from measure import measure
from lobes import load_atlas
from report_facts import make_facts

GT = "D:/data/brain_tumor_report/findings_gt_lobes.jsonl"
IMG = "D:/data/nnunet/raw/Dataset001_BrainTumour/imagesTr/"
ATLAS = "D:/data/atlas/sri24/labels/sri24/lpba40.nii"
DUP = "D:/data/brain_tumor_report/duplicates.json"
PRED = {
    "teacher": "D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres/fold_0/validation",
    "none": "D:/data/nnunet/results_student_none/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0/validation",
    "kd": "D:/data/nnunet/results_student_kd/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0/validation",
    "cwd": "D:/data/brain_tumor_report/pred/student_cwd_best_val",
    "kd_fitnet": "D:/data/nnunet/results_student_kd_fitnet/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0/validation",
}
CAT = ["部位_左右", "主座の部位", "正中線を越える", "病変の数", "造影効果", "リング状の造影"]
NUM = ["腫瘍全体の体積_mL", "造影域の体積_mL", "非造影域または壊死の体積_mL", "FLAIR高信号域の体積_mL",
       "造影域の割合_%", "腫瘍中心部の最大径_mm", "腫瘍中心部の直交径_mm", "FLAIR高信号域を含む最大径_mm", "頭尾方向の広がり_mm"]
_atlas = None


def facts_of(path):
    global _atlas
    if _atlas is None:
        _atlas = load_atlas(ATLAS)
    case = os.path.basename(path)[:-7]
    lab = np.asarray(nib.load(path).dataobj)
    brain = np.asarray(nib.load(IMG + case + "_0000.nii.gz").dataobj) > 0
    return case, make_facts(measure(lab, brain, atlas_nearest=_atlas))


def compare(pairs):
    """pairs: [(正解の事実, 比べる事実)] → 項目ごとの一致率と誤差"""
    r = {}
    for k in CAT:
        same = [str(a.get(k)) == str(b.get(k)) for a, b in pairs]
        r[k] = dict(agree=round(float(np.mean(same)), 3), n_disagree=int(len(same) - sum(same)))
    inv = []
    for a, b in pairs:
        sa = set(a["及ぶ部位"]) if isinstance(a["及ぶ部位"], list) else set()
        sb = set(b["及ぶ部位"]) if isinstance(b["及ぶ部位"], list) else set()
        inv.append(1.0 if not sa | sb else len(sa & sb) / len(sa | sb))
    r["及ぶ部位_Jaccard"] = round(float(np.mean(inv)), 3)
    r["及ぶ部位_完全一致"] = round(float(np.mean([x == 1.0 for x in inv])), 3)
    r["事実の一覧の完全一致 (カテゴリの項目)"] = round(float(np.mean([all(str(a.get(k)) == str(b.get(k)) for k in CAT) for a, b in pairs])), 3)
    for k in NUM:
        d = np.array([b[k] - a[k] for a, b in pairs if k in a and k in b], dtype=float)
        ref = np.array([a[k] for a, b in pairs if k in a and k in b], dtype=float)
        rel = np.abs(d) / np.maximum(ref, 1e-6)
        r[k] = dict(mae=round(float(np.abs(d).mean()), 2), median_ae=round(float(np.median(np.abs(d))), 2),
                    bias=round(float(d.mean()), 2), median_rel_err=round(float(np.median(rel)), 3), n=int(d.size))
    return r


def confusion(pairs, k):
    c = {}
    for a, b in pairs:
        key = f"{a.get(k)}→{b.get(k)}"
        c[key] = c.get(key, 0) + 1
    return dict(sorted(c.items(), key=lambda x: -x[1]))


def main(out_json):
    gt = {r["case"]: make_facts(r) for r in map(json.loads, open(GT, encoding="utf-8"))}
    dup = json.load(open(DUP))
    subsets = {"clean_patient47": set(dup["patient"]["val_clean"]), "all97": None}
    res = {"facts": {}}
    with Pool(8) as pool:
        for m, d in PRED.items():
            res["facts"][m] = dict(pool.map(facts_of, sorted(glob.glob(d + "/*.nii.gz"))))
            print(m, len(res["facts"][m]), flush=True)
    for s, sub in subsets.items():
        for m in PRED:
            cs = [c for c in sorted(res["facts"][m]) if sub is None or c in sub]
            pairs = [(gt[c], res["facts"][m][c]) for c in cs]
            res[f"{s}_{m}"] = compare(pairs) | {"n": len(pairs)}
            res[f"{s}_{m}_confusion"] = {k: confusion(pairs, k) for k in ("部位_左右", "正中線を越える", "病変の数", "造影効果", "リング状の造影")}
            res[f"{s}_{m}_disagree_cases"] = {k: [c for c in cs if str(gt[c].get(k)) != str(res["facts"][m][c].get(k))] for k in CAT}
    # 参考: 同じ撮像の 2 つの正解ラベルどうし (114 組)
    twin = [(gt[p["a"]], gt[p["b"]]) for p in dup["pairs"] if p["exact"]]
    res["twin_labels"] = compare(twin) | {"n": len(twin)}
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        if k != "facts" and not k.endswith(("_confusion", "_disagree_cases")):
            print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
