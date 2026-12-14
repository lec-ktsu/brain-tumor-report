"""教師用の nnUNetPlans.json から、チャネル数を 1/4 にした生徒用の nnUNetPlansSmall.json を作る (前処理済みデータは共有)"""
import json, copy
src = "D:/data/nnunet/preprocessed/Dataset001_BrainTumour/nnUNetPlans.json"
dst = "D:/data/nnunet/preprocessed/Dataset001_BrainTumour/nnUNetPlansSmall.json"
p = json.load(open(src))
q = copy.deepcopy(p)
q["plans_name"] = "nnUNetPlansSmall"
c = q["configurations"]["3d_fullres"]
k = c["architecture"]["arch_kwargs"]
k["features_per_stage"] = [max(4, f // 4) for f in k["features_per_stage"]]
assert c["data_identifier"] == "nnUNetPlans_3d_fullres", c["data_identifier"]  # 前処理済みデータを共有する
for name in list(q["configurations"]):
    if name != "3d_fullres":
        del q["configurations"][name]
json.dump(q, open(dst, "w"), indent=2)
print("student features_per_stage:", k["features_per_stage"])
