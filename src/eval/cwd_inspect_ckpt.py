"""CWD の発散の原因究明 (4 章): チェックポイントの重みに NaN があるか、重みの大きさ、GradScaler のスケールを調べる"""
import torch, sys, math
R = "D:/data/nnunet/results_student_{}/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres/fold_0/{}"
for mode, ck in [("cwd","checkpoint_final.pth"),("cwd","checkpoint_best.pth"),("kd","checkpoint_final.pth"),("none","checkpoint_final.pth")]:
    c = torch.load(R.format(mode, ck), map_location="cpu", weights_only=False)
    sd = c["network_weights"]
    nan = [k for k,v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    tot = math.sqrt(sum(float((v.float()**2).sum()) for v in sd.values() if v.is_floating_point()))
    mx = max(float(v.float().abs().max()) for v in sd.values() if v.is_floating_point())
    gs = c.get("grad_scaler_state")
    print(mode, ck, "epoch", c.get("current_epoch"), "nonfinite tensors", len(nan), nan[:3], "||W||", round(tot,1), "max|w|", round(mx,2), "scale", gs and gs.get("scale"))
