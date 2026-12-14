"""層ごとの畳み込みの出力の最大絶対値 (検証の 8 パッチ、単精度) と、その層の重みのノルムを比べる"""
import os, json, numpy as np, torch, nibabel as nib
os.environ.update(nnUNet_raw="D:/data/nnunet/raw", nnUNet_preprocessed="D:/data/nnunet/preprocessed", nnUNet_results="D:/data/nnunet/results")
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
M = {
 "cwd@199": ("D:/data/nnunet/results_student_cwd/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres", "checkpoint_best.pth"),
 "fp16@250": ("D:/data/nnunet/results_cwd_diag_fp16/Dataset001_BrainTumour/nnUNetTrainerKDDiag__nnUNetPlansSmall__3d_fullres", "checkpoint_final.pth"),
 "bf16@250": ("D:/data/nnunet/results_cwd_diag_bf16/Dataset001_BrainTumour/nnUNetTrainerKDDiag__nnUNetPlansSmall__3d_fullres", "checkpoint_final.pth"),
 "kd@250": ("D:/data/nnunet/results_student_kd/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres", "checkpoint_final.pth"),
}
val = json.load(open("D:/data/nnunet/preprocessed/Dataset001_BrainTumour/splits_final.json"))[0]["val"][:8]
def patch(c):
    x = np.stack([np.asarray(nib.load(f"D:/data/brain_tumor_report/val_images/{c}_000{k}.nii.gz").dataobj, dtype=np.float32) for k in range(4)])
    m = x[0] > 0
    for k in range(4):
        v = x[k][m]; x[k] = np.where(m, (x[k]-v.mean())/(v.std()+1e-8), 0)
    lab = np.asarray(nib.load(f"D:/data/nnunet/raw/Dataset001_BrainTumour/labelsTr/{c}.nii.gz").dataobj)
    cz = [int(np.mean(i)) for i in np.nonzero(lab)]
    sl = [slice(min(max(cc-64, 0), x.shape[d+1]-128), min(max(cc-64, 0), x.shape[d+1]-128)+128) for d, cc in enumerate(cz)]
    return torch.from_numpy(x[:, sl[0], sl[1], sl[2]])[None]
X = [patch(c) for c in val]
rows = {}
for name, (d, ck) in M.items():
    p = nnUNetPredictor(device=torch.device("cuda"), verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(d, use_folds=(0,), checkpoint_name=ck)
    net = p.network.cuda().eval()
    rec, wn = {}, {}
    def hook(n):
        def f(m, i, o): rec[n] = max(rec.get(n, 0), float(o.detach().abs().max()))
        return f
    for n, m in net.named_modules():
        if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            m.register_forward_hook(hook(n)); wn[n] = float(m.weight.norm())
    with torch.no_grad():
        for x in X: net(x.cuda())
    rows[name] = (rec, wn)
names = list(rows["cwd@199"][0])
top = sorted(names, key=lambda n: -rows["fp16@250"][0][n])[:8]
print("層 | " + " | ".join(f"{k} act / |w|" for k in M))
for n in top:
    print(n.replace("encoder.stages.", "enc").replace("decoder.stages.", "dec").replace(".convs.", ".c").replace(".conv", ""), "|",
          " | ".join(f"{rows[k][0][n]:8.0f} / {rows[k][1][n]:6.1f}" for k in M))
