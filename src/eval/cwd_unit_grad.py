"""損失の項ごとの「単位勾配」のノルム (勾配のノルム × 重みのノルム。正規化の直前の畳み込みの重みについて) を測る"""
import os, sys, json, numpy as np, torch, torch.nn.functional as F, nibabel as nib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nnunet_kd"))
os.environ.update(nnUNet_raw="D:/data/nnunet/raw", nnUNet_preprocessed="D:/data/nnunet/preprocessed", nnUNet_results="D:/data/nnunet/results")
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnUNetTrainerKD import cwd_loss, binary_kd_loss
R = "D:/data/nnunet/results_student_{}/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres"
T = "D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres"
val = json.load(open("D:/data/nnunet/preprocessed/Dataset001_BrainTumour/splits_final.json"))[0]["val"][:8]
def patch(c):
    x = np.stack([np.asarray(nib.load(f"D:/data/brain_tumor_report/val_images/{c}_000{k}.nii.gz").dataobj, dtype=np.float32) for k in range(4)])
    m = x[0] > 0
    for k in range(4):
        v = x[k][m]; x[k] = np.where(m, (x[k]-v.mean())/(v.std()+1e-8), 0)
    lab = np.asarray(nib.load(f"D:/data/nnunet/raw/Dataset001_BrainTumour/labelsTr/{c}.nii.gz").dataobj)
    cz = [int(np.mean(i)) for i in np.nonzero(lab)]
    sl = [slice(min(max(cc-64, 0), x.shape[d+1]-128), min(max(cc-64, 0), x.shape[d+1]-128)+128) for d, cc in enumerate(cz)]
    reg = np.stack([lab > 0, np.isin(lab, (2, 3)), lab == 3]).astype(np.float32)
    return torch.from_numpy(x[:, sl[0], sl[1], sl[2]])[None], torch.from_numpy(reg[:, sl[0], sl[1], sl[2]])[None]
D = [patch(c) for c in val]
def seg_loss(z, g):   # 3 領域の BCE + ソフト Dice (最も解像度の高い出力だけ。学習の損失の近似)
    p = torch.sigmoid(z)
    dice = (2 * (p * g).sum((2, 3, 4)) + 1e-5) / (p.sum((2, 3, 4)) + g.sum((2, 3, 4)) + 1e-5)
    return F.binary_cross_entropy_with_logits(z, g) - dice.mean()
tp = nnUNetPredictor(device=torch.device("cuda"), verbose=False, allow_tqdm=False)
tp.initialize_from_trained_model_folder(T, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
teacher = tp.network.cuda().eval()
for mode, ck in [("cwd", "checkpoint_best.pth"), ("kd", "checkpoint_final.pth"), ("none", "checkpoint_final.pth")]:
    p = nnUNetPredictor(device=torch.device("cuda"), verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(R.format(mode), use_folds=(0,), checkpoint_name=ck)
    net = p.network.cuda().train()
    convs = [m for n, m in net.named_modules() if isinstance(m, torch.nn.Conv3d) and "seg_layers" not in n]
    W = [m.weight for m in convs]
    wn = float(torch.sqrt(sum((w.detach() ** 2).sum() for w in W)))
    res = {"seg": [], "kd (w=1,T=2)": [], "cwd (w=3,T=4)": []}
    for x, g in D:
        x, g = x.cuda(), g.cuda()
        with torch.no_grad():
            t = teacher(x); t = t[0] if isinstance(t, (list, tuple)) else t
        z = net(x); z = z[0] if isinstance(z, (list, tuple)) else z
        for name, l in (("seg", seg_loss(z, g)), ("kd (w=1,T=2)", binary_kd_loss(z, t, 2.0)), ("cwd (w=3,T=4)", 3 * cwd_loss(z, t, 4.0))):
            gr = torch.autograd.grad(l, W, retain_graph=True)
            res[name].append(float(torch.sqrt(sum((q ** 2).sum() for q in gr))) * wn)
    print(f"{mode:5s} {ck:22s} |W|conv {wn:6.1f} | 単位勾配のノルム (8 パッチの平均): " + "  ".join(f"{k} {np.mean(v):.1f}" for k, v in res.items()))
