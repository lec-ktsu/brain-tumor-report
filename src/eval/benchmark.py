"""教師と生徒の計算コストの計測 (4 章)

1. パラメータ数
2. 計算量: 1 パッチ (128^3) の順伝播の FLOPs (torch.utils.flop_counter。積和 1 回 = 2 FLOPs) と、
   検証症例のスライディングウィンドウのパッチ数から求めた 1 症例あたりの FLOPs (TTA ありは 8 倍)
3. 推論時間: 前処理済みの検証症例について、スライディングウィンドウの予測 (ネットワーク部分) にかかる時間。
   GPU (半精度の autocast、nnU-Net の既定) と CPU (単精度)、鏡映 TTA の有無。前処理・書き出しは含まない
   (どのモデルでも同じ処理なので)
4. 学習の 1 反復の時間: 実際の学習と同じバッチ (2 × 4 × 128^3) で、各方式の train_step (順伝播・逆伝播・更新) の時間
   と GPU メモリの最大値

使い方: python benchmark.py <出力の json> [--n_gpu 10] [--n_cpu 3]
他の GPU の処理が動いていないときに実行すること。
"""
import argparse, json, os, sys, time
import numpy as np
import torch

RES = "D:/data/nnunet"
# 学習クラスを作ると結果のフォルダにログを書くので、計測用の別のフォルダに向ける (nnunetv2 を import する前に設定)
os.environ.update(nnUNet_raw=f"{RES}/raw", nnUNet_preprocessed=f"{RES}/preprocessed", nnUNet_results="D:/data/brain_tumor_report/bench_tmp")
TEACHER = f"{RES}/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres"
STUDENT = f"{RES}/results_student_none/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres"
PRE = f"{RES}/preprocessed/Dataset001_BrainTumour/nnUNetPlans_3d_fullres"
SPLIT = f"{RES}/preprocessed/Dataset001_BrainTumour/splits_final.json"


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def make_predictor(model_dir, dev, tta):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=tta, perform_everything_on_device=True,
                        device=dev, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    return p


def load_cases(ids):
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
    ds = infer_dataset_class(PRE)(PRE, ids)
    return {i: torch.from_numpy(np.ascontiguousarray(ds.load_case(i)[0][:])).float() for i in ids}


def patch_flops(net, dev):
    from torch.utils.flop_counter import FlopCounterMode
    net = net.to(dev).eval()
    x = torch.zeros(1, 4, 128, 128, 128, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x)
    return fc.get_total_flops()


def time_inference(model_dir, cases, dev, tta):
    p = make_predictor(model_dir, dev, tta)
    first = next(iter(cases.values()))
    with torch.no_grad():
        p.predict_sliding_window_return_logits(first)   # 準備運転
    ts = []
    for x in cases.values():
        sync(dev); t0 = time.perf_counter()
        with torch.no_grad():
            p.predict_sliding_window_return_logits(x)
        sync(dev); ts.append(time.perf_counter() - t0)
    return dict(mean_s=float(np.mean(ts)), median_s=float(np.median(ts)), n=len(ts))


def n_patches(p, cases):
    return [len(p._internal_get_sliding_window_slicers(x.shape[1:])) for x in cases.values()]


def train_step_cost(mode, n_iter=20):
    """実際の学習クラスで、データの読み込みを除いた train_step の時間を測る"""
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.training.nnUNetTrainer.variants.kd.nnUNetTrainerKD import nnUNetTrainerKD, nnUNetTrainer_Teacher
    os.environ.update(KD_MODE=mode if mode != "teacher" else "none", KD_TEACHER_DIR=TEACHER)
    plans_name = "nnUNetPlans" if mode == "teacher" else "nnUNetPlansSmall"
    plans = load_json(f"{RES}/preprocessed/Dataset001_BrainTumour/{plans_name}.json")
    plans["continue_training"] = False     # nnU-Net 2.8 の学習クラスが要求する (run_training.py が設定する値)
    dj = load_json(f"{RES}/preprocessed/Dataset001_BrainTumour/dataset.json")
    cls = nnUNetTrainer_Teacher if mode == "teacher" else nnUNetTrainerKD
    tr = cls(plans, "3d_fullres", 0, dj, torch.device("cuda"))
    tr.initialize()
    tr.network.train()
    # 実際のデータ拡張を通ったバッチを 1 つ作り、繰り返し使う
    dl_tr, _ = tr.get_dataloaders()
    batch = next(dl_tr)
    for _ in range(3):
        tr.train_step(batch)
    torch.cuda.reset_peak_memory_stats(); sync(torch.device("cuda")); t0 = time.perf_counter()
    for _ in range(n_iter):
        tr.train_step(batch)
    sync(torch.device("cuda"))
    r = dict(step_s=(time.perf_counter() - t0) / n_iter, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
    for it in (dl_tr, _):
        if hasattr(it, "_finish"):
            it._finish()
    del tr; torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_json"); ap.add_argument("--n_gpu", type=int, default=10); ap.add_argument("--n_cpu", type=int, default=3)
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("nnUNet_n_proc_DA", "0")
    val = json.load(open(SPLIT))[0]["val"]
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    cases_gpu = load_cases(val[:a.n_gpu]); cases_cpu = {k: cases_gpu[k] for k in list(cases_gpu)[:a.n_cpu]}
    res = dict(gpu=torch.cuda.get_device_name(0), cpu_threads=torch.get_num_threads(), torch=torch.__version__,
               cases_gpu=list(cases_gpu), cases_cpu=list(cases_cpu))
    for name, d in (("teacher", TEACHER), ("student", STUDENT)):
        p = make_predictor(d, gpu, False)
        net = p.network
        r = dict(params=sum(q.numel() for q in net.parameters()), patch_gflops=patch_flops(net, gpu) / 1e9)
        npt = n_patches(p, cases_gpu); r["patches_per_case_mean"] = float(np.mean(npt))
        r["case_gflops_noTTA"] = r["patch_gflops"] * r["patches_per_case_mean"]; r["case_gflops_TTA"] = 8 * r["case_gflops_noTTA"]
        del p; torch.cuda.empty_cache()
        for tta in (False, True):
            r[f"gpu_{'tta' if tta else 'notta'}"] = time_inference(d, cases_gpu, gpu, tta); torch.cuda.empty_cache()
            print(name, "gpu tta" if tta else "gpu", r[f"gpu_{'tta' if tta else 'notta'}"], flush=True)
        r["cpu_notta"] = time_inference(d, cases_cpu, cpu, False)
        print(name, "cpu", r["cpu_notta"], flush=True)
        res[name] = r
    if not a.skip_train:
        res["train_step"] = {}
        for mode in ("teacher", "none", "kd", "cwd", "kd_fitnet"):
            res["train_step"][mode] = train_step_cost(mode)
            print("train", mode, res["train_step"][mode], flush=True)
    json.dump(res, open(a.out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
