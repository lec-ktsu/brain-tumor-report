"""7 章: 画像から所見文までの通しの評価

1. quality: セグメンテーションのモデル × 生徒 LLM の組み合わせごとに、予測マスクからの事実の一覧で所見文を生成し、
   (a) 入力した事実の一覧 (予測) との整合 (6 章の検査)
   (b) 正解マスクからの事実の一覧との整合 (同じ検査。ただし数値の不一致は別に数える)
   を調べる。(b) の誤りが、セグメンテーションの誤りによるのか、言語モデルの誤りによるのかも分ける。
2. timing: 生の画像 (NIfTI) から所見文までの 1 症例あたりの時間を、教師の構成と生徒の構成で測る
   (前処理・予測・書き出し / 計測 / 文の生成)。文は 1 症例ずつ生成する (まとめて生成しない)。

使い方:
  python end_to_end.py quality <出力の json>
  python end_to_end.py timing <出力の json> [--device cuda|cpu] [--n 10]
"""
import argparse, glob, json, os, re, shutil, sys, tempfile, time
from collections import Counter
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "findings"))
os.environ.setdefault("USE_HUB_KERNELS", "NO")
D = "D:/data/brain_tumor_report/"
HF = "D:/data/hf/"
LLMS = {"TinySwallow-1.5B": "TinySwallow-1.5B-Instruct", "Sarashina2.2-3B": "sarashina2.2-3b-instruct-v0.1"}
SEG = ["teacher", "none", "kd", "kd_fitnet", "cwd"]


def judge_vs_gt(text, gt_facts):
    from report_facts import check_report
    ok, probs = check_report(text, gt_facts)
    cat = [p for p in probs if not p.startswith("事実の一覧にない数値")]
    return len(cat) == 0, cat, len(probs) - len(cat)


def quality(out_json):
    from student_llm import evaluate
    from report_facts import make_facts
    cmp_ = json.load(open(D + "eval/findings_compare.json", encoding="utf-8"))
    gt = {r["case"]: make_facts(r) for r in map(json.loads, open(D + "findings_gt_lobes.jsonl", encoding="utf-8"))}
    clean = set(json.load(open(D + "duplicates.json"))["patient"]["val_clean"])
    os.makedirs(D + "e2e", exist_ok=True)
    res = {}
    for seg in SEG:
        fpath = D + f"e2e/facts_pred_{seg}.jsonl"
        with open(fpath, "w", encoding="utf-8") as fo:
            for case, f in sorted(cmp_["facts"][seg].items()):
                fo.write(json.dumps({"id": case, "facts": f}, ensure_ascii=False) + "\n")
        for lname, ldir in LLMS.items():
            judge(res, seg, lname, ldir, fpath, cmp_["facts"][seg], gt, clean)
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def judge(res, seg, lname, ldir, fpath, pred_facts, gt, clean):
    """事実の一覧 fpath から生徒 LLM で所見文を生成し、予測と正解の事実の一覧で検査して res に書き込む"""
    from student_llm import evaluate
    out = D + f"e2e/report_{seg}_{ldir}.jsonl"
    summ = evaluate(HF + ldir, D + f"llm/{ldir}_lora", fpath, out)
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    per = []
    for r in rows:
        ok_gt, cat, n_num = judge_vs_gt(r["report"], gt[r["id"]])
        pf = pred_facts[r["id"]]
        # 誤りの原因: 予測の事実の一覧が正解と違う項目なら「セグメンテーション」、同じなら「言語モデル」
        src = []
        for p in cat:
            key = ("部位_左右" if "左右" in p else "正中線を越える" if "正中" in p else "造影効果" if "造影効果" in p
                   else "リング状の造影" if "リング" in p else "病変の数" if "多発" in p else "主座の部位" if "主座" in p
                   else "及ぶ部位" if "部位名" in p else None)
            if key is None:
                src.append("言語モデル")
            else:
                same = str(pf.get(key)) == str(gt[r["id"]].get(key)) if key != "及ぶ部位" else pf["及ぶ部位"] == gt[r["id"]]["及ぶ部位"]
                src.append("言語モデル" if same else "セグメンテーション")
        per.append(dict(id=r["id"], ok_pred=r["ok"], ok_gt_cat=ok_gt, cat_problems=cat, n_num_mismatch=n_num, sources=src))
    for s, sub in (("all97", None), ("clean47", clean)):
        P = [x for x in per if sub is None or x["id"] in sub]
        res[f"{s}|{seg}|{lname}"] = dict(
            n=len(P), pass_vs_pred=round(float(np.mean([x["ok_pred"] for x in P])), 3),
            correct_vs_gt_categorical=round(float(np.mean([x["ok_gt_cat"] for x in P])), 3),
            reports_with_number_mismatch=round(float(np.mean([x["n_num_mismatch"] > 0 for x in P])), 3),
            problems=Counter(p.split(":")[0] for x in P for p in x["cat_problems"]).most_common(),
            error_source=Counter(src for x in P for src in x["sources"]),
            sec_per_report=summ["sec_per_report_batched"])
        print(s, seg, lname, json.dumps(res[f"{s}|{seg}|{lname}"], ensure_ascii=False), flush=True)
    res[f"cases|{seg}|{lname}"] = per


def quality_notta(out_json):
    """通しの時間を測った構成 (7.3 節) と同じく、鏡映 TTA なしの予測マスクから所見文を作って検査する。
    quality() は 5 章の TTA ありの予測を使うので、その差を確かめるためのもの。"""
    from multiprocessing import Pool
    from report_facts import make_facts
    from compare_findings import facts_of
    gt = {r["case"]: make_facts(r) for r in map(json.loads, open(D + "findings_gt_lobes.jsonl", encoding="utf-8"))}
    clean = set(json.load(open(D + "duplicates.json"))["patient"]["val_clean"])
    configs = {"teacher_notta": (D + "pred/teacher_val_notta", "Sarashina2.2-3B"),
               "kd_notta": (D + "pred/student_kd_val_notta", "TinySwallow-1.5B")}
    res = {}
    for seg, (pdir, lname) in configs.items():
        with Pool(6) as pool:
            facts = dict(pool.map(facts_of, sorted(glob.glob(pdir + "/BRATS_*.nii.gz"))))
        res[f"facts|{seg}"] = facts
        fpath = D + f"e2e/facts_pred_{seg}.jsonl"
        with open(fpath, "w", encoding="utf-8") as fo:
            for case, f in sorted(facts.items()):
                fo.write(json.dumps({"id": case, "facts": f}, ensure_ascii=False) + "\n")
        judge(res, seg, lname, LLMS[lname], fpath, facts, gt, clean)
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def timing(out_json, device, n):
    import torch, nibabel as nib
    os.environ.update(nnUNet_raw="D:/data/nnunet/raw", nnUNet_preprocessed="D:/data/nnunet/preprocessed",
                      nnUNet_results="D:/data/nnunet/results")
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from measure import measure
    from lobes import load_atlas
    from report_facts import make_facts
    from student_llm import load, prompt_messages
    dev = torch.device(device)
    if device == "cpu":
        torch.set_num_threads(os.cpu_count())
    val = json.load(open("D:/data/nnunet/preprocessed/Dataset001_BrainTumour/splits_final.json"))[0]["val"][:n]
    img = "D:/data/brain_tumor_report/val_images/"
    atlas = load_atlas("D:/data/atlas/sri24/labels/sri24/lpba40.nii")
    configs = {
        "teacher": ("D:/data/nnunet/results/Dataset001_BrainTumour/nnUNetTrainer_Teacher__nnUNetPlans__3d_fullres", "sarashina2.2-3b-instruct-v0.1"),
        "student": ("D:/data/nnunet/results_student_kd/Dataset001_BrainTumour/nnUNetTrainerKD__nnUNetPlansSmall__3d_fullres", "TinySwallow-1.5B-Instruct"),
    }
    res = dict(device=device, n=n, cases=val)
    for name, (mdir, llm) in configs.items():
        for tta in (True, False):
            p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=tta, perform_everything_on_device=(device == "cuda"),
                                device=dev, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
            p.initialize_from_trained_model_folder(mdir, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
            tmp = tempfile.mkdtemp()
            ts = []
            for i, c in enumerate([val[0]] + val):   # 最初の 1 例は準備運転
                files = [[img + f"{c}_000{k}.nii.gz" for k in range(4)]]
                if device == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                p.predict_from_files_sequential(files, tmp, save_probabilities=False, overwrite=True)
                if device == "cuda": torch.cuda.synchronize()
                if i > 0: ts.append(time.perf_counter() - t0)
            res[f"{name}|seg|tta={tta}"] = float(np.mean(ts))
            print(name, "seg tta" if tta else "seg", res[f"{name}|seg|tta={tta}"], flush=True)
            del p
            if device == "cuda": torch.cuda.empty_cache()
        # 計測 (CPU)
        tm, facts = [], []
        for c in val:
            t0 = time.perf_counter()
            lab = np.asarray(nib.load(os.path.join(tmp, c + ".nii.gz")).dataobj)
            brain = np.asarray(nib.load(img + f"{c}_0000.nii.gz").dataobj) > 0
            facts.append(make_facts(measure(lab, brain, atlas_nearest=atlas)))
            tm.append(time.perf_counter() - t0)
        res[f"{name}|measure"] = float(np.mean(tm))
        shutil.rmtree(tmp, ignore_errors=True)
        # 文の生成 (1 症例ずつ)
        if device == "cuda":
            tok, model = load(HF + llm, D + f"llm/{llm}_lora")
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel
            tok = AutoTokenizer.from_pretrained(HF + llm)
            model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(HF + llm, dtype=torch.float32), D + f"llm/{llm}_lora").merge_and_unload()
        model.eval(); tg = []
        for i, f in enumerate([facts[0]] + facts):
            enc = tok(tok.apply_chat_template(prompt_messages(f), tokenize=False, add_generation_prompt=True),
                      return_tensors="pt", add_special_tokens=False).to(model.device)
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            if device == "cuda": torch.cuda.synchronize()
            if i > 0: tg.append(time.perf_counter() - t0)
        res[f"{name}|generate"] = float(np.mean(tg))
        print(name, "measure", res[f"{name}|measure"], "generate", res[f"{name}|generate"], flush=True)
        del model
        if device == "cuda": torch.cuda.empty_cache()
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["quality", "quality_notta", "timing"]); ap.add_argument("out_json")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    if a.mode == "quality":
        quality(a.out_json)
    elif a.mode == "quality_notta":
        quality_notta(a.out_json)
    else:
        timing(a.out_json, a.device, a.n)
