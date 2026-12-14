"""生徒 LLM の系列レベル知識蒸留 (Kim & Rush 2016) と評価

学習: 教師 (DeepSeek) が書き、規則の検査に合格した所見文を正解として、小さな LLM を LoRA (Hu et al. 2022) で学習する。
      損失は応答 (所見文) のトークンだけで計算する。
評価: 検証用の事実の一覧から貪欲法で所見文を生成し、report_facts.check_report の合格率、誤りの種類、生成時間を測る。
      LoRA なし (指示だけを与えた状態) の結果も同じ方法で測り、蒸留の効果と比べる。

使い方:
  python student_llm.py train <model_dir> <out_dir> <teacher_train_checked.jsonl>
  python student_llm.py eval  <model_dir> <adapter_dir または none> <facts_val.jsonl> <結果の jsonl>
"""
import json, math, os, random, sys, time

# transformers 5 は学習時に Hugging Face から高速化カーネル (liger) を自動で取りに行くが、
# 必要な triton が Windows にないため失敗する。自動の取得を止める
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from report_facts import check_report

INSTR = ("次の事実の一覧 (JSON) だけを使って、日本語の脳 MRI の画像所見を常体で 3〜6 文で書いてください。"
         "一覧にない情報・数値・部位名・診断名は書かず、「浮腫」ではなく「FLAIR 高信号域」と書いてください。\n事実の一覧:\n")


def prompt_messages(facts):
    return [{"role": "user", "content": INSTR + json.dumps(facts, ensure_ascii=False)}]


def load(model_dir, adapter=None):
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda()
    if adapter and adapter != "none":
        # LoRA の重みを元の重みに足し込んでから使う (推論の速さが元のモデルと同じになる)
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model


def encode(tok, facts, report, max_len=1024):
    p = tok.apply_chat_template(prompt_messages(facts), tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(prompt_messages(facts) + [{"role": "assistant", "content": report}], tokenize=False)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return f_ids, labels


def train(model_dir, out_dir, data_path, epochs=2, lr=2e-4, bs=8, r=16, alpha=32, seed=0):
    random.seed(seed); torch.manual_seed(seed)
    tok, model = load(model_dir)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    rows = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    data = [encode(tok, x["facts"], x["report"]) for x in rows if x["report"]]
    steps = math.ceil(len(data) / bs) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    log = open(os.path.join(out_dir, "train_log.txt"), "w", encoding="utf-8") if os.makedirs(out_dir, exist_ok=True) is None else None
    print(f"train examples {len(data)}, steps {steps}, trainable {n_tr/1e6:.2f}M / {n_all/1e6:.1f}M", file=log, flush=True)
    model.train(); step = 0; t0 = time.time()
    for ep in range(epochs):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            L = max(len(x[0]) for x in batch)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in batch]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch]).cuda()
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0 or step == steps:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", file=log, flush=True)
    model.save_pretrained(out_dir)
    print(f"done in {time.time()-t0:.0f}s", file=log, flush=True)


@torch.no_grad()
def evaluate(model_dir, adapter, facts_path, out_path, bs=16, max_new=400):
    tok, model = load(model_dir, adapter)
    tok.padding_side = "left"
    model.eval()
    rows = [json.loads(l) for l in open(facts_path, encoding="utf-8")]
    res = []; t_total = 0.0; n_tok = 0
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        prompts = [tok.apply_chat_template(prompt_messages(x["facts"]), tokenize=False, add_generation_prompt=True) for x in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.cuda.synchronize(); t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize(); t_total += time.time() - t0
        gen = out[:, enc["input_ids"].shape[1]:]
        for x, g in zip(batch, gen):
            n_tok += int((g != tok.pad_token_id).sum())
            text = tok.decode(g, skip_special_tokens=True).strip()
            ok, probs = check_report(text, x["facts"])
            res.append({"id": x["id"], "report": text, "ok": ok, "problems": probs})
    with open(out_path, "w", encoding="utf-8") as fo:
        for r in res:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    reasons = Counter(p.split(":")[0] for r in res for p in r["problems"])
    summary = {"model": os.path.basename(model_dir.rstrip("/")), "adapter": adapter, "n": len(res),
               "pass_rate": round(sum(r["ok"] for r in res) / len(res), 3), "reasons": reasons.most_common(6),
               "sec_per_report_batched": round(t_total / len(res), 3), "tokens_per_sec": round(n_tok / t_total, 1)}
    print(json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
