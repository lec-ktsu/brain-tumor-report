"""所見文の分析 (6 章): 検査の合格率に加えて、項目の網羅、教師の文との似かた、学習データの丸写しを調べる

- 合格率: 検証 97 件と、学習側に同じ患者がいない 47 件
- 項目の網羅: 事実の一覧の数値のうち文に現れる割合、及ぶ部位のうち文に現れる割合、リング状の造影・正中線・
  病変の数への言及の有無 (検査は「誤り」を見るが、「書き漏れ」は一部の項目しか見ないため)
- 教師の文との似かた: 文字 n-gram (1〜4) の F 値 (chrF に相当、β = 1)
- 丸写し: 学習データの教師の文と完全に同じ文の数と、学習データの文との最大の似かた

使い方: python analyze_reports.py <出力の json>
"""
import json, os, re, sys
from collections import Counter
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from report_facts import _numbers

D = "D:/data/brain_tumor_report/"
OUTPUTS = {
    "teacher (DeepSeek)": D + "teacher_val_checked.jsonl",
    "TinySwallow-1.5B 学習前": D + "llm/TinySwallow-1.5B-Instruct_zeroshot_val.jsonl",
    "TinySwallow-1.5B 蒸留後": D + "llm/TinySwallow-1.5B-Instruct_lora_val.jsonl",
    "Sarashina2.2-3B 学習前": D + "llm/sarashina2.2-3b-instruct-v0.1_zeroshot_val.jsonl",
    "Sarashina2.2-3B 蒸留後": D + "llm/sarashina2.2-3b-instruct-v0.1_lora_val.jsonl",
}
NUM_KEYS = ["腫瘍全体の体積_mL", "造影域の体積_mL", "非造影域または壊死の体積_mL", "FLAIR高信号域の体積_mL",
            "頭尾方向の広がり_mm", "腫瘍中心部の最大径_mm", "腫瘍中心部の直交径_mm", "FLAIR高信号域を含む最大径_mm"]


def ngrams(s, n):
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyp, ref, nmax=4):
    ps, rs = [], []
    for n in range(1, nmax + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        m = sum((h & r).values())
        ps.append(m / max(sum(h.values()), 1)); rs.append(m / max(sum(r.values()), 1))
    p, r = np.mean(ps), np.mean(rs)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def coverage(text, f):
    nums = set(_numbers(re.sub(r"T[12]", "", text)))
    num_cov = np.mean([float(f[k]) in nums for k in NUM_KEYS if k in f])
    inv = f["及ぶ部位"] if isinstance(f["及ぶ部位"], list) else []
    inv_cov = np.mean([x in text for x in inv]) if inv else np.nan
    return dict(num=num_cov, involved=inv_cov, ring=("リング" in text), midline=("正中" in text),
                foci=(bool(re.search(r"\d+\s*(か所|カ所|個|箇所|病変|つ)|多発|複数|単発", text))))


def main(out_json):
    facts = {json.loads(l)["id"]: json.loads(l)["facts"] for l in open(D + "facts/facts_val.jsonl", encoding="utf-8")}
    teacher = {r["id"]: r["report"] for r in map(json.loads, open(OUTPUTS["teacher (DeepSeek)"], encoding="utf-8"))}
    train_texts = [json.loads(l)["report"] for l in open(D + "teacher_train_checked.jsonl", encoding="utf-8")]
    train_set = set(train_texts)
    clean = set(json.load(open(D + "duplicates.json"))["patient"]["val_clean"])
    leaked = set(json.load(open(D + "duplicates.json"))["exact"]["val_with_train_twin"])
    res = {}
    for name, path in OUTPUTS.items():
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if "ok" not in rows[0]:
            from report_facts import check_report
            for r in rows:
                r["ok"], r["problems"] = check_report(r["report"], facts[r["id"]])
        cov = [coverage(r["report"], facts[r["id"]]) for r in rows]
        sim = {r["id"]: chrf(r["report"], teacher[r["id"]]) for r in rows}
        st = dict(
            n=len(rows),
            pass_all97=round(float(np.mean([r["ok"] for r in rows])), 3),
            pass_clean47=round(float(np.mean([r["ok"] for r in rows if r["id"] in clean])), 3),
            length_median=int(np.median([len(r["report"]) for r in rows])),
            numbers_covered=round(float(np.mean([c["num"] for c in cov])), 3),
            involved_lobes_covered=round(float(np.nanmean([c["involved"] for c in cov])), 3),
            mentions_ring=round(float(np.mean([c["ring"] for c in cov])), 3),
            mentions_midline=round(float(np.mean([c["midline"] for c in cov])), 3),
            mentions_foci=round(float(np.mean([c["foci"] for c in cov])), 3),
        )
        if name != "teacher (DeepSeek)":
            st["chrF_vs_teacher_all97"] = round(float(np.mean(list(sim.values()))), 3)
            st["chrF_vs_teacher_clean47"] = round(float(np.mean([v for k, v in sim.items() if k in clean])), 3)
            st["chrF_vs_teacher_leaked37"] = round(float(np.mean([v for k, v in sim.items() if k in leaked])), 3)
            st["identical_to_teacher"] = int(sum(r["report"] == teacher[r["id"]] for r in rows))
            st["identical_to_train_text"] = int(sum(r["report"] in train_set for r in rows))
            # 学習データの文との最大の似かた (丸写しの度合い)。計算を軽くするため、同じ主座の部位の学習文に限る
            mx = []
            tr_rows = [json.loads(l) for l in open(D + "teacher_train_checked.jsonl", encoding="utf-8")]
            for r in rows[:30]:
                f = facts[r["id"]]
                cand = [t["report"] for t in tr_rows if t["facts"]["主座の部位"] == f["主座の部位"] and t["facts"]["部位_左右"] == f["部位_左右"]]
                mx.append(max(chrf(r["report"], c) for c in cand) if cand else np.nan)
            st["max_chrF_vs_train_first30"] = round(float(np.nanmean(mx)), 3)
        res[name] = st
        print(name, json.dumps(st, ensure_ascii=False))
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
