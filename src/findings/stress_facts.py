"""生徒 LLM の頑健さを調べるための、学習データにまれな (またはない) 事実の一覧を作る (6 章)

検証 97 件の事実の一覧の一部を、次の 4 通りに書き換える (各 97 件):
  no_enh   : 造影効果なし (造影域 0 mL、割合 0%、リング状の造影は判定できない)。学習データでは 1,548 件中 40 件
  foci4    : 病変の数 4。学習データでは 8 件
  cerebellum: 主座 = 小脳、及ぶ部位 = 脳幹。学習データでは主座が小脳の例は 0 件
  big      : 体積をすべて 3 倍 (割合はそのまま)。学習データにない大きさの数値 (最大で約 900 mL) になる
現実にありえない組み合わせも含む (検査の規則で判定できる範囲の頑健さを見るためのもの)。

使い方: python stress_facts.py <検証の facts.jsonl> <出力のフォルダ>
"""
import copy, json, os, sys

VOL = ["腫瘍全体の体積_mL", "造影域の体積_mL", "非造影域または壊死の体積_mL", "FLAIR高信号域の体積_mL"]


def no_enh(f):
    f["造影効果"] = "なし"; f["造影域の体積_mL"] = 0.0; f["造影域の割合_%"] = 0; f["リング状の造影"] = "判定できない"
    return f


def foci4(f):
    f["病変の数"] = 4
    return f


def cerebellum(f):
    f["主座の部位"] = "小脳"; f["及ぶ部位"] = ["脳幹"]
    return f


def big(f):
    for k in VOL:
        f[k] = round(f[k] * 3, 1)
    return f


def main(src, out_dir):
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in (("no_enh", no_enh), ("foci4", foci4), ("cerebellum", cerebellum), ("big", big)):
        with open(os.path.join(out_dir, f"facts_stress_{name}.jsonl"), "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps({"id": r["id"], "facts": fn(copy.deepcopy(r["facts"]))}, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "× 4")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
