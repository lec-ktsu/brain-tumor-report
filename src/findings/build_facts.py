"""正解ラベルの構造化所見 (findings_gt.jsonl) から、所見文の教師データ用の「事実の一覧」を作る

- 分割は nnU-Net の分割 0 に合わせる (学習 387 / 検証 97)。検証の症例は所見文の評価にだけ使う。
- 学習の症例は、事実の一覧を少し変えた例 (左右の入れ替え、大きさの拡大縮小、位置の変更) を加えて件数と多様性を増やす。
  変えた例も事実どうしの整合 (体積と割合、径と体積の関係) は保つ。画像に対応しない架空の例である点に注意。

出力: facts_train.jsonl, facts_val.jsonl (各行 {"id", "case", "split", "augmented", "facts"})
"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from report_facts import make_facts

GT, SPLITS, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
N_AUG = int(sys.argv[4]) if len(sys.argv) > 4 else 3
rng = random.Random(0)

rows = {json.loads(l)["case"]: json.loads(l) for l in open(GT, encoding="utf-8")}
split = json.load(open(SPLITS))[0]


def augment(f):
    g = dict(f)
    if g.get("腫瘍") == "なし":
        return g
    if g["部位_左右"] in ("右", "左") and rng.random() < 0.5:
        g["部位_左右"] = "左" if g["部位_左右"] == "右" else "右"
    s = rng.uniform(0.4, 1.8)              # 体積の倍率。割合は変えない
    for k in ("腫瘍全体の体積_mL", "造影域の体積_mL", "非造影域または壊死の体積_mL", "FLAIR高信号域の体積_mL"):
        g[k] = round(g[k] * s, 1)
    r = s ** (1 / 3)                       # 長さの倍率
    for k in ("腫瘍中心部の最大径_mm", "腫瘍中心部の直交径_mm", "FLAIR高信号域を含む最大径_mm", "頭尾方向の広がり_mm"):
        if k in g:
            g[k] = max(1, int(round(g[k] * r)))
    if rng.random() < 0.3:  # 主座の部位を入れ替える (及ぶ部位は主座と重ならないように直す)
        g["主座の部位"] = rng.choice(["前頭葉", "側頭葉", "頭頂葉", "後頭葉", "島", "帯状回", "基底核"])
        if isinstance(g["及ぶ部位"], list):
            g["及ぶ部位"] = [x for x in g["及ぶ部位"] if x != g["主座の部位"]] or "なし"
    return g


os.makedirs(OUTDIR, exist_ok=True)
for name in ("train", "val"):
    out = []
    for c in split[name]:
        f = make_facts(rows[c])
        out.append({"id": c, "case": c, "split": name, "augmented": False, "facts": f})
        if name == "train":
            for j in range(N_AUG):
                out.append({"id": f"{c}_aug{j}", "case": c, "split": name, "augmented": True, "facts": augment(f)})
    with open(os.path.join(OUTDIR, f"facts_{name}.jsonl"), "w", encoding="utf-8") as fo:
        for o in out:
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(name, len(out))
