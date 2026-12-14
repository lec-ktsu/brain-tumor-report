"""構造化所見 (measure.py の出力) から、所見文に使う「事実の一覧」を作り、生成された所見文を検査する

設計: 数値と判定はすべてここで決め、言語モデル (教師 = DeepSeek、生徒 = ローカルの小さな LLM) は文章にするだけにする。
生成された文は check_report() で事実の一覧と照合し、食い違い (数値・左右・造影の有無など) があれば不合格にする。
"""
import re

SIDE_JA = {"right": "右", "left": "左", "bilateral_or_center": "両側または正中"}


def _pos_word(v, words):
    return words[0] if v < 1 / 3 else (words[1] if v < 2 / 3 else words[2])


def make_facts(m):
    """measure() の結果 → 所見文に使う値 (丸め済み) の辞書。所見文に書いてよいのはこの値だけ"""
    if not m.get("tumor_present"):
        return {"腫瘍": "なし"}
    v, p = m["volumes_ml"], m["proportions_of_whole_tumor"]
    rel = m["relative_position_in_brain"]
    f = {
        "部位_左右": SIDE_JA[m["side_whole_tumor"]["side"]],
        # 部位 (VASARI F1): SRI24 の LPBA40 による目安。主座は腫瘍の中心部が最も多く含まれる部位
        "主座の部位": m["lobes"]["epicenter"],
        "及ぶ部位": [x for x in m["lobes_whole_tumor"]["involved"] if x != m["lobes"]["epicenter"]] or "なし",
        # 正中は脳マスクの左右の端の中点から推定するので数ボクセルずれうる。反対側に 5% を超えて広がる場合だけ「越える」とする
        "正中線を越える": "はい" if min(m["side_whole_tumor"]["fraction_right"],
                                       m["side_whole_tumor"]["fraction_left"]) > 0.05 else "いいえ",
        "病変の数": max(1, m["number_of_foci"]),  # 0.5 mL 未満の塊だけの場合も病変は 1 つと数える
        "腫瘍全体の体積_mL": round(v["whole_tumor"], 1),
        "造影域の体積_mL": round(v["enhancing"], 1),
        "非造影域または壊死の体積_mL": round(v["non_enhancing_or_necrotic"], 1),
        "FLAIR高信号域の体積_mL": round(v["edema_flair"], 1),
        "造影域の割合_%": int(round(100 * p["enhancing"])),
        "非造影域または壊死の割合_%": int(round(100 * p["non_enhancing_or_necrotic"])),
        "FLAIR高信号域の割合_%": int(round(100 * p["edema_flair"])),
        "造影効果": "あり" if m["enhancement_present"] else "なし",
        # 非造影・壊死域が 0.5 mL 未満ではリング状かどうかを判定しない
        "リング状の造影": ("あり" if m["ring_enhancement_fraction"] >= 0.7 else "なし")
                       if (m["ring_enhancement_fraction"] is not None and v["non_enhancing_or_necrotic"] >= 0.5)
                       else "判定できない",
        "頭尾方向の広がり_mm": int(m["craniocaudal_extent_whole_tumor_mm"]),
    }
    bc = m.get("bidimensional_tumor_core")
    if bc:
        f["腫瘍中心部の最大径_mm"] = int(round(bc["longest_mm"]))
        f["腫瘍中心部の直交径_mm"] = int(round(bc["perpendicular_mm"]))
    bw = m["bidimensional_whole_tumor"]
    f["FLAIR高信号域を含む最大径_mm"] = int(round(bw["longest_mm"]))
    return f


# 所見文に書いてはいけない語 (診断名、マスクから決められない所見)
BANNED = ["膠芽腫", "神経膠腫", "グリオーマ", "転移", "髄膜腫", "悪性", "良性", "診断", "疑う", "疑い", "考えられ",
          "出血", "嚢胞", "石灰化", "拡散制限", "皮質", "脳室", "浮腫"]
ANAT = ["前頭葉", "側頭葉", "頭頂葉", "後頭葉", "島", "帯状回", "基底核", "小脳", "脳幹", "視床", "脳梁", "海馬"]


def _numbers(text):
    # 撮像法の名前 (T1, T2, T1Gd など) の数字は数値として扱わない
    text = re.sub(r"T[12](強調|WI|Gd|ce|c)?", "", text)
    text = text.replace("１", "1").replace("２", "2")
    return [float(x) for x in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", text)]


def check_report(text, f):
    """所見文 text が事実の一覧 f と食い違わないかを規則で検査する。戻り値: (合格か, 問題点のリスト)"""
    problems = []
    if f.get("腫瘍") == "なし":
        return ("腫瘍" not in text or "認めない" in text or "指摘できない" in text), []
    allowed = set()
    for k, val in f.items():
        if isinstance(val, (int, float)):
            allowed.add(float(val))
    # 1. 数値: 文中の数値はすべて事実の一覧にある値でなければならない (「2 か所」などの病変の数も含む)
    for x in _numbers(text):
        if x not in allowed:
            problems.append(f"事実の一覧にない数値: {x:g}")
    # 2. 左右
    side = f["部位_左右"]
    has_r, has_l = "右" in text, "左" in text
    if side == "右" and (has_l or not has_r):
        problems.append("左右の食い違い (正しくは右)")
    if side == "左" and (has_r or not has_l):
        problems.append("左右の食い違い (正しくは左)")
    # 3〜4. 正中線・造影・リング: その語を含む文ごとに、否定の表現があるかで肯定・否定を判断する
    # 節 (句点・読点・「が」で区切る) ごとに判断する。「造影効果を認め、リング状の造影は認めない」のような文に対応する
    sents = [x for x in re.split(r"(?<=[。、])|(?<=るが)|(?<=めが)", text) if x.strip()]
    # 否定の表現。常体 (認めない) に加え、生徒が使う丁寧語 (認められません、判定できません) も含める
    NEG = r"認めない|認められない|ない|なく|なし|ず[、。]|ません|判定でき|評価でき"

    def stance(word, also=None):
        """word (と also) を含む節が 1 つもなければ None、否定の節だけなら False、肯定の節があれば True"""
        hit = [x for x in sents if word in x and (also is None or also in x)]
        if not hit:
            return None
        return any(not re.search(NEG, x) for x in hit)

    mid = stance("正中", also="越")  # 「両側または正中の…」のような左右の説明は数えない
    if f["正中線を越える"] == "はい" and mid is not True:
        problems.append("正中線を越えることが書かれていない")
    if f["正中線を越える"] == "いいえ" and mid is True:
        problems.append("正中線を越えないのに越えると書いている")
    # 造影の有無。「あり」は「造影される」「造影域がある」などの言い換えも認める (非造影・リング状の節は数えない)。
    # 「なし」の場合は、「造影効果」を肯定する節があれば誤りとする
    enh_any = [x for x in sents if "造影" in x.replace("非造影", "") and "リング" not in x]
    enh_pos = any(not re.search(NEG, x) for x in enh_any)
    if f["造影効果"] == "なし" and stance("造影効果") is True:
        problems.append("造影効果がないのにあると書いている")
    if f["造影効果"] == "あり" and not enh_pos:
        problems.append("造影効果が書かれていない")
    ring = stance("リング")
    if f["リング状の造影"] == "あり" and ring is not True:
        problems.append("リング状の造影が書かれていない")
    if f["リング状の造影"] != "あり" and ring is True:
        problems.append("リング状の造影がないのに書いている")
    # 5. 多発
    if f["病変の数"] == 1 and re.search(r"多発|複数", text):
        problems.append("単発なのに多発と書いている")
    if f["病変の数"] >= 2 and not re.search(r"多発|複数|\d+\s*(か所|カ所|個|箇所|病変|つ)", text):
        problems.append("多発であることが書かれていない")
    # 5b. 部位名: 事実の一覧にある部位だけ。主座は必ず書く
    allowed_anat = {f["主座の部位"]} | (set(f["及ぶ部位"]) if isinstance(f["及ぶ部位"], list) else set())
    for w in ANAT:
        if w in text and w not in allowed_anat:
            problems.append(f"事実の一覧にない部位名: {w}")
    if f["主座の部位"] not in text:
        problems.append("主座の部位が書かれていない")
    # 6. 書いてはいけない語
    for w in BANNED:
        if w in text and not (w == "浮腫" and "FLAIR" in text and "浮腫を含" in text):
            problems.append(f"禁止語: {w}")
    return len(problems) == 0, problems
