"""教師 (DeepSeek API) に、事実の一覧から日本語の所見文を書かせ、規則の検査に合格した文だけを保存する

系列レベルの知識蒸留 (Kim & Rush 2016) の学習データを作る。API の教師では確率分布を使えないので、
教師の出力そのものを生徒の正解にする (ブラックボックス蒸留)。検査に落ちた文は捨てて引き直す (最大 3 回)。

送るのは公開データ (MSD Task01) から計算した数値の一覧だけで、画像は送らない。
API キーは brain_tumor_report/.env の DEEPSEEK_API_KEY から読む (画面・ログには出さない)。
出力は JSONL に追記し、すでにある ID は飛ばす (途中で止めても再開できる。同じ入力に二重に課金しない)。

使い方: python teacher_deepseek.py <facts の JSONL> <出力 JSONL> [--limit N] [--workers 8]
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(__file__))
from report_facts import check_report

MODEL = "deepseek-flash"
URL = "https://api.deepseek.com/chat/completions"

SYSTEM = """あなたは脳 MRI の読影レポートを書く放射線科医の補助をする文章作成係です。
与えられた「事実の一覧」(JSON) だけを使って、日本語の画像所見を書いてください。

守ること:
- 事実の一覧にない情報 (診断名、一覧にない解剖学的な部位名、出血・嚢胞・石灰化・拡散制限・皮質や脳室への進展など) は書かない。
- 数値は事実の一覧の値をそのまま使う (丸め直さない、単位は mL と mm)。一覧にない数値 (計算した値を含む) は書かない。
- 「浮腫」とは書かず、「FLAIR 高信号域」と書く。
- 部位は「右側頭葉を主座とし、島に及ぶ」のように、左右と「主座の部位」「及ぶ部位」の値で書く。左右が「両側または正中」の場合はそう書く。部位はアトラスによる目安なので断定しすぎない。
- 造影効果、リング状の造影、病変の数、正中線を越えるかどうかは、一覧の値に従って書く。「なし」の項目は「認めない」と書くか、触れない。
- 撮像法の名前は「造影 T1 強調像」「FLAIR 像」程度にとどめる。
- 文体は常体 (である調) の簡潔な所見文で、3〜6 文。前置き、見出し、箇条書き、診断や推奨は書かない。所見の本文だけを出力する。"""


def load_key(env_path):
    for line in open(env_path, encoding="utf-8-sig"):
        k, _, v = line.strip().partition("=")
        if k == "DEEPSEEK_API_KEY":
            return v.strip()
    raise RuntimeError("DEEPSEEK_API_KEY not found")


def call(key, facts, temperature):
    body = {"model": MODEL, "temperature": temperature, "max_tokens": 600, "thinking": {"type": "disabled"},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "事実の一覧:\n" + json.dumps(facts, ensure_ascii=False, indent=1)}]}
    for attempt in range(5):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=120)
            if r.status_code == 200:
                d = r.json()
                return d["choices"][0]["message"]["content"].strip(), d.get("usage", {})
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError("API call failed repeatedly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("facts_jsonl"); ap.add_argument("out_jsonl")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.3); ap.add_argument("--max_tries", type=int, default=3)
    a = ap.parse_args()
    key = load_key(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    items = [json.loads(l) for l in open(a.facts_jsonl, encoding="utf-8")]
    done = set()
    if os.path.exists(a.out_jsonl):
        done = {json.loads(l)["id"] for l in open(a.out_jsonl, encoding="utf-8")}
    todo = [it for it in items if it["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    lock = threading.Lock()
    tok = {"prompt": 0, "completion": 0}
    stats = {"ok": 0, "ng": 0}

    def work(it):
        tries = []
        for t in range(a.max_tries):
            text, usage = call(key, it["facts"], a.temperature)
            ok, probs = check_report(text, it["facts"])
            tries.append({"text": text, "ok": ok, "problems": probs})
            with lock:
                tok["prompt"] += usage.get("prompt_tokens", 0); tok["completion"] += usage.get("completion_tokens", 0)
            if ok:
                break
        rec = {"id": it["id"], "facts": it["facts"], "report": tries[-1]["text"] if tries[-1]["ok"] else None,
               "n_tries": len(tries), "rejected": [x for x in tries if not x["ok"]], "model": MODEL}
        with lock:
            stats["ok" if rec["report"] else "ng"] += 1
            with open(a.out_jsonl, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(json.dumps({"processed": len(todo), **stats, "tokens": tok}, ensure_ascii=False))


if __name__ == "__main__":
    main()
