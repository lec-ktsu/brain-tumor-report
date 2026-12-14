"""既存の構造化所見 (JSONL) に脳葉の判定を足す。ラベル画像だけを読むので速い"""
import sys, os, json
from multiprocessing import Pool
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.dirname(__file__))
from lobes import load_atlas, lobes

IN, LAB_DIR, ATLAS, OUT = sys.argv[1:5]

def one(line):
    r = json.loads(line)
    if not r.get("tumor_present"):
        return r
    atl = load_atlas(ATLAS)
    lab = np.asarray(nib.load(os.path.join(LAB_DIR, r["case"] + ".nii.gz")).dataobj)
    wt, tc = lab > 0, (lab == 2) | (lab == 3)
    base = tc if tc.sum() > 0 else wt
    r["lobes"] = lobes(base, atl)
    r["lobes_whole_tumor"] = lobes(wt, atl, min_share=0.1)
    return r

if __name__ == "__main__":
    lines = open(IN, encoding="utf-8").read().splitlines()
    with Pool(3) as p:
        rows = p.map(one, lines, chunksize=8)
    with open(OUT, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows))
