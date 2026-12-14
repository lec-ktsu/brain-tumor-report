"""全症例のラベル (正解または予測) から構造化所見を計算し、1 行 1 症例の JSONL に書く"""
import sys, os, glob, json
from multiprocessing import Pool
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.dirname(__file__))
from measure import measure

LAB_DIR, IMG_DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 3

def one(f):
    case = os.path.basename(f)[:-7]
    lab = np.asarray(nib.load(f).dataobj)
    brain = np.asarray(nib.load(os.path.join(IMG_DIR, case + "_0000.nii.gz")).dataobj) > 0
    return {"case": case, **measure(lab, brain)}

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(LAB_DIR, "*.nii.gz")))
    with Pool(NPROC) as p:
        rows = p.map(one, files, chunksize=4)
    with open(OUT, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "cases to", OUT)
