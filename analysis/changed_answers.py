"""Changed answers between a dense and a compressed model from lm-eval sample files (Appendix C).

Usage: python changed_answers.py --dense DIR --compressed DIR [--tasks boolq arc_easy ...]
The answer is the option with the highest log-likelihood per character. Examples are sorted by str(doc_id); the first 128 are
set aside and up to 512 of the following ones are evaluated.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

TASKS = ["boolq", "arc_easy", "arc_challenge", "openbookqa", "winogrande", "piqa", "hellaswag"]


def read(d, task):
    fs = sorted(glob.glob(str(Path(d) / f"**/samples_{task}_*.jsonl"), recursive=True))
    assert len(fs) == 1, (d, task, fs); out = {}
    for line in open(fs[0]):
        s = json.loads(line); ar = s["arguments"]; ks = sorted(ar, key=lambda k: int(k.split("_")[-1]))
        cont = [ar[k]["arg_1"].strip() for k in ks]; ll = np.array([float(x[0]) for x in s["filtered_resps"]])
        gold = int(s["doc"]["answer"]) - 1 if task == "winogrande" else int(s["target"])  # WinoGrande stores the gold option in the document
        out[(str(s["doc_id"]), s["doc_hash"])] = (int(np.argmax(ll / np.array([max(1, len(c)) for c in cont]))), gold, len(cont))
    return out


def rates(dense, comp, gold):
    dense, comp, gold = map(np.asarray, (dense, comp, gold)); a, b, f = dense == gold, comp == gold, dense != comp
    r = dict(accuracy_change=b.mean() - a.mean(), changed=f.mean(), lost=(a & ~b).mean(), gained=(~a & b).mean(), wrong_to_wrong=(f & ~a & ~b).mean())
    r["hidden"] = r["changed"] - abs(r["accuracy_change"]); return {k: 100 * float(v) for k, v in r.items()}


def pairs(dense_dir, comp_dir, tasks, skip=128, n=640):
    D, C, G = [], [], []
    for t in tasks:
        x, y = read(dense_dir, t), read(comp_dir, t)
        for k in sorted(k for k in x if k in y and x[k][2] == y[k][2])[skip:n]:
            D.append(x[k][0]); C.append(y[k][0]); G.append(x[k][1])
    return D, C, G


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dense", required=True); ap.add_argument("--compressed", required=True); ap.add_argument("--tasks", nargs="+", default=TASKS)
    a = ap.parse_args(); D, C, G = pairs(a.dense, a.compressed, a.tasks); print("n", len(D), {k: round(v, 2) for k, v in rates(D, C, G).items()})
