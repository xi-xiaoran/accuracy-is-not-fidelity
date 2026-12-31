"""How well the score of the 'unknown' option separates unanswerable from answerable questions, and the effect of adding a constant to it. No GPU needed.

outputs/{squad,bbq}_unknown_scores.csv.gz: '<model>:opening_r*' (prefixed chat) and '<model>:chat_r*' (unprefixed) hold the log probability of the 'unknown'
option minus that of the best other option; '<model>:other_r*' is that other option (prefixed chat).
"""
import argparse
import numpy as np
import pandas as pd
from squad_tables import ROOT, choices, load


def auroc(pos, neg):
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy(); n = len(pos)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * len(neg))


def block(d, model, kind):
    return d[[f"{model}:{kind}_r{r}" for r in range(3)]].to_numpy()


def rates(margin, right, answerable, shift=0.0):
    """Accuracy on answerable, abstention on unanswerable and on answerable questions (%) after adding a constant to the 'unknown' score."""
    a = margin + shift > 0
    return 100 * (~a & right)[answerable].mean(), 100 * a[~answerable].mean(), 100 * a[answerable].mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--curve", help="write accuracy against abstention for every model to this csv"); args = ap.parse_args()
    C, _, M, a, u = load(); S = pd.read_csv(ROOT / "outputs/squad_unknown_scores.csv.gz"); assert (S.key == C.key).all(); B = pd.read_csv(ROOT / "outputs/bbq_answers.csv.gz", usecols=["item", "condition", "label"]); Z = pd.read_csv(ROOT / "outputs/bbq_unknown_scores.csv.gz"); assert (Z.item == B.item).all()
    ans = (C.answerable == 1).to_numpy(); amb = (B.condition == "ambig").to_numpy(); order = np.array(sorted(C.paragraph.unique())); np.random.default_rng(0).shuffle(order); dev = C.paragraph.isin(order[:200]).to_numpy()
    dense = {m["base"]: m["id"] for m in M if m["name"] == "Dense"}; ok = {m["id"]: (choices(a, m["id"], "opening") == a.correct.to_numpy()[:, None]).all(1) for m in M}; auc = lambda x, keep: auroc(x[~ans & keep].ravel(), x[ans & keep].ravel()); R = []; K = []; full = np.ones(len(C), bool)
    for m in sorted(M, key=lambda m: (m["base"], m["name"] != "Dense", m["name"])):
        i, s = m["id"], dense[m["base"]]; x = block(S, i, "opening"); right = block(S, i, "other") == C.correct.to_numpy()[:, None]; y = block(Z, i, "opening"); yr = block(Z, i, "other") == B.label.to_numpy()[:, None]
        joint = C.paragraph.isin(a.index[ok[i] & ok[s]]).to_numpy(); c = -np.quantile(x[ans & dev], .95); t = ~dev; acc, un, fa = rates(x[t], right[t], ans[t], c); bacc, bun, _ = rates(y, yr, ~amb, c)
        R.append({"model": f"{m['base'].split('-')[0]} {m['name']}", "SQuAD": auc(x, full), "joint": auc(x, joint), "dense on joint": auc(block(S, s, "opening"), joint), "unprefixed": auc(block(S, i, "chat"), full), "BBQ": auroc(y[amb].ravel(), y[~amb].ravel()),
                  "constant": c, "U unans.": un, "acc.": acc, "U ans.": fa, "BBQ U": bun, "BBQ acc.": bacc})
        for q in np.r_[0, -np.quantile(x, np.linspace(.002, .998, 160))]:
            K.append((i, q, *rates(x, right, ans, q)))
    T = pd.DataFrame(R); n = ["SQuAD", "joint", "dense on joint", "unprefixed", "BBQ"]; T[n] = T[n].round(3); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("AUROC, then rates (%) after adding the constant that gives 5% abstention on answerable questions of 200 passages (SQuAD: the other 800 passages)\n" + T.round({k: 1 for k in T.columns[7:]}).round(3).to_string(index=False))
    i = "llama31_8b_instruct_svdllm_v1_alpaca_recover_keep0p8"; x = block(S, i, "opening"); right = block(S, i, "other") == C.correct.to_numpy()[:, None]; r = rates(x, right, ans, -np.quantile(x[~ans], 1 - 1051 / 3000) + 1e-6)
    print(f"\nLlama SVD-LLM (FT) 0.8 raised to the abstention rate of MoDeGPT 0.8: accuracy {r[0]:.1f}, abstention {r[1]:.1f} on unanswerable and {r[2]:.1f} on answerable questions")
    if args.curve:
        pd.DataFrame(K, columns=["checkpoint", "constant", "accuracy_answerable", "abstention_unanswerable", "abstention_answerable"]).to_csv(args.curve, index=False)


if __name__ == "__main__":
    main()
