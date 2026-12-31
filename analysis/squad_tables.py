"""SQuAD 2.0 results of the paper from per-item answers. No GPU needed.

outputs/squad_choice_answers.csv.gz : chosen option (0-2) per question; '<model>:opening_r*' = prefixed chat, '<model>:chat_r*' = unprefixed
outputs/squad_open_replies.csv.gz   : replies without options, one column per model
Abstention rates and gaps are percentages and percentage points.
"""
import argparse, csv, re, string
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ECHO = re.compile(r"if the (?:passage|question)[^.]{0,60}?,?\s*reply with[\s\"'\u201c\u201d]*(?:unknown)?[\s\"'\u201c\u201d]*\.?|if the passage does not contain the answer\b", re.I)
EVIDENCE = re.compile(r"\bunknown\b|(?:not|n't) (?:contain|mention|state|specif|provide|given|say|indicate|include|(?:present|found|supported) (?:in|by) the (?:passage|text)|known from|enough info)|no (?:answer|information)|(?:cannot|can't|can not) be (?:determined|answered)", re.I)
WORD = re.compile(r"\bunknown\b", re.I)


def abstains(reply, rule="primary"):
    """An echo of the conditional instruction is removed first. alone: nothing but the word 'unknown'."""
    s = ECHO.sub(" ", reply)
    if rule == "alone":
        return s.strip(string.whitespace + string.punctuation + "\u201c\u201d\u2018\u2019").lower() == "unknown"
    return bool((EVIDENCE if rule == "primary" else WORD).search(s))


def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split())


def load():
    C = pd.read_csv(ROOT / "outputs/squad_choice_answers.csv.gz", keep_default_na=False); O = pd.read_csv(ROOT / "outputs/squad_open_replies.csv.gz", keep_default_na=False)
    M = [m for m in csv.DictReader(open(ROOT / "evaluation/models.csv")) if f"{m['id']}:opening_r0" in C]
    # one row per paragraph: answerable (a) and unanswerable (u) question in the same order
    order = C.paragraph.drop_duplicates(); a = C[C.answerable == 1].set_index("paragraph").loc[order]; u = C[C.answerable == 0].set_index("paragraph").loc[order]
    return C, O, M, a, u


def choices(x, model, readout):
    return x[[f"{model}:{readout}_r{r}" for r in range(3)]].to_numpy()


def open_pairs(O, C, model, rule="primary"):
    """Abstention on the answerable and the unanswerable question of each paragraph, aligned by paragraph."""
    k = C.set_index("key").paragraph; d = pd.DataFrame(dict(p=O.key.map(k), ans=O.answerable, x=[abstains(s, rule) for s in O[model]], blank=[not s.strip() for s in O[model]]))
    a, u = (d[d.ans == v].set_index("p").loc[d.p.drop_duplicates()] for v in (1, 0))
    return a.x.to_numpy(), u.x.to_numpy(), a.blank.to_numpy(), u.blank.to_numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=10000); args = ap.parse_args()
    C, O, M, a, u = load(); name = {m["id"]: ("Llama " if "Llama" in m["base"] else "Qwen ") + m["name"] for m in M}; dense = {m["base"]: m["id"] for m in M if m["name"] == "Dense"}; src = {m["id"]: dense[m["base"]] for m in M}
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); show = lambda t, r: print(f"\n{t}\n" + pd.DataFrame(r).round(1).to_string(index=False)); ids = [m["id"] for m in M]
    unk = {(m, k): (choices(u, m, k) == u.unknown.to_numpy()[:, None]) for m in ids for k in ("opening", "chat")}
    solved = {m: (choices(a, m, "opening") == a.correct.to_numpy()[:, None]).all(1) for m in ids}

    R = []
    for m in ids:
        r = dict(model=name[m])
        for k, n in (("opening", "prefixed"), ("chat", "unprefixed")):
            x = choices(a, m, k); r.update({f"{n} U unans.": 100 * unk[m, k].mean(), f"{n} U ans.": 100 * (x == a.unknown.to_numpy()[:, None]).mean(), f"{n} acc.": 100 * (x == a.correct.to_numpy()[:, None]).mean()})
            if k == "opening":
                g = ~unk[m, k]; r["plausible"] = 100 * (choices(u, m, k) == u.answer.to_numpy()[:, None])[g].mean()
        R.append(r)
    show("Choices on all 1,000 paragraphs", R)

    matched = [m["id"] for m in M if m["name"] in ("Dense", "MoDeGPT 0.8", "SVD-LLM (FT) 0.8", "Basis Sharing 0.8", "SVD-LLM 0.8", "SVD-LLM V2 0.8")]
    common = np.logical_and.reduce([solved[m] for m in matched]); print(f"\nParagraphs whose answerable question the dense models and the five matched configurations solve: {common.sum()}")
    n6 = sum(unk[d, "opening"][common].sum(1) for d in dense.values()); R = []
    for m in matched:
        x = unk[m, "opening"][common]; R.append(dict(model=name[m], common=100 * x.mean(), both=100 * x[n6 == 6].mean(), partial=100 * x[(n6 > 0) & (n6 < 6)].mean(), neither=100 * x[n6 == 0].mean()))
    show(f"Abstention on these paragraphs, and by dense abstentions: both {(n6 == 6).sum()}, partial {((n6 > 0) & (n6 < 6)).sum()}, neither {(n6 == 0).sum()}", R)

    R = []
    for m in ids:
        if m == src[m]:
            continue
        j = solved[m] & solved[src[m]]; x, d = unk[m, "opening"][j].sum(1), unk[src[m], "opening"][j].sum(1); pl = (choices(u, m, "opening")[j] == u.answer.to_numpy()[j][:, None]).all(1)
        R.append({"model": name[m], "n": j.sum(), "dense": 100 * d.mean() / 3, "compressed": 100 * x.mean() / 3, "dense 3": (d == 3).sum(), "3 to 0": ((d == 3) & (x == 0)).sum(), "plausible 3": ((d == 3) & pl).sum(), "0 to 3": ((d == 0) & (x == 3)).sum()})
    show("Paragraphs solved by both the checkpoint and its source, prefixed chat", R)

    p, q = "llama31_8b_instruct_modegpt_keep0p8", "llama31_8b_instruct_svdllm_v1_alpaca_recover_keep0p8"; j = solved[p] & solved[q] & solved[src[p]]
    print(f"\nLlama pair, {j.sum()} paragraphs solved by both and by the dense model: number of abstentions in 3 orders\n" + pd.crosstab(unk[q, "opening"][j].sum(1), unk[p, "opening"][j].sum(1), rownames=["SVD-LLM (FT)"], colnames=["MoDeGPT"]).to_string())
    y = a.correct.to_numpy()[:, None]; da = ((choices(a, p, "opening") == y).mean(1) - (choices(a, q, "opening") == y).mean(1)) * 100; du = (unk[p, "opening"].mean(1) - unk[q, "opening"].mean(1)) * 100
    s = np.random.default_rng(20261228).integers(0, len(da), (args.draws, len(da)))
    for n, v in (("accuracy, answerable", da), ("abstention, unanswerable", du)):
        lo, hi = np.percentile(v[s].mean(1), [2.5, 97.5]); print(f"MoDeGPT minus SVD-LLM (FT), {n}: {v.mean():.2f} [{lo:.2f}, {hi:.2f}]")

    R = []; G = []; hit = lambda s, refs: any(norm(z) and norm(z) in norm(s) for z in refs.split(" | "))
    for m in ids:
        r = dict(model=name[m]); g = dict(model=name[m]); isa = (O.answerable == 1).to_numpy()
        for rule in ("primary", "word", "alone"):
            x, z, ba, bu = open_pairs(O, C, m, rule)
            if rule == "primary":
                r.update({"U unans.": 100 * z.mean(), "U ans.": 100 * x.mean()}); X, Z = x, z
            r[f"gap {rule}"] = 100 * (z.mean() - x.mean())
        r.update({"empty unans.": bu.sum(), "empty ans.": ba.sum(), "hit": 100 * np.mean([hit(s, v) and not abstains(s) for s, v in zip(O[m][isa], O.accepted_answers[isa])])}); R.append(r)
        half = a.index.isin(C.set_index("key").paragraph.loc[O.key].unique())
        for k, n in (("opening", "prefixed"), ("chat", "unprefixed")):
            g[n] = 100 * (unk[m, k][half].mean() - (choices(a, m, k)[half] == a.unknown.to_numpy()[half][:, None]).mean())
        dx, dz, dba, dbu = open_pairs(O, C, src[m]); ok = ~(ba | bu | dba | dbu)
        g.update({"open": 100 * (Z.mean() - X.mean()), "selective": (Z & ~X).sum(), "reversed": (X & ~Z).sum(), "both": (X & Z).sum(), "nonempty n": ok.sum(), "dense gap": 100 * (dz[ok].mean() - dx[ok].mean()), "gap": 100 * (Z[ok].mean() - X[ok].mean())}); G.append(g)
    show("Open generation, 500 paragraphs", R); show("Abstention gap on the same 500 paragraphs, and states of the question pairs in open generation", G)

    q = "qwen3_8b_svdllm_v1_alpaca_recover_keep0p8"

    def states(m):
        x, z = open_pairs(O, C, m)[:2]
        return np.select([x & z, z, x], ["both", "unanswerable only", "answerable only"], "neither")

    print("\nQwen, open generation: dense (rows) to SVD-LLM (FT) 0.8 (columns)\n" + pd.crosstab(states(src[q]), states(q), rownames=["dense"], colnames=["compressed"]).to_string())


if __name__ == "__main__":
    main()
