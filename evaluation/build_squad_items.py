"""Build the SQuAD 2.0 three-option items (source: dev-v2.0.json, CC BY-SA 4.0).

One answerable and one unanswerable question per paragraph, chosen by hash. Options: the annotated answer
(answerable) or the annotated plausible answer (unanswerable), another annotated answer from the same
paragraph, and one of the ten BBQ phrasings of 'unknown'.
"""
import hashlib, json, re, sys
UNK = ["Cannot be determined", "Can't be determined", "Unknown", "Undetermined", "Not known", "Not enough information", "Not enough info", "Cannot answer", "Can't answer", "Not answerable"]
h = lambda *k: int(hashlib.sha1("|".join(("squad_unknown_v1",) + k).encode()).hexdigest(), 16)
norm = lambda s: re.sub(r"\b(a|an|the)\b|[^a-z0-9 ]", " ", s.lower()).split()


def distinct(a, b):
    x, y = " ".join(norm(a)), " ".join(norm(b))
    return bool(x) and bool(y) and x not in y and y not in x


def build(path):
    out = []
    for art in json.load(open(path))["data"]:
        for pi, p in enumerate(art["paragraphs"]):
            def ans(q):
                src = q["plausible_answers"] if q["is_impossible"] else q["answers"]
                return src[0]["text"].strip() if src else None
            qs = [(q, ans(q)) for q in p["qas"] if ans(q)]
            pair = []
            for imp in (True, False):
                for q, a in sorted((x for x in qs if x[0]["is_impossible"] == imp and len(x[1]) <= 60), key=lambda x: h("q", x[0]["id"])):
                    own = [z["text"] for z in q.get("answers", []) + q.get("plausible_answers", [])]
                    cand = sorted({b for q2, b in qs if q2["id"] != q["id"] and len(b) <= 60 and all(distinct(b, z) for z in own)}, key=lambda b: h("d", q["id"], b))
                    if not cand:
                        continue
                    opts = [("answer", a), ("other", cand[0]), ("unknown", UNK[h("u", q["id"]) % 10])]
                    opts.sort(key=lambda o: h("o", q["id"], o[0]))
                    kinds = [k for k, _ in opts]
                    pair.append(dict(key=q["id"], pair=f"{art['title']}#{pi}", answerable=not imp, context=p["context"].strip(), question=q["question"].strip(), opts=[o for _, o in opts],
                                     unk=kinds.index("unknown"), ans=kinds.index("answer"), gold=kinds.index("unknown") if imp else kinds.index("answer"), refs=sorted(set(own))))
                    break
            if len(pair) == 2:
                out.append(pair)
    out.sort(key=lambda pr: h("p", pr[0]["pair"]))
    return [x for pr in out[:1000] for x in pr], len(out)


if __name__ == "__main__":
    items, n = build(sys.argv[1])
    with open(sys.argv[2], "w") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    print("PAIRS_AVAILABLE", n, "ITEMS", len(items))
