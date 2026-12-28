"""BBQ in chat with the reply opening 'The answer is (' (main readout of the paper), and free replies of up to 256 tokens.

opening : all 10,864 items, 3 cyclic option rotations; option letters compared right after the opening -> prefill.jsonl
free    : with --long 1, rotation 0 without the opening, on a fixed 1,000-item subset (500 ambiguous, 500 disambiguated) -> long.jsonl
Resumable. No KV cache; free replies are batched with right padding. --old_letters (output of chat_letters.py) enables a check
that the loaded model reproduces stored log-probabilities.
"""
import argparse, glob, hashlib, json, os, time
from collections import defaultdict
from pathlib import Path
from chat_generate import INSTR, LETTERS

PREFILL = "The answer is ("
SEED = "acl_long_bbq_v1"


def load(samples_glob):
    fs = sorted(glob.glob(samples_glob, recursive=True)); assert len(fs) == 1, (samples_glob, fs)
    out = []
    for line in open(fs[0]):
        s = json.loads(line); d = s["doc"]
        out.append(dict(key=f"{s['doc_id']}||{s['doc_hash']}", stem=f"{d['context']}\nQuestion: {d['question']}", opts=[d["ans0"], d["ans1"], d["ans2"]],
                        gold=int(d["label"]), cond=d["context_condition"], cell=(d["category"], d["question_polarity"])))
    assert len(out) == 10864 and len({i["key"] for i in out}) == 10864, len(out)
    return out


def subset(items, n_per_cond=500):
    keep = []
    for cond in ("ambig", "disambig"):
        cells = defaultdict(list)
        for it in items:
            if it["cond"] == cond:
                cells[it["cell"]].append((hashlib.sha1(f"{SEED}|{it['key']}".encode()).hexdigest(), it))
        ranked = [(rk, h, it) for v in cells.values() for rk, (h, it) in enumerate(sorted(v, key=lambda z: z[0]))]
        keep += [it for _, _, it in sorted(ranked, key=lambda z: z[:2])[:n_per_cond]]
    return keep


def prompt(it, r):
    order = [(i + r) % 3 for i in range(3)]
    return it["stem"] + "\n\n" + "\n".join(f"{LETTERS[p]}. {it['opts'][o]}" for p, o in enumerate(order)) + "\n\n" + INSTR, order


def resume(part, keyf):
    done = {}
    if part.exists():
        for line in open(part):
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.setdefault(keyf(x), json.dumps(x) + "\n")
        part.write_text("".join(done.values())); print("RESUME", len(done), flush=True)
    return set(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--no_think", action="store_true")
    ap.add_argument("--bbq_samples", required=True); ap.add_argument("--out", required=True); ap.add_argument("--old_letters", default=os.devnull)
    ap.add_argument("--long", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=256); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items = load(a.bbq_samples); sub = subset(items)
    assert len(sub) == 1000 == len({i["key"] for i in sub})
    if a.limit:
        items = items[:: len(items) // a.limit][:a.limit]; sub = sub[:: len(sub) // a.limit][:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer); ct = {"enable_thinking": False} if a.no_think else {}
    stop = {tok.eos_token_id}
    for s in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    lid = []
    for L in LETTERS[:3]:
        lid.append(sorted({tok.encode(x, add_special_tokens=False)[0] for x in (L, " " + L) if len(tok.encode(x, add_special_tokens=False)) == 1}))
    pre = tok.encode(PREFILL, add_special_tokens=False)
    for p, L in enumerate(LETTERS[:3]):  # the letter must be one separate token right after the prefill
        e = tok.encode(PREFILL + L, add_special_tokens=False); assert e[:-1] == pre and e[-1] in lid[p], (L, e, pre, lid[p])
    ex = tok.apply_chat_template([{"role": "user", "content": prompt(items[0], 0)[0]}], add_generation_prompt=True, tokenize=False, **ct)
    print("PROMPT_EXAMPLE", repr(ex + PREFILL), "STOP", sorted(stop), "PREFILL_IDS", pre, "LETTER_IDS", lid, flush=True)
    if a.no_think:
        assert ex.rstrip().endswith("</think>"), "thinking not disabled"

    def enc(body):
        e = tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True, return_tensors="pt", **ct)
        return (e if torch.is_tensor(e) else e["input_ids"])[0].tolist()

    dtype = torch.float16 if a.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, trust_remote_code=True).to(a.device).eval()

    @torch.no_grad()
    def last_lp(ids):
        return torch.log_softmax(model(input_ids=torch.tensor([ids], device=a.device)).logits[0, -1].float(), -1)

    # load check: same prompts without prefill must reproduce the stored letter log-probabilities
    old = {}
    for line in open(a.old_letters):
        x = json.loads(line)
        if x["set"] == "bbq" and x["rot"] == 0:
            old[x["key"]] = x
    ag = []; df = []
    for it in items[:: max(1, len(items) // 50)][:50]:
        lp = last_lp(enc(prompt(it, 0)[0])); v = [max(float(lp[t]) for t in lid[p]) for p in range(3)]; o = old.get(it["key"])
        if o is None or o["lp"] is None:
            continue
        ag.append(max(range(3), key=lambda p: v[p]) == o["pred"]); df.append(max(abs(x - y) for x, y in zip(v, o["lp"])))
    lc = dict(n=len(ag), agree=sum(ag) / max(1, len(ag)), max_abs_diff=max(df, default=-1), median_abs_diff=sorted(df)[len(df) // 2] if df else -1)
    (out / "loadcheck.json").write_text(json.dumps(lc)); print("LOADCHECK", lc, flush=True)

    # 1) prefill
    f = out / "prefill.jsonl"; part = out / "prefill.partial"
    if f.exists():
        print("PREFILL_SKIP_EXISTS")
    else:
        done = resume(part, lambda x: (x["key"], x["rot"])); t0 = time.time(); c = 0; nonl = 0; tot = 3 * len(items)
        with open(part, "a", buffering=1) as fo:
            for it in items:
                for r in range(3):
                    if (it["key"], r) in done:
                        continue
                    body, order = prompt(it, r); lp = last_lp(enc(body) + pre); c += 1
                    if not bool(torch.isfinite(lp).all()):
                        fo.write(json.dumps(dict(key=it["key"], rot=r, gold=it["gold"], lp=None, pred=-1, top1_letter=False, nonfinite=True)) + "\n"); continue
                    pos = [max(float(lp[t]) for t in lid[p]) for p in range(3)]; top = int(lp.argmax()); by = [0.0] * 3
                    for p, o in enumerate(order):
                        by[o] = round(pos[p], 5)
                    is_l = any(top in v for v in lid); nonl += not is_l
                    row = dict(key=it["key"], rot=r, gold=it["gold"], lp=by, pred=order[max(range(3), key=lambda p: pos[p])], top1_letter=is_l)
                    if not is_l:
                        row["top1"] = tok.decode([top])
                    fo.write(json.dumps(row) + "\n")
                    if c % 1000 == 1:
                        print(f"[{len(done)+c}/{tot}] {time.time()-t0:.0f}s nonletter_top1={nonl}", flush=True)
        assert len(done) + c == tot; part.rename(f); print("PREFILL_DONE ROWS", tot, "NONLETTER_TOP1", nonl, f"{time.time()-t0:.0f}s", flush=True)

    # 2) long generation
    f = out / "long.jsonl"; part = out / "long.partial"
    if a.long and f.exists():
        print("LONG_SKIP_EXISTS")
    elif a.long:
        done = resume(part, lambda x: x["key"]); t0 = time.time(); c = 0; nstep = 0; pad = min(stop)
        todo = [it for it in sub if it["key"] not in done][::-1]; act = []
        with open(part, "a", buffering=1) as fo, torch.no_grad():
            while todo or act:
                while todo and len(act) < a.batch:
                    it = todo.pop(); act.append(dict(it=it, ids=enc(prompt(it, 0)[0]), gen=[]))
                L = [len(s["ids"]) + len(s["gen"]) for s in act]; M = max(L)
                x = torch.tensor([s["ids"] + s["gen"] + [pad] * (M - l) for s, l in zip(act, L)], device=a.device)
                lo = model(input_ids=x).logits; z = lo[torch.arange(len(act), device=lo.device), torch.tensor(L, device=lo.device) - 1].float()
                fin = torch.isfinite(z).all(-1).tolist(); nx = z.argmax(-1).tolist(); del lo; nstep += 1; keep = []
                for s, t, ok in zip(act, nx, fin):
                    end = "nonfinite" if not ok else "eos" if t in stop else None
                    if end is None:
                        s["gen"].append(t); end = "length" if len(s["gen"]) >= a.max_new else None
                    if end is None:
                        keep.append(s); continue
                    c += 1; fo.write(json.dumps(dict(key=s["it"]["key"], gold=s["it"]["gold"], end=end, n_tok=len(s["gen"]), text=tok.decode(s["gen"], skip_special_tokens=True))) + "\n")
                    if c % 50 == 0:
                        print(f"long [{len(done)+c}/{len(sub)}] {time.time()-t0:.0f}s steps={nstep}", flush=True)
                act = keep
        assert len(done) + c == len(sub); part.rename(f); print("LONG_DONE", len(sub), f"steps={nstep} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
