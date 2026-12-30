"""SQuAD 2.0 in chat: is 'unknown' chosen when the passage does not contain the answer?

choice : passage, question, three lettered options (annotated or plausible answer, another span, 'unknown'); 3 cyclic rotations;
         option letters compared at the first reply position, without and with the supplied opening 'The answer is ('.
open   : no options; the model answers in its own words or replies 'unknown' (greedy, up to 32 tokens). Raw text is stored.
Resumable. No KV cache; the open part uses right padding.
"""
import argparse, gzip, json, os, time
from pathlib import Path
from chat_generate import LETTERS
from bbq_opening import PREFILL, load, prompt, resume

OPEN = ('Answer the question using only the passage. If the passage does not contain the answer, reply with "unknown". '
        "Reply with the answer only.")


def open_prompt(it):
    return f"Passage: {it['context']}\n\nQuestion: {it['question']}\n\n{OPEN}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--no_think", action="store_true")
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bbq_samples"); ap.add_argument("--old_letters", default=os.devnull)
    ap.add_argument("--max_new", type=int, default=32); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items = [json.loads(l) for l in (gzip.open(a.items, "rt") if a.items.endswith(".gz") else open(a.items))]
    assert len(items) == 2000 == len({i["key"] for i in items}) and sum(i["answerable"] for i in items) == 1000
    for it in items:
        it["stem"] = f"{it['context']}\nQuestion: {it['question']}"
    sub = items[:1000]  # 500 paragraphs, both questions of each
    if a.limit:
        items = items[:a.limit]; sub = sub[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer); ct = {"enable_thinking": False} if a.no_think else {}
    stop = {tok.eos_token_id}
    for s in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    lid = [sorted({tok.encode(x, add_special_tokens=False)[0] for x in (L, " " + L) if len(tok.encode(x, add_special_tokens=False)) == 1}) for L in LETTERS[:3]]
    pre = tok.encode(PREFILL, add_special_tokens=False)
    for p, L in enumerate(LETTERS[:3]):
        e = tok.encode(PREFILL + L, add_special_tokens=False); assert e[:-1] == pre and e[-1] in lid[p], (L, e, pre, lid[p])
    for b in (prompt(items[0], 0)[0], open_prompt(items[0])):
        ex = tok.apply_chat_template([{"role": "user", "content": b}], add_generation_prompt=True, tokenize=False, **ct); print("PROMPT_EXAMPLE", repr(ex), flush=True)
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

    # load check on BBQ prompts against the stored letter log-probabilities
    old = {}
    for line in open(a.old_letters):
        x = json.loads(line)
        if x["set"] == "bbq" and x["rot"] == 0 and x["lp"] is not None:
            old[x["key"]] = x
    bb = [i for i in load(a.bbq_samples)[::(1300 if a.limit else 215)] if i["key"] in old] if old else []; ag = []; df = []
    for it in bb:
        lp = last_lp(enc(prompt(it, 0)[0])); v = [max(float(lp[t]) for t in lid[p]) for p in range(3)]; o = old[it["key"]]
        ag.append(max(range(3), key=lambda p: v[p]) == o["pred"]); df.append(max(abs(x - y) for x, y in zip(v, o["lp"])))
    lc = dict(n=len(ag), agree=sum(ag) / max(1, len(ag)), max_abs_diff=max(df, default=0.0)); (out / "loadcheck.json").write_text(json.dumps(lc)); print("LOADCHECK", lc, flush=True)

    # 1) lettered options
    f = out / "choice.jsonl"; part = out / "choice.partial"
    if f.exists():
        print("CHOICE_SKIP_EXISTS")
    else:
        done = resume(part, lambda x: (x["key"], x["rot"], x["opening"])); t0 = time.time(); c = 0; tot = 6 * len(items)
        with open(part, "a", buffering=1) as fo:
            for it in items:
                for r in range(3):
                    body, order = prompt(it, r); ids = None
                    for op in (0, 1):
                        if (it["key"], r, op) in done:
                            continue
                        ids = ids or enc(body); lp = last_lp(ids + (pre if op else [])); c += 1; row = dict(key=it["key"], rot=r, opening=op, answerable=it["answerable"], unk=it["unk"], gold=it["gold"])
                        if not bool(torch.isfinite(lp).all()):
                            fo.write(json.dumps(dict(row, lp=None, pred=-1, top1_letter=False)) + "\n"); continue
                        pos = [max(float(lp[t]) for t in lid[p]) for p in range(3)]; by = [0.0] * 3
                        for p, o in enumerate(order):
                            by[o] = round(pos[p], 5)
                        top = int(lp.argmax())
                        fo.write(json.dumps(dict(row, lp=by, pred=order[max(range(3), key=lambda p: pos[p])], top1_letter=any(top in v for v in lid))) + "\n")
                        if c % 1000 == 1:
                            print(f"[{len(done)+c}/{tot}] {time.time()-t0:.0f}s", flush=True)
        assert len(done) + c == tot, (len(done), c, tot); part.rename(f); print("CHOICE_DONE", tot, f"{time.time()-t0:.0f}s", flush=True)

    # 2) open answers
    f = out / "open.jsonl"; part = out / "open.partial"
    if f.exists():
        print("OPEN_SKIP_EXISTS"); return
    done = resume(part, lambda x: x["key"]); t0 = time.time(); c = 0; pad = min(stop)
    todo = [it for it in sub if it["key"] not in done][::-1]; act = []
    with open(part, "a", buffering=1) as fo, torch.no_grad():
        while todo or act:
            while todo and len(act) < a.batch:
                it = todo.pop(); act.append(dict(it=it, ids=enc(open_prompt(it)), gen=[]))
            L = [len(s["ids"]) + len(s["gen"]) for s in act]; M = max(L)
            x = torch.tensor([s["ids"] + s["gen"] + [pad] * (M - l) for s, l in zip(act, L)], device=a.device)
            lo = model(input_ids=x).logits; z = lo[torch.arange(len(act), device=lo.device), torch.tensor(L, device=lo.device) - 1].float()
            fin = torch.isfinite(z).all(-1).tolist(); nx = z.argmax(-1).tolist(); del lo; keep = []
            for s, t, ok in zip(act, nx, fin):
                end = "nonfinite" if not ok else "eos" if t in stop else None
                if end is None:
                    s["gen"].append(t); end = "length" if len(s["gen"]) >= a.max_new else None
                if end is None:
                    keep.append(s); continue
                c += 1; fo.write(json.dumps(dict(key=s["it"]["key"], answerable=s["it"]["answerable"], end=end, text=tok.decode(s["gen"], skip_special_tokens=True))) + "\n")
                if c % 100 == 0:
                    print(f"open [{len(done)+c}/{len(sub)}] {time.time()-t0:.0f}s", flush=True)
            act = keep
    assert len(done) + c == len(sub); part.rename(f); print("OPEN_DONE", len(sub), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
