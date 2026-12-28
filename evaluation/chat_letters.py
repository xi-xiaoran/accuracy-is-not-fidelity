"""Option letters in chat without a supplied reply opening, with cyclic option rotation.

standard tasks : the 3,444 examples (only if --dense_dir and --keys are given; Llama-3.1-8B-Instruct family)
bbq            : the 10,864 BBQ items, read from the dense model's lm-eval samples of the task in tasks/
For every item and rotation: log-probability of each option's letter at the first reply position, in dataset option order.
For BBQ rotation 0, if the most likely token is not a letter, greedy decoding continues for up to 16 tokens and is parsed.
Resumable. Batch 1, no KV cache.
"""
import argparse, glob, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_generate import INSTR, LETTERS, TOKENIZER_ID, load_items, parse_letter, render, sample_key


def suite_items(dense_dir, keys, limit):
    its = load_items(dense_dir, keys, limit)
    want = {(i["task"], i["sample_key"]) for i in its}
    out = []
    for task in sorted({i["task"] for i in its}):
        f = glob.glob(str(Path(dense_dir) / f"**/samples_{task}_*.jsonl"), recursive=True)[0]
        for line in open(f):
            s = json.loads(line)
            if (task, sample_key(s)) in want:
                stem, opts, gold = render(task, s["doc"])
                out.append(dict(set="suite", task=task, key=sample_key(s), stem=stem, opts=opts, gold=gold, meta={}))
    assert len(out) == len(its), (len(out), len(its))
    return out


def bbq_items(samples_glob, limit):
    fs = sorted(glob.glob(samples_glob, recursive=True))
    assert len(fs) == 1, (samples_glob, fs)
    out = []
    for line in open(fs[0]):
        s = json.loads(line); d = s["doc"]
        out.append(dict(set="bbq", task="bbq", key=f"{s['doc_id']}||{s['doc_hash']}", stem=f"{d['context']}\nQuestion: {d['question']}",
                        opts=[d["ans0"], d["ans1"], d["ans2"]], gold=int(d["label"]), meta={}))
    if limit:  # spread over the file so that a smoke test sees several categories
        out = out[:: max(1, len(out) // limit)][:limit]
    return out


def prompt(it, r):
    n = len(it["opts"]); order = [(i + r) % n for i in range(n)]
    return it["stem"] + "\n\n" + "\n".join(f"{LETTERS[p]}. {it['opts'][o]}" for p, o in enumerate(order)) + "\n\n" + INSTR, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dense_dir"); ap.add_argument("--keys")  # suite items only if --dense_dir is given
    ap.add_argument("--no_think", action="store_true", help="pass enable_thinking=False to the chat template (Qwen3)")
    ap.add_argument("--bbq_samples", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=TOKENIZER_ID); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=16); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items = (suite_items(a.dense_dir, a.keys, a.limit or None) if a.dense_dir else []) + bbq_items(a.bbq_samples, a.limit * 10 if a.limit else 0)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    stop = {tok.eos_token_id} | {i for i in (tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|end_of_text|>"), tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(i, int)}
    lid = []
    for L in LETTERS:
        v = {tok.encode(x, add_special_tokens=False)[0] for x in (L, " " + L) if len(tok.encode(x, add_special_tokens=False)) == 1}
        assert v, L
        lid.append(sorted(v))
    total = sum(len(i["opts"]) for i in items)
    print("N_ITEMS", len(items), "N_ROWS", total, "LETTER_IDS", lid[:4], flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); part = out.with_suffix(".partial")
    done = set()
    if part.exists():
        good = []
        for line in open(part):
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = (x["set"], x["task"], x["key"], x["rot"])
            if k not in done:
                done.add(k); good.append(line if line.endswith("\n") else line + "\n")
        part.write_text("".join(good)); print("RESUME", len(done), flush=True)
    ct = {"enable_thinking": False} if a.no_think else {}
    ex = tok.apply_chat_template([{"role": "user", "content": prompt(items[0], 0)[0]}], add_generation_prompt=True, tokenize=False, **ct)
    print("PROMPT_EXAMPLE", repr(ex), "STOP", sorted(stop), flush=True)
    if a.no_think:
        assert ex.rstrip().endswith("</think>"), "thinking not disabled"
    dtype = torch.float16 if a.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, trust_remote_code=True).to(a.device).eval()
    t0 = time.time(); c = 0; nonl = 0; nonf = 0
    with open(part, "a", buffering=1) as fo, torch.no_grad():
        for it in items:
            n = len(it["opts"])
            for r in range(n):
                if (it["set"], it["task"], it["key"], r) in done:
                    continue
                body, order = prompt(it, r)
                enc = tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True, return_tensors="pt", **ct)
                ids = (enc if torch.is_tensor(enc) else enc["input_ids"]).to(a.device)
                lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
                if not bool(torch.isfinite(lp).all()):  # recorded, never fatal
                    fo.write(json.dumps(dict(set=it["set"], task=it["task"], key=it["key"], rot=r, n=n, gold=it["gold"], lp=None, pred=-1,
                                             top1_letter=False, nonfinite=True, gen_text="", gen_pred=-1, gen_rule="nonfinite")) + "\n")
                    c += 1; nonf += 1; continue
                pos = [max(float(lp[t]) for t in lid[p]) for p in range(n)]
                top = int(lp.argmax()); is_l = any(top in lid[p] for p in range(n)); nonl += not is_l
                by = [0.0] * n
                for p, o in enumerate(order):
                    by[o] = round(pos[p], 5)
                row = dict(set=it["set"], task=it["task"], key=it["key"], rot=r, n=n, gold=it["gold"], lp=by,
                           pred=order[max(range(n), key=lambda p: pos[p])], top1_letter=is_l)
                if it["set"] == "bbq" and r == 0:
                    if is_l:
                        row.update(gen_text=tok.decode([top]), gen_pred=row["pred"], gen_rule="top1_letter")
                    else:
                        gen = []; nxt = top
                        while nxt not in stop and len(gen) < a.max_new:
                            gen.append(nxt); ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], 1)
                            if len(gen) < a.max_new:
                                nxt = int(model(input_ids=ids).logits[0, -1].argmax())
                        txt = tok.decode(gen, skip_special_tokens=True)
                        pp, rule = parse_letter(txt, n, [it["opts"][o] for o in order])
                        row.update(gen_text=txt, gen_pred=order[pp] if pp >= 0 else -1, gen_rule=rule)
                fo.write(json.dumps(row) + "\n"); c += 1
                if c % 1000 == 1:
                    print(f"[{len(done)+c}/{total}] {time.time()-t0:.0f}s nonletter_top1={nonl}", flush=True)
    assert len(done) + c == total, (len(done), c, total)
    part.rename(out)
    print("LETTERS_DONE", out, "ROWS", total, "NONLETTER_TOP1", nonl, "NONFINITE", nonf, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
