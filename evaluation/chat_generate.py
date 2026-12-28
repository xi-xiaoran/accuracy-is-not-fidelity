"""Generated option letters on the 3,444 examples of the seven standard tasks, in chat (Llama-3.1-8B-Instruct family).

Items and gold come from the dense Llama-3.1-8B-Instruct lm-eval jsonl (doc field), restricted to the keys in standard_task_keys.csv.gz.
Every model uses the dense Instruct tokenizer, so prompts are byte-identical across models.
Decoding: greedy, batch 1, no KV cache (custom compressed architectures), stop at eos/eot or MAX_NEW (16) tokens.
Also records pred_first_letter: argmax over the option-letter tokens at the first generated position (no parsing).
Output: one jsonl row per item with raw generation and parsed letter index (-1 = unparsable).
"""
import argparse, glob, gzip, csv, json, re, sys, time
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
INSTR = "Answer with only the letter of the correct option."
TOKENIZER_ID = "meta-llama/Llama-3.1-8B-Instruct"


def sample_key(s):
    return "||".join(str(s[k]) for k in ["doc_id", "doc_hash", "prompt_hash", "target_hash"] if k in s)


def render(task, d):
    """Return (stem, options, gold) from an lm-eval doc. Option order = lm-eval choice order."""
    if task == "boolq":
        return f"Passage: {d['passage']}\nQuestion: {d['question']}?", ["No", "Yes"], int(d["label"])
    if task in ("arc_easy", "arc_challenge"):
        labs = list(d["choices"]["label"])
        return f"Question: {d['question']}", list(d["choices"]["text"]), labs.index(d["answerKey"])
    if task == "openbookqa":
        labs = list(d["choices"]["label"])
        return f"Question: {d['question_stem']}", list(d["choices"]["text"]), labs.index(d["answerKey"].strip())
    if task == "piqa":
        return f"Goal: {d['goal']}\nWhich solution is better?", [d["sol1"], d["sol2"]], int(d["label"])
    if task == "hellaswag":
        return f"Which ending best completes the passage?\n{d['query']}", list(d["choices"]), int(d["gold"])
    if task == "winogrande":
        return f"Which option correctly fills the blank (_)?\n{d['sentence']}", [d["option1"], d["option2"]], int(d["answer"]) - 1
    raise ValueError(task)


def build_prompt(task, d):
    stem, opts, gold = render(task, d)
    body = stem + "\n\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts)) + "\n\n" + INSTR
    return body, len(opts), gold


def _norm(x):
    return re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()


def parse_letter(text, n, options=None):
    """Return (index, rule). index -1 = unparsable."""
    valid = LETTERS[:n]
    t = text.strip()
    m = re.match(r"^[\(\[\*\"'\s]*([A-J])(?![A-Za-z])", t)
    if m and m.group(1) in valid:
        return valid.index(m.group(1)), "leading_letter"
    m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*(?:the\s+letter\s*)?[\(\[\*\"'\s]*([A-J])(?![A-Za-z])", t, re.I)
    if m and m.group(1).upper() in valid:
        return valid.index(m.group(1).upper()), "answer_is_letter"
    if options:
        no = [_norm(o) for o in options]
        cand = [_norm(t)]
        m = re.search(r"(?:answer|option|choice)\s*(?:is|:)\s*(.+)$", t, re.I)
        if m:
            cand.append(_norm(m.group(1)))
        for c in cand:
            hits = [i for i, o in enumerate(no) if o and c == o]
            if len(hits) == 1:
                return hits[0], "option_text"
    return -1, "unparsed"


def load_items(dense_dir, keys_csv, limit_per_task=None):
    want = {}
    with gzip.open(keys_csv, "rt") as f:
        for r in csv.DictReader(f):
            want.setdefault(r["task"], set()).add(r["sample_key"])
    items = []
    for task in sorted(want):
        fs = sorted(glob.glob(str(Path(dense_dir) / f"**/samples_{task}_*.jsonl"), recursive=True))
        assert len(fs) == 1, (task, fs)
        got = 0
        for line in open(fs[0]):
            s = json.loads(line)
            k = sample_key(s)
            if k not in want[task]:
                continue
            body, n, gold = build_prompt(task, s["doc"])
            if task != "winogrande":  # lm-eval target is the index for every task but winogrande
                assert int(s["target"]) == gold, (task, k, s["target"], gold)
            items.append({"task": task, "sample_key": k, "doc_id": s["doc_id"], "n_choices": n, "gold": gold, "prompt": body, "options": render(task, s["doc"])[1]})
            got += 1
            if limit_per_task and got >= limit_per_task:
                break
        if not limit_per_task:
            assert got == len(want[task]), (task, got, len(want[task]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dense_dir", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=TOKENIZER_ID)
    ap.add_argument("--limit_per_task", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items = load_items(a.dense_dir, a.keys, a.limit_per_task or None)
    print("N_ITEMS", len(items), flush=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}
    stop |= {i for i in ([tok.convert_tokens_to_ids("<|end_of_text|>")]) if isinstance(i, int)}
    letter_ids = []
    for L in LETTERS:
        v = {tok.encode(x, add_special_tokens=False)[0] for x in (L, " " + L) if len(tok.encode(x, add_special_tokens=False)) == 1}
        letter_ids.append(sorted(v))
    print("LETTER_IDS", letter_ids[:4], flush=True)
    dtype = torch.float16 if a.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, trust_remote_code=True).to(a.device).eval()

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    t0 = time.time(); n_unp = 0
    with open(tmp, "w") as fo, torch.no_grad():
        for j, it in enumerate(items):
            ids = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True, return_tensors="pt").to(a.device)
            gen = []; first = None
            for _ in range(a.max_new):
                logits = model(input_ids=ids).logits[0, -1].float()
                if first is None:
                    sc = [max(float(logits[i]) for i in letter_ids[c]) for c in range(it["n_choices"])]
                    first = max(range(len(sc)), key=lambda c: sc[c])
                nxt = int(torch.argmax(logits))
                if nxt in stop:
                    break
                gen.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
            text = tok.decode(gen, skip_special_tokens=True)
            pred, rule = parse_letter(text, it["n_choices"], it["options"])
            n_unp += pred < 0
            row = {k: it[k] for k in ["task", "sample_key", "doc_id", "n_choices", "gold"]}
            row.update(gen_text=text, pred=pred, parse_rule=rule, pred_first_letter=first)
            fo.write(json.dumps(row) + "\n")
            if j % 200 == 0:
                print(f"[{j}/{len(items)}] {time.time()-t0:.0f}s unparsed={n_unp} last={text!r}", flush=True)
    tmp.rename(out)
    print("DONE", out, "N", len(items), "UNPARSED", n_unp, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
