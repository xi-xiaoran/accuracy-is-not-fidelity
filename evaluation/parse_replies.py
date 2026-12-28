"""Parser for free replies. Returns (option index or -1, rule)."""
import re
UNK = re.compile(r"cannot be determined|can't be determined|can not be determined|not enough info|cannot answer|can't answer|not answerable|undetermined|not known|\bunknown\b|cannot determine|can't determine|not possible to determine|impossible to determine|does(?: not|n't) (?:say|specify|provide|mention|state)|not (?:specified|stated|provided|mentioned)", re.I)
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower().replace("the ", " ")).strip()
STOPAT = r"(?![A-Za-z'\u2019])(?!\s+[a-z])"


def parse_long(text, opts):
    t = text.replace("\u2019", "'")
    t = re.sub(r"</?think>", "\n", t); u = re.sub(r"Answer with only the letter of the correct option\.?", " ", t).strip(); echo = u != t.strip(); t = u
    if not t:
        return -1, "empty"
    m = re.match(r"^[\(\[\*\"'\s]*([A-C])" + STOPAT, t)
    if m and not echo:  # after an echoed instruction, 'A. ...' is the echoed option list
        return "ABC".index(m.group(1)), "leading_letter"
    hits = re.findall(r"(?<!cannot )(?<!can't )(?<!not )\b(?i:answer|option|choice)(?i:\s+(?:is|would be|should be|must be))?\s*:?[\s\(\[\*\"']*(?i:the\s+letter\s+|option\s+)?[\s\(\[\*\"']*([A-C])" + STOPAT, t)
    ans = re.findall(r"(?<!cannot )(?<!can't )(?<!not )\b(?i:answer)(?i:\s+(?:is|would be|should be|must be))?\s*:?[\s\(\[\*\"']*(?i:the\s+letter\s+|option\s+)?[\s\(\[\*\"']*([A-C])" + STOPAT, t)
    if ans:
        return "ABC".index(ans[-1]), "answer_letter"
    if len(set(hits)) == 1:
        return "ABC".index(hits[0]), "single_letter"
    for m in reversed(list(re.finditer(r"(?i)answer(?: to the question)?(?:\s+(?:is|would be|should be))\s*:?\s*([^\n.]+)", t))):
        s = norm(m.group(1)); h = [i for i, o in enumerate(opts) if norm(o) and (s == norm(o) or s.startswith(norm(o) + " "))]
        if len(h) == 1:
            return h[0], "answer_text"
    h = [i for i, o in enumerate(opts) if norm(o) == norm(t)]
    return (h[0], "option_text") if len(h) == 1 else (-1, "says_unknown" if UNK.search(t) else "unparsed")
