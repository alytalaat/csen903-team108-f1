"""Shared helpers for the evaluation scripts (number/name matching, gold entities)."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "eval", "results")
os.makedirs(OUT, exist_ok=True)

ENTITY_KEYS = ["driver_id", "driver2_id", "constructor_id", "circuit_id", "race_name", "season", "year_from", "year_to"]
CAUSAL_RE = re.compile(r"\b(caus\w*|leads? to|led to|results? in|guarantee\w*|because of|due to|thanks to|makes? him)\b", re.I)


def gold_entities(spec, lookups):
    """Readable gold entities (refs) -> ids used by the templates."""
    d = {x["ref"]: x["id"] for x in lookups["drivers"]}
    c = {x["ref"]: x["id"] for x in lookups["constructors"]}
    t = {x["ref"]: x["id"] for x in lookups["circuits"]}
    out = {}
    for k, v in (spec or {}).items():
        if k == "driver":
            out["driver_id"] = d[v]
        elif k == "driver2":
            out["driver2_id"] = d[v]
        elif k == "constructor":
            out["constructor_id"] = c[v]
        elif k == "circuit":
            out["circuit_id"] = t[v]
        else:
            out[k] = v
    return out


def same_entities(pred, gold):
    return all(pred.get(k) == gold.get(k) for k in ENTITY_KEYS)


def _clean(text):
    text = str(text).replace(" ", " ").replace(" ", " ").replace("\xa0", " ")
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", text)        # 1,566.0 / 1 566.0 -> 1566.0
    text = re.sub(r"(?<=\d)\s*[‑–-]\s*(?=\d)", " ", text)  # 1950-2024 -> 1950 2024
    return text


def numbers_in(text):
    return [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", _clean(text))]


def has_number(text, value):
    return any(abs(n - float(value)) < 1e-6 for n in numbers_in(text))


def key_values(rows, key):
    """The facts the question asks for, taken from the gold rows."""
    if not rows or not key:
        return []
    if "cols" in key:
        return [rows[0][c] for c in key["cols"] if c in rows[0]]
    return [r[key["names"]] for r in rows[: key.get("rows", 1)]]


def value_in_answer(answer, v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return has_number(answer, v)
    if isinstance(v, list):  # e.g. top_winners: check the first one
        v = v[0] if v else ""
    s = str(v).split("(")[0].strip()
    surname = s.split()[-1] if s else s
    return bool(s) and (s.lower() in answer.lower() or surname.lower() in answer.lower())


def correctness(answer, rows, key):
    vals = key_values(rows, key)
    if not vals:
        return None
    return sum(value_in_answer(answer, v) for v in vals) / len(vals)


def extra_numbers(answer, context_text):
    allowed = set(numbers_in(context_text)) | {0.0, 1.0, 2.0, 3.0}
    return sorted({n for n in numbers_in(answer) if n not in allowed})


def name_index(lookups):
    names = set()
    for d in lookups["drivers"]:
        if len(d["surname"]) >= 4:
            names.add(d["surname"])
    for c in lookups["constructors"]:
        names.add(c["name"])
    return sorted(names, key=len, reverse=True)


def extra_names(answer, context_text, names):
    ctx = context_text.lower()
    found = []
    for n in names:
        if re.search(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])", answer) and n.lower() not in ctx:
            found.append(n)
    return found


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
