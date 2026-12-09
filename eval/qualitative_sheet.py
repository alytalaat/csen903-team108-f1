"""
Qualitative sheet (report): every compared model's answer to the 4 questions per intent
(9 retrieval intents + out-of-scope = 40 questions). Prints the items and writes a CSV with
empty columns for two raters (fluency 1-5) and a causal-language flag, filled in by hand.

Fluency rubric:
  5 = natural, clear, correct grammar, reads like a human analyst
  4 = clear with minor awkwardness
  3 = understandable but clumsy or repetitive
  2 = hard to follow, odd structure or formatting noise
  1 = broken / incoherent

Run after eval_qa.py:  python eval/qualitative_sheet.py --file qa_results_before_v1.jsonl --style few
"""
import argparse
import os

import pandas as pd

from eval_common import CAUSAL_RE, OUT, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="qa_results_before_v1.jsonl")
ap.add_argument("--style", default="few")
args = ap.parse_args()

recs = [r for r in read_jsonl(os.path.join(OUT, args.file)) if r["style"] == args.style and r["id"] <= 40]
rows = []
for r in sorted(recs, key=lambda r: (r["id"], r["model"])):
    rows.append({"id": r["id"], "intent": r["intent"], "question": r["question"], "model": r["model"],
                 "answer": r["answer"], "fluency_rater1": "", "fluency_rater2": "",
                 "causal_language (auto)": bool(CAUSAL_RE.search(r["answer"] or "")), "causal_language (rater)": ""})
    print(f"\n[{r['id']}] {r['question']}  ->  {r['model']}\n{r['answer']}")

out = os.path.join(OUT, f"qualitative_sheet_{args.style}.csv")
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(f"\n{len(rows)} rows ({len({r['id'] for r in rows})} questions x models) -> {out}")
print("Fill fluency_rater1 / fluency_rater2 (1-5) and the causal flag by hand, e.g. in Excel.")
