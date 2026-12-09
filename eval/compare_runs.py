"""
Before/after comparison (report "before-and-after note").

Compares two eval_qa.py runs on the SAME items, models, styles AND identical retrieved rows,
so the difference comes only from the change made (e.g. the stricter v2 prompt).
Also prints the pipeline accuracy of both runs (intent / entities / retrieval).

Run:  python eval/compare_runs.py --before before_v1 --after after_v2
"""
import argparse
import json
import os

import pandas as pd

from eval_common import OUT, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--before", default="before_v1")
ap.add_argument("--after", default="after_v2")
args = ap.parse_args()

for tag in (args.before, args.after):
    p = pd.read_csv(os.path.join(OUT, f"qa_pipeline_{tag}.csv"))
    print(f"[{tag}] pipeline: intent {p['intent_ok'].mean():.1%} | entities {p['entity_ok'].mean():.1%} | "
          f"retrieval matches gold {p['query_ok'].mean():.1%} | failing items: "
          f"{p.loc[~p['query_ok'], 'id'].tolist()}")

b = pd.DataFrame(read_jsonl(os.path.join(OUT, f"qa_results_{args.before}.jsonl")))
a = pd.DataFrame(read_jsonl(os.path.join(OUT, f"qa_results_{args.after}.jsonl")))
for d in (a, b):
    d["rows_key"] = d["rows"].apply(lambda r: json.dumps(r, sort_keys=True, ensure_ascii=False))
key = ["id", "model", "style"]
m = b.merge(a, on=key, suffixes=("_before", "_after"))
m = m[m["called_before"] & m["called_after"] & (m["rows_key_before"] == m["rows_key_after"])]
print(f"\nCompared answers: {len(m)} (same item, model, style and identical retrieved rows)\n")

rows = []
for (model, style), g in m.groupby(["model", "style"]):
    rows.append({"model": model, "style": style, "n": len(g),
                 "correctness_before": g["correctness_before"].mean(), "correctness_after": g["correctness_after"].mean(),
                 "faithfulness_before": g["faithful_before"].astype(float).mean(),
                 "faithfulness_after": g["faithful_after"].astype(float).mean(),
                 "out_tokens_before": g["out_tokens_before"].mean(), "out_tokens_after": g["out_tokens_after"].mean()})
res = pd.DataFrame(rows).round(3)
tot = {"model": "ALL", "style": "-", "n": len(m),
       "correctness_before": m["correctness_before"].mean(), "correctness_after": m["correctness_after"].mean(),
       "faithfulness_before": m["faithful_before"].astype(float).mean(),
       "faithfulness_after": m["faithful_after"].astype(float).mean(),
       "out_tokens_before": m["out_tokens_before"].mean(), "out_tokens_after": m["out_tokens_after"].mean()}
res = pd.concat([res, pd.DataFrame([tot]).round(3)], ignore_index=True)
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT, f"before_after_{args.before}_vs_{args.after}.csv"), index=False)

fixed = m[(m["faithful_before"] == False) & (m["faithful_after"] == True)]
broke = m[(m["faithful_before"] == True) & (m["faithful_after"] == False)]
print(f"\nUnfaithful -> faithful: {len(fixed)} | faithful -> unfaithful: {len(broke)}")
for _, r in fixed.head(3).iterrows():
    print(f"\n  item {r['id']} {r['model']} {r['style']}\n   before: {str(r['answer_before'])[:200]}\n   after : {str(r['answer_after'])[:200]}")
