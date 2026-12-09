"""
Question-answering evaluation (report: LLM comparison, zero-shot vs few-shot, error analysis,
before/after improvement).

For every item of eval/qa_testset.json:
  1. runs the full pipeline (intent + entities + cache over all turns -> template -> rows)
  2. builds the GOLD rows by running the correct template with the gold entities at evaluation time
  3. asks every model, zero-shot and few-shot, on the SAME retrieved rows
  4. scores: answer correctness (key numbers/names from the gold rows), faithfulness (no extra
     numbers or names), out-of-scope refusal, empty-result handling, latency, tokens
  5. assigns each failure to a stage: intent, entity, query, misread, hallucination

Run from the project folder:
    python eval/eval_qa.py                      # all models, zero + few shot, prompt v1
    python eval/eval_qa.py --variant v2 --tag after   # improvement round (stricter prompt)
    python eval/eval_qa.py --models openai/gpt-oss-20b --styles few
"""
import argparse
import json
import os
import time

import pandas as pd

from eval_common import (OUT, ROOT, correctness, extra_names, extra_numbers, gold_entities, name_index,
                         same_entities, write_jsonl)

import llm
from nlu import NLU, new_session
from retrieval import load_lookups, run_template

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=",".join(llm.MODELS))
ap.add_argument("--styles", default="zero,few")
ap.add_argument("--variant", default="v1", help="v1 = original prompt, v2 = improved (stricter) prompt")
ap.add_argument("--method", default="embedding", help="intent classifier used by the pipeline (deployed: embedding)")
ap.add_argument("--tag", default="before")
ap.add_argument("--sleep", type=float, default=0.5, help="pause between API calls (free-tier rate limits)")
args = ap.parse_args()
models = [m for m in args.models.split(",") if m]
styles = [s for s in args.styles.split(",") if s]

items = json.load(open(os.path.join(ROOT, "eval", "qa_testset.json"), encoding="utf-8"))
lk = load_lookups()
nlu = NLU(method=args.method, lookups=lk)
names = name_index(lk)
print(f"{len(items)} items | models: {models} | styles: {styles} | prompt {args.variant} | classifier {args.method}")

records, pipeline = [], []
for it in items:
    sess = new_session()
    for turn in it["turns"]:
        out = nlu.process(turn, sess)
    question = it["turns"][-1]
    gold = it["gold"]
    g_ents = gold_entities(gold.get("entities"), lk)

    # --- pipeline stages (independent of the LLM) ---
    sys_status = out["status"]
    intent_ok = (out["intent"] == gold["intent"]) if gold["status"] != "out_of_scope" else (sys_status == "out_of_scope")
    entity_ok = same_entities(out["entities"], g_ents) if gold["status"] != "out_of_scope" else True
    r = run_template(out["intent"], out["entities"]) if sys_status == "ok" else {"status": sys_status, "rows": [], "template": None, "cypher": None, "params": None}
    g = run_template(gold["intent"], g_ents) if gold["status"] != "out_of_scope" else {"status": "out_of_scope", "rows": []}
    query_ok = (r["status"] == g["status"]) and (r["rows"] == g["rows"])
    pipeline.append({"id": it["id"], "category": it["category"], "question": " | ".join(it["turns"]),
                     "gold_intent": gold["intent"], "pred_intent": out["intent"], "intent_ok": intent_ok,
                     "entity_ok": entity_ok, "pred_entities": out["entities_readable"],
                     "system_status": r["status"], "gold_status": g["status"], "query_ok": query_ok,
                     "template": r.get("template"), "n_rows": len(r["rows"]), "gold_rows": g["rows"][:3]})

    context_text = json.dumps(r["rows"], ensure_ascii=False) + " " + " ".join(it["turns"]) + " " \
        + json.dumps(out["entities_readable"], ensure_ascii=False) + " " + llm.GENERAL_SCOPE + " " + llm.SCOPE.get(out["intent"] or "", "")

    for m in models:
        for st in styles:
            rec = {"id": it["id"], "category": it["category"], "question": question, "intent": out["intent"],
                   "model": m, "style": st, "variant": args.variant, "rows": r["rows"]}
            if gold["status"] == "out_of_scope" or sys_status != "ok" or r["status"] != "ok":
                # no LLM call: refusal / clarification / fixed "no data" message
                text = out["reply"] if sys_status != "ok" else "The knowledge graph has no data for that question."
                rec.update({"answer": text, "called": False, "latency_s": None, "in_tokens": None, "out_tokens": None,
                            "error": None})
            else:
                a = llm.answer(m, question, out["intent"], out["entities_readable"], r["rows"],
                               few_shot=(st == "few"), variant=args.variant)
                rec.update({"answer": a["text"], "called": True, "latency_s": a["latency_s"],
                            "in_tokens": a["in_tokens"], "out_tokens": a["out_tokens"], "error": a["error"]})
                time.sleep(args.sleep)

            # --- scores ---
            ans = rec["answer"] or ""
            corr = correctness(ans, g["rows"], it.get("key")) if g["status"] == "ok" else None
            xn = extra_numbers(ans, context_text) if rec["called"] else []
            xnames = extra_names(ans, context_text, names) if rec["called"] else []
            faithful = (not xn and not xnames) if rec["called"] else None
            refusal_ok = (sys_status == "out_of_scope") if gold["status"] == "out_of_scope" else None
            empty_ok = (r["status"] == "empty" and "no data" in ans.lower()) if gold["status"] == "empty" else None

            # first failing stage
            if not intent_ok:
                stage = "intent"
            elif not entity_ok:
                stage = "entity"
            elif not query_ok:
                stage = "query"
            elif rec["error"]:
                stage = "api_error"
            elif corr is not None and corr < 1:
                stage = "model misread the rows"
            elif faithful is False:
                stage = "hallucination"
            else:
                stage = "ok"
            rec.update({"correctness": corr, "faithful": faithful, "extra_numbers": xn, "extra_names": xnames,
                        "refusal_ok": refusal_ok, "empty_ok": empty_ok, "stage": stage})
            records.append(rec)
    print(f"  item {it['id']:>2} [{it['category']:12}] intent={'ok' if intent_ok else 'X'} "
          f"entities={'ok' if entity_ok else 'X'} query={'ok' if query_ok else 'X'} | {question}")

tag = f"{args.tag}_{args.variant}"
write_jsonl(os.path.join(OUT, f"qa_results_{tag}.jsonl"), records)
pd.DataFrame(pipeline).to_csv(os.path.join(OUT, f"qa_pipeline_{tag}.csv"), index=False)

df = pd.DataFrame(records)
p = pd.DataFrame(pipeline)
print(f"\nPipeline (same for every model): intent {p['intent_ok'].mean():.1%} | entities {p['entity_ok'].mean():.1%} | "
      f"retrieval matches gold {p['query_ok'].mean():.1%}")

called = df[df["called"]]
summary = called.groupby(["model", "style"]).agg(
    answers=("answer", "size"),
    correctness=("correctness", "mean"),
    faithfulness=("faithful", "mean"),
    api_errors=("error", lambda s: int(s.notna().sum())),
    mean_latency_s=("latency_s", "mean"),
    mean_in_tokens=("in_tokens", "mean"),
    mean_out_tokens=("out_tokens", "mean"),
).round(3)
summary["oos_refusal"] = round(df[df["refusal_ok"].notna()]["refusal_ok"].astype(float).mean(), 3)
summary["empty_handled"] = round(df[df["empty_ok"].notna()]["empty_ok"].astype(float).mean(), 3)
summary = summary.reset_index()
summary["variant"] = args.variant
summary.to_csv(os.path.join(OUT, f"qa_summary_{tag}.csv"), index=False)
print("\nLLM comparison (same prompts, same retrieved rows):")
print(summary.to_string(index=False))

errs = df[df["stage"] != "ok"]
by_stage = errs.groupby(["stage"]).size().rename("count").reset_index()
by_stage.to_csv(os.path.join(OUT, f"errors_by_stage_{tag}.csv"), index=False)
errs[["id", "model", "style", "stage", "question", "answer", "extra_numbers", "extra_names", "correctness"]] \
    .to_csv(os.path.join(OUT, f"errors_{tag}.csv"), index=False)
print("\nFailures by stage (all models and styles):")
print(by_stage.to_string(index=False) if len(by_stage) else "  none")
for stage, grp in errs.groupby("stage"):
    ex = grp.iloc[0]
    print(f"\n  e.g. [{stage}] item {ex['id']} {ex['model']} {ex['style']}: {ex['question']}")
    print(f"       answer: {str(ex['answer'])[:220]}")
    if ex["extra_numbers"] or ex["extra_names"]:
        print(f"       extra numbers {ex['extra_numbers']} names {ex['extra_names']}")
print(f"\nSaved to {OUT}: qa_results_{tag}.jsonl, qa_summary_{tag}.csv, qa_pipeline_{tag}.csv, errors_{tag}.csv")
