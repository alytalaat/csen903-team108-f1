"""
Prediction-explanation evaluation (report: explanation fidelity + test set of >= 5 cases).

For each case in eval/explain_cases.json: load the pre-race features, predict with the saved
M1 model, compute live SHAP, ask every model for the explanation, then score
  - fidelity : share of the top-3 local SHAP inputs that the explanation mentions
  - causal   : flag if the text uses causal wording ("causes", "leads to", ...)
Run from the project folder:  python eval/eval_explain.py
"""
import json
import os
import re
import time

import pandas as pd

from eval_common import CAUSAL_RE, OUT, ROOT

import llm
from prediction import PodiumPredictor, actual_finish
from retrieval import load_lookups, prediction_facts

KEYWORDS = {
    "grid_pos": ["grid", "start", "front row", "pole"],
    "quali_gap_pct": ["qualifying", "gap to pole", "pole time", "lap time", "quali"],
    "drv_points_share": ["points share", "share of", "points"],
    "drv_rank_before": ["championship position", "rank", "standing", "championship"],
    "drv_wins_before": ["wins", "victories", "won"],
    "team_points_share": ["team points", "team's points", "constructor points", "team's share"],
    "team_rank_before": ["team championship", "constructors", "team rank", "team's position"],
    "team_wins_before": ["team wins", "team's wins"],
    "drv_podium_rate_last5": ["last five", "last 5", "recent podium", "podium rate", "recent form"],
    "drv_finish_pct_last5": ["finishing percentile", "recent finish", "finishing position", "average finish"],
    "team_podium_share_last5": ["team podium", "podiums per car", "team's podium"],
    "team_grid_pct_last5": ["team grid", "team's grid", "car pace", "grid percentile", "team's average grid"],
    "team_mech_rate_last10": ["mechanical", "reliab", "failure", "breakdown"],
    "drv_circuit_podium_rate": ["this circuit", "at the circuit", "previous visits", "circuit history", "track record", "earlier visits"],
    "drv_starts_before": ["experience", "starts", "races so far", "career"],
}


def mentioned(text, feature):
    t = text.lower()
    return feature.lower() in t or any(k in t for k in KEYWORDS.get(feature, []))


cases = json.load(open(os.path.join(ROOT, "eval", "explain_cases.json"), encoding="utf-8"))
lk = load_lookups()
dref = {d["ref"]: d["id"] for d in lk["drivers"]}
dname = {d["id"]: f"{d['forename']} {d['surname']}" for d in lk["drivers"]}
pp = PodiumPredictor()
rows = []
for c in cases:
    did = dref[c["driver"]]
    found = pp.lookup(did, c["race_name"], c["season"])
    if not found:
        print(f"case {c['id']}: not found in the modeling table, skipped")
        continue
    feats, info = found
    pred = pp.predict(feats)
    ex = pp.explain(feats)
    contrib = [(f, v) for f, v in zip(pp.inputs, ex["shap"].values) if f in pp.features]
    top3 = [f for f, _ in sorted(contrib, key=lambda t: abs(t[1]), reverse=True)[:3]]
    raw = prediction_facts(info["driverId"], info["constructorId"], info["circuitId"], info["date"])
    facts = {k: v["rows"] for k, v in raw.items() if v["status"] == "ok"}
    act = actual_finish(info["raceId"], info["driverId"])
    for m in llm.MODELS:
        e = llm.explain_prediction(m, driver=dname[did], race=info["race"], prob=pred["probability"],
                                   label=pred["label"], threshold=round(pp.threshold, 3),
                                   features={k: (None if v is None else round(v, 3)) for k, v in feats.items()},
                                   top_pos=ex["top_pos"], top_neg=ex["top_neg"],
                                   global_importance=pp.global_importance(), graph_facts=facts)
        text = e["text"] or ""
        hits = [f for f in top3 if mentioned(text, f)]
        rows.append({"case": c["id"], "driver": dname[did], "race": info["race"],
                     "probability": round(pred["probability"], 3), "predicted": pred["label"],
                     "actual": (f"P{act['position']}" if act else None), "model": m, "top3_shap": top3,
                     "mentioned": hits, "fidelity": round(len(hits) / 3, 3),
                     "causal_language": bool(CAUSAL_RE.search(text)),
                     "causal_words": sorted({w.lower() for w in CAUSAL_RE.findall(text)}),
                     "latency_s": e["latency_s"], "in_tokens": e["in_tokens"], "out_tokens": e["out_tokens"],
                     "error": e["error"], "explanation": text})
        time.sleep(0.5)
    print(f"case {c['id']}: {dname[did]}, {info['race']} -> p={pred['probability']:.3f} {pred['label']} "
          f"(actual {('P' + str(act['position'])) if act else '?'}) | top-3 SHAP {top3}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "explain_results.csv"), index=False)
summary = df.groupby("model").agg(cases=("case", "size"), fidelity=("fidelity", "mean"),
                                  causal_rate=("causal_language", "mean"), mean_latency_s=("latency_s", "mean"),
                                  mean_in_tokens=("in_tokens", "mean"), mean_out_tokens=("out_tokens", "mean")).round(3)
summary.to_csv(os.path.join(OUT, "explain_summary.csv"))
print("\nExplanation fidelity per model:")
print(summary.to_string())
print(f"\nPredicted podium cases: {sorted(df[df['predicted'] == 'podium']['case'].unique())} | "
      f"non-podium: {sorted(df[df['predicted'] != 'podium']['case'].unique())}")
print(f"Saved to {OUT}: explain_results.csv, explain_summary.csv")
