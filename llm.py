"""
llm.py - LLM layer (Milestone 3, Section 3 + explanation prompt for Section 4)

- Grounded answers: persona / context / task prompt, only the retrieved rows.
- Several models on the same prompt + context (Groq free tier).
- Zero-shot vs few-shot versions of the same prompt.
- If a call fails -> "API connection error" + a direct reading of the rows (fallback).
- log_turn(): one JSON line per turn in logs/turns.jsonl.
"""

import json
import os
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# Models to compare (mixed families and sizes). Check what Groq currently serves with:
#   python -c "import llm; print(llm.available_models())"
MODELS = [
    "allam-2-7b",            # SDAIA ALLaM, small (7B)
    "qwen/qwen3.8-27b",      # Alibaba Qwen, medium (27B)
    "openai/gpt-oss-20b",    # OpenAI open-weight, medium (20B)
    "openai/gpt-oss-120b",   # OpenAI open-weight, large (120B)
]

API_ERROR = "API connection error"
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

_client = None


def get_client():
    global _client
    if _client is None:
        from groq import Groq
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY missing")
        _client = Groq(api_key=key)
    return _client


def available_models():
    return sorted(m.id for m in get_client().models.list().data)


# ---------------------------------------------------------------------------
# Scope notes: what the figures cover / exclude (the LLM must state this)
# ---------------------------------------------------------------------------
GENERAL_SCOPE = ("Data covers Formula 1 World Championship Grands Prix from 1950 to 2024. "
                 "Points are Grand Prix points only (sprint race points are not included).")
SCOPE = {
    "driver_performance": "Wins = finishing 1st, podiums = finishing in the top 3. Average finish counts only races where the driver was classified.",
    "driver_circuit_record": "Counts only Grands Prix held at that circuit. Average finish counts only classified finishes.",
    "constructor_performance": "Entries = car starts (usually 2 per race). Finishes = status 'Finished' or classified laps down ('+1 Lap'); every other status counts as a non-finish.",
    "head_to_head": "Only races where both drivers drove for the same team. 'Ahead' compares final classification order, including retirements.",
    "race_result": "Final classification of the Grand Prix.",
    "qualifying_grid": "Pole = qualifying position 1. Q3 appearance = a recorded Q3 lap time (Q3 exists since 2006). Places gained = grid minus finish, classified finishers only, pit-lane starts excluded.",
    "pit_stops": "Pit-stop data exists from 2011. Durations are total pit-lane time, not stationary time. Stops of 60 s or longer (e.g. red flags) are excluded from averages.",
    "season_history": "Season totals are summed from Grand Prix results, so they can differ from the official standings (sprints, dropped scores, penalties).",
    "circuit_info": "Counts World Championship Grands Prix held at the circuit.",
}

# ---------------------------------------------------------------------------
# Grounded answer prompt
# ---------------------------------------------------------------------------
PERSONA = ("You are 'Pit Wall', a precise Formula 1 data analyst. You explain statistics from a "
           "Formula 1 knowledge graph to fans in a friendly, conversational way, and you never "
           "use facts that are not in the data you are given.")

TASK = """Task:
- Answer the user's question using ONLY the retrieved results above.
- Quote every number exactly as it appears in the results (no rounding, no recalculation).
- Do not add any count, name, date or fact that is not in the results.
- If the results do not fully answer the question, say what is missing.
- Briefly state the scope of the figures (what the data covers and excludes) using the scope note.
- Keep it to 2-4 sentences."""

FEW_SHOT = """Worked examples (follow this style):

Example 1
Question: How many podiums did Leclerc get in 2022?
Intent: driver_performance | Entities: {"driver": "Charles Leclerc", "season": 2022}
Results: [{"driver": "Charles Leclerc", "from_year": 2022, "to_year": 2022, "races": 22, "points": 291.0, "wins": 3, "podiums": 11}]
Answer: Charles Leclerc scored 11 podiums in 2022, including 3 wins, across 22 races, with 291.0 points. These are Grand Prix results only, so sprint points are not included.

Example 2
Question: Who won the most at Monaco?
Intent: circuit_info | Entities: {"circuit": "Circuit de Monaco"}
Results: [{"circuit": "Circuit de Monaco", "city": "Monte-Carlo", "country": "Monaco", "races_held": 70, "top_winners": ["Ayrton Senna (6 wins)", "Michael Schumacher (5 wins)"]}]
Answer: Ayrton Senna has the most wins at the Circuit de Monaco, with 6, followed by Michael Schumacher with 5. The circuit in Monte-Carlo has hosted 70 World Championship Grands Prix in the data (1950-2024).

Example 3
Question: Which drivers changed teams between 2020 and 2021?
Intent: season_history | Entities: {"year_from": 2020, "year_to": 2021}
Results: [{"driver": "Carlos Sainz", "teams_before": ["McLaren"], "teams_after": ["Ferrari"]}]
Answer: In the data, Carlos Sainz changed teams between 2020 and 2021, moving from McLaren to Ferrari. This only covers drivers who started a Grand Prix in both seasons.
"""


# Improvement round (before/after): extra rules targeting the weakest metric of the first run.
STRICT_RULES = """
Extra rules:
- Copy names exactly as they appear in the results (e.g. write "Red Bull", not "Red Bull Racing").
- Only mention a number if it appears in the results; never add counts, years or percentages of your own.
- If the results cover a period (from_year/to_year), say that period; do not call it "this season" unless it is one season."""


# v3: same rules as v2 but WITHOUT concrete example names. In the v2 run the small model copied the
# example team name ("Red Bull") from the rule into unrelated answers, so the rule caused hallucinations.
STRICT_RULES_V3 = """
Extra rules:
- Copy every name exactly as it is written in the results. Do not add any team, driver, sponsor or race name
  that is not in the results.
- Only mention a number if it appears in the results; never calculate new counts, differences or percentages.
- If the results cover a period (from_year/to_year), say that period; do not call it "this season" unless it is one season."""

VARIANT_RULES = {"v1": "", "v2": STRICT_RULES, "v3": STRICT_RULES_V3}


def build_prompt(question, intent, entities, rows, few_shot=False, variant="v1"):
    context = (
        f"Context:\n"
        f"User question: {question}\n"
        f"Detected intent: {intent}\n"
        f"Extracted entities: {json.dumps(entities, ensure_ascii=False)}\n"
        f"Retrieved results from the knowledge graph: {json.dumps(rows, ensure_ascii=False)}\n"
        f"Scope note: {GENERAL_SCOPE} {SCOPE.get(intent, '')}\n"
    )
    user = context + "\n" + TASK + VARIANT_RULES.get(variant, "")
    if few_shot:
        user = FEW_SHOT + "\nNow answer the real question.\n\n" + user
    return [{"role": "system", "content": PERSONA}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Fallback: direct reading of the rows (used when the API fails / key missing)
# ---------------------------------------------------------------------------
def fallback_answer(rows, max_rows=5):
    if not rows:
        return "The knowledge graph has no data for that question."
    lines = []
    for r in rows[:max_rows]:
        lines.append("; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r.items()))
    return "From the knowledge graph:\n- " + "\n- ".join(lines)


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------
def _extra_args(model):
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if "qwen3" in model:
        return {"reasoning_format": "hidden"}
    return {}


def call_model(model, messages, max_tokens=400, temperature=0.2, retries=3):
    """Returns dict(text, error, latency_s, in_tokens, out_tokens). Retries on rate limits."""
    for attempt in range(retries + 1):
        out = _call_once(model, messages, max_tokens, temperature)
        if out["error"] and attempt < retries and ("429" in str(out["debug_error"]) or "rate" in str(out["debug_error"]).lower()):
            time.sleep(15 * (attempt + 1))
            continue
        return out


def _call_once(model, messages, max_tokens, temperature):
    t0 = time.time()
    try:
        client = get_client()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                                  temperature=temperature, **_extra_args(model))
        except Exception as e:  # some models reject the reasoning args -> retry plain
            if _extra_args(model) and "reasoning" in str(e).lower():
                resp = client.chat.completions.create(model=model, messages=messages,
                                                      max_tokens=max_tokens, temperature=temperature)
            else:
                raise
        text = (resp.choices[0].message.content or "").strip()
        usage = resp.usage
        return {"text": text, "error": None, "latency_s": round(time.time() - t0, 3),
                "in_tokens": getattr(usage, "prompt_tokens", None),
                "out_tokens": getattr(usage, "completion_tokens", None),
                "debug_error": None}
    except Exception as e:
        return {"text": None, "error": API_ERROR, "latency_s": round(time.time() - t0, 3),
                "in_tokens": None, "out_tokens": None, "debug_error": repr(e)}


def answer(model, question, intent, entities, rows, few_shot=False, variant="v1"):
    """Grounded answer. Never asks the model to fill gaps: empty rows -> fixed message."""
    if not rows:
        return {"model": model, "text": "The knowledge graph has no data for that question.",
                "error": None, "latency_s": 0.0, "in_tokens": 0, "out_tokens": 0,
                "prompt": None, "few_shot": few_shot}
    messages = build_prompt(question, intent, entities, rows, few_shot, variant)
    out = call_model(model, messages)
    if out["error"]:
        out["text"] = fallback_answer(rows)
    out.update({"model": model, "prompt": messages, "few_shot": few_shot})
    return out


# ---------------------------------------------------------------------------
# Prediction explanation prompt (Section 4.c)
# ---------------------------------------------------------------------------
EXPLAIN_PERSONA = ("You are 'Pit Wall', a Formula 1 analyst who explains a machine-learning podium "
                   "prediction to non-technical fans.")

EXPLAIN_TASK = """Task:
- Explain the prediction in 4-6 plain sentences for a non-technical F1 fan.
- Say which features pushed the probability UP and which pushed it DOWN, and roughly by how much
  (use the contribution values given, in percentage points).
- A contribution shows how much the MODEL RELIES on a feature for this prediction. It is NOT a cause.
  Never say a feature "causes", "leads to" or "guarantees" a podium. Use wording like
  "the model gives weight to", "pushed the prediction up/down".
- You may mention the pre-race graph facts as background, but do not claim they caused anything.
- Do not invent any feature, value or fact that is not in the context."""


def build_explain_prompt(driver, race, prob, label, threshold, features, top_pos, top_neg,
                         global_importance, graph_facts):
    ctx = (
        f"Context:\n"
        f"Driver: {driver}\nRace: {race}\n"
        f"Predicted podium probability: {prob:.1%} (threshold {threshold}) -> predicted class: {label}\n"
        f"Feature values for this race: {json.dumps(features, ensure_ascii=False)}\n"
        f"Strongest contributions pushing UP (feature, value, contribution in percentage points): "
        f"{json.dumps(top_pos, ensure_ascii=False)}\n"
        f"Strongest contributions pushing DOWN: {json.dumps(top_neg, ensure_ascii=False)}\n"
        f"Global SHAP importance from Milestone 1 (most important first): "
        f"{json.dumps(global_importance, ensure_ascii=False)}\n"
        f"Pre-race facts from the knowledge graph (races strictly before this one): "
        f"{json.dumps(graph_facts, ensure_ascii=False)}\n"
    )
    return [{"role": "system", "content": EXPLAIN_PERSONA},
            {"role": "user", "content": ctx + "\n" + EXPLAIN_TASK}]


def explain_prediction(model, **kwargs):
    messages = build_explain_prompt(**kwargs)
    out = call_model(model, messages, max_tokens=500)
    if out["error"]:
        ups = ", ".join(f"{f} (+{c} pts)" for f, _, c in kwargs["top_pos"]) or "none"
        downs = ", ".join(f"{f} ({c} pts)" for f, _, c in kwargs["top_neg"]) or "none"
        out["text"] = (f"Predicted podium probability: {kwargs['prob']:.1%} ({kwargs['label']}). "
                       f"Features that pushed it up: {ups}. Features that pushed it down: {downs}.")
    out.update({"model": model, "prompt": messages})
    return out


# ---------------------------------------------------------------------------
# Logging (every turn)
# ---------------------------------------------------------------------------
def log_turn(record):
    os.makedirs(LOG_DIR, exist_ok=True)
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), **record}
    with open(os.path.join(LOG_DIR, "turns.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------------------
# Quick test:  python llm.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from nlu import NLU, new_session
    from retrieval import run_template

    try:
        avail = set(available_models())
        print("Groq models available:", len(avail))
        for m in MODELS:
            print(f"  {m:30} {'OK' if m in avail else 'NOT AVAILABLE - replace it in MODELS'}")
    except Exception as e:
        print("Could not reach Groq:", e)

    nlu = NLU()
    for q in ["How many wins did Hamilton have at Silverstone before 2020?",
              "Who won the 2019 German Grand Prix?"]:
        s = new_session()
        n = nlu.process(q, s)
        r = run_template(n["intent"], n["entities"])
        print(f"\n=== {q}\nrows: {r['rows'][:3]}")
        for m in MODELS:
            for fs in (False, True):
                a = answer(m, q, n["intent"], n["entities_readable"], r["rows"], few_shot=fs)
                tag = "few-shot " if fs else "zero-shot"
                err = f"  [{a['error']}: {a.get('debug_error')}]" if a["error"] else ""
                print(f"\n[{m} | {tag} | {a['latency_s']}s | in={a['in_tokens']} out={a['out_tokens']}]{err}\n{a['text']}")
