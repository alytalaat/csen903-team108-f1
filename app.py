"""
app.py - Streamlit interface (Milestone 3, Section 5)

Run:  streamlit run app.py

Chat view : question -> intent/entities -> Cypher template -> two LLM answers side by side,
            retrieval trace (intent, entities, Cypher + params, raw rows, subgraph),
            entity cache, clarifying questions, out-of-domain refusal.
Prediction: pre-filled from chat or manual input, validation, probability + class + actual
            finish, live SHAP plot beside the LLM explanation.
"""

import json
import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import llm
from nlu import NLU, new_session
from prediction import FEATURE_INFO, PodiumPredictor, actual_finish
from retrieval import load_lookups, prediction_facts, run_template

st.set_page_config(page_title="Pit Wall: F1 Graph-RAG Assistant", page_icon="🏁", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading name tables...")
def get_lookups():
    return load_lookups()


@st.cache_resource(show_spinner="Loading the intent classifier...")
def get_nlu(method):
    return NLU(method=method, lookups=get_lookups())


@st.cache_resource(show_spinner="Loading the podium model...")
def get_predictor():
    return PodiumPredictor()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("messages", [])            # chat history
ss.setdefault("nlu_session", new_session())
ss.setdefault("view", "Chat")
ss.setdefault("prefill", None)           # entities handed from the chat to the prediction view
ss.setdefault("pred_result", None)

lookups = get_lookups()
DRIVER_NAME = {d["id"]: f"{d['forename']} {d['surname']}" for d in lookups["drivers"]}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏁 Pit Wall")
    st.caption("F1 Graph-RAG assistant · Neo4j knowledge graph + Milestone 1 podium model")
    ss.view = st.radio("View", ["Chat", "Prediction"], index=0 if ss.view == "Chat" else 1, horizontal=True)

    st.subheader("Language models")
    model_a = st.selectbox("Model A", llm.MODELS, index=llm.MODELS.index("openai/gpt-oss-120b")
                           if "openai/gpt-oss-120b" in llm.MODELS else 0)
    model_b = st.selectbox("Model B", llm.MODELS, index=llm.MODELS.index("qwen/qwen3.8-27b")
                           if "qwen/qwen3.8-27b" in llm.MODELS else min(1, len(llm.MODELS) - 1))
    few_shot = st.toggle("Few-shot prompt", value=True)
    method = st.radio("Intent classifier", ["embedding", "rules"], horizontal=True,
                      help="Deployed: embedding (all-MiniLM-L6-v2 nearest intent, entity masking, thresholds "
                           "calibrated leave-one-out). Rules = keyword/pattern baseline. See the report.")

    st.subheader("Entity cache")
    nlu_obj = get_nlu(method)
    cache = nlu_obj.extractor.describe(ss.nlu_session["cache"])
    st.write(f"**Intent:** `{ss.nlu_session.get('intent') or '-'}`")
    if cache:
        st.table(pd.DataFrame({"slot": list(cache), "value": [str(v) for v in cache.values()]}))
    else:
        st.caption("empty")
    if st.button("Clear conversation"):
        ss.messages, ss.nlu_session, ss.prefill, ss.pred_result = [], new_session(), None, None
        st.rerun()


# ---------------------------------------------------------------------------
# Trace rendering
# ---------------------------------------------------------------------------
LABEL_COLOR = {"Driver": "#2a78d6", "Constructor": "#eb6834", "Circuit": "#1baf7a", "Race": "#8e44ad",
               "Season": "#f1c40f", "Result": "#8a8986", "Qualifying": "#16a085", "PitStop": "#c0392b",
               "Status": "#7f8c8d"}


def draw_subgraph(graph):
    from pyvis.network import Network
    net = Network(height="420px", width="100%", directed=True, bgcolor="#ffffff")
    for n in graph["nodes"]:
        net.add_node(n["id"], label=str(n["caption"]), title=f"{n['label']}: {json.dumps(n['props'], default=str)[:300]}",
                     color=LABEL_COLOR.get(n["label"], "#999"), shape="dot", size=16)
    for e in graph["edges"]:
        net.add_edge(e["source"], e["target"], label=e["type"], arrows="to", font={"size": 9})
    net.toggle_physics(True)
    components.html(net.generate_html(), height=440, scrolling=False)


def render_trace(trace):
    with st.expander("🔎 Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Intent:** `{trace['intent']}`")
        c1.markdown(f"**Template:** `{trace['template']}`")
        c2.markdown("**Extracted entities:**")
        c2.json(trace["entities"])
        st.markdown("**Cypher query**")
        st.code(trace["cypher"], language="cypher")
        st.markdown("**Parameters**")
        st.json({k: v for k, v in trace["params"].items() if v is not None})
        st.markdown("**Raw results**")
        if trace["rows"]:
            st.dataframe(pd.DataFrame(trace["rows"]), use_container_width=True)
        else:
            st.caption("no rows")
        g = trace.get("graph")
        if g and g["nodes"]:
            st.markdown("**Retrieved subgraph**")
            draw_subgraph(g)
            t1, t2 = st.columns(2)
            t1.markdown("Nodes")
            t1.dataframe(pd.DataFrame([{"label": n["label"], "name": n["caption"]} for n in g["nodes"]]),
                         use_container_width=True, hide_index=True)
            t2.markdown("Edges")
            t2.dataframe(pd.DataFrame([{"from": next(n["caption"] for n in g["nodes"] if n["id"] == e["source"]),
                                        "relationship": e["type"],
                                        "to": next(n["caption"] for n in g["nodes"] if n["id"] == e["target"])}
                                       for e in g["edges"]]), use_container_width=True, hide_index=True)
            st.markdown("Relationship statements: " + ", ".join(f"`{s}`" for s in sorted({e['statement'] for e in g['edges']})))


def render_answers(answers):
    cols = st.columns(len(answers))
    for col, a in zip(cols, answers):
        with col:
            st.markdown(f"**`{a['model']}`**")
            if a.get("error"):
                st.error(llm.API_ERROR)
            st.markdown(a["text"])
            if a.get("latency_s") and not a.get("error"):
                st.caption(f"{a['latency_s']} s · {a['in_tokens']} in / {a['out_tokens']} out tokens")


# ---------------------------------------------------------------------------
# Chat turn
# ---------------------------------------------------------------------------
def handle_message(text):
    ss.messages.append({"role": "user", "content": text})
    nlu = get_nlu(method)
    n = nlu.process(text, ss.nlu_session)
    log = {"user_message": text, "status": n["status"], "intent": n["intent"], "entities": n["entities_readable"],
           "classifier": method}

    if n["status"] in ("out_of_scope", "rephrase", "clarify"):
        ss.messages.append({"role": "assistant", "content": n["reply"], "kind": n["status"]})
        llm.log_turn({**log, "answer": n["reply"]})
        return

    if n["intent"] == "podium_prediction":
        ss.prefill = dict(n["entities"])
        ss.pred_result = None
        ss.view = "Prediction"
        msg = "Opening the prediction view with the details from your message. Check the inputs and press **Predict**."
        ss.messages.append({"role": "assistant", "content": msg, "kind": "prediction"})
        llm.log_turn({**log, "answer": msg})
        return

    r = run_template(n["intent"], n["entities"])
    trace = {"intent": n["intent"], "entities": n["entities_readable"], "template": r["template"],
             "cypher": r["cypher"], "params": r["params"], "rows": r["rows"], "graph": r["graph"]}
    if r["status"] != "ok":
        msg = "The knowledge graph has no data for that question."
        ss.messages.append({"role": "assistant", "content": msg, "trace": trace, "kind": "empty",
                            "note": n.get("note")})
        llm.log_turn({**log, "template": r["template"], "cypher": r["cypher"], "params": r["params"],
                      "results": [], "answer": msg})
        return

    answers = []
    for m in dict.fromkeys([model_a, model_b]):  # the same model twice -> one call
        a = llm.answer(m, text, n["intent"], n["entities_readable"], r["rows"], few_shot=few_shot)
        answers.append(a)
        llm.log_turn({**log, "template": r["template"], "cypher": r["cypher"], "params": r["params"],
                      "results": r["rows"], "prompt": a["prompt"], "answer": a["text"], "model": m,
                      "few_shot": few_shot, "error": a["error"], "latency_s": a["latency_s"],
                      "in_tokens": a["in_tokens"], "out_tokens": a["out_tokens"]})
    ss.messages.append({"role": "assistant", "answers": answers, "trace": trace, "kind": "answer",
                        "note": n.get("note")})


# ---------------------------------------------------------------------------
# CHAT VIEW
# ---------------------------------------------------------------------------
def chat_view():
    st.header("💬 Ask the knowledge graph")
    st.caption("Drivers, teams, races, circuits, qualifying, pit stops and seasons (1950–2024). "
               "Try: *How many wins did Hamilton have at Silverstone before 2020?* then *What about Verstappen?*")
    for m in ss.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            elif m.get("kind") == "answer":
                if m.get("note"):
                    st.info(m["note"])
                render_answers(m["answers"])
                render_trace(m["trace"])
            else:
                if m.get("note"):
                    st.info(m["note"])
                st.markdown(m["content"])
                if m.get("trace"):
                    render_trace(m["trace"])

    if prompt := st.chat_input("Ask about F1..."):
        with st.spinner("Thinking..."):
            handle_message(prompt)
        st.rerun()


# ---------------------------------------------------------------------------
# PREDICTION VIEW
# ---------------------------------------------------------------------------
def prediction_view():
    pp = get_predictor()
    st.header("🏆 Podium prediction")
    st.caption(f"Model: {pp.meta['model_name']} from Milestone 1 (loaded from file, never retrained) · "
               f"threshold {pp.threshold:.3f} chosen on the validation seasons.")

    pre = ss.prefill or {}
    table = pp.table

    # --- 1) which driver and race --------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    seasons = sorted(table["year"].unique(), reverse=True)
    season_default = pre.get("season") if pre.get("season") in seasons else seasons[0]
    season = c1.selectbox("Season", seasons, index=seasons.index(season_default))
    races = table[table["year"] == season].sort_values("date")["name"].unique().tolist()
    race_default = pre.get("race_name")
    if not race_default and pre.get("circuit_id"):
        hit = table[(table["year"] == season) & (table["circuitId"] == pre["circuit_id"])]
        race_default = hit["name"].iloc[0] if len(hit) else None
    race = c2.selectbox("Race", races, index=races.index(race_default) if race_default in races else 0)
    entrants = table[(table["year"] == season) & (table["name"] == race)]["driverId"].tolist()
    entrants = sorted(entrants, key=lambda i: DRIVER_NAME.get(i, ""))
    drv_default = pre.get("driver_id")
    driver = c3.selectbox("Driver", entrants, format_func=lambda i: DRIVER_NAME.get(i, str(i)),
                          index=entrants.index(drv_default) if drv_default in entrants else 0)
    if pre.get("driver_id") and pre["driver_id"] not in entrants:
        st.warning(f"{DRIVER_NAME.get(pre['driver_id'])} did not start the {season} {race} in the data. "
                   "Pick another driver or race, or enter the features manually.")

    found = pp.lookup(driver, race, season)
    known = found[0] if found else {}
    info = found[1] if found else None
    user_grid = pre.get("grid") if pre.get("driver_id") == driver else None

    mode = st.radio("Inputs", ["Pre-filled from the data (edit any value)", "Enter all features manually"],
                    horizontal=True)
    manual = mode.startswith("Enter")
    if manual:
        st.caption("Enter every value yourself. Empty boxes are refused. The gray hint is the training median; "
                   "hover the ? for the meaning and the valid range of each feature.")
    else:
        st.caption("**Black** = given in your chat message. *Gray = default you did not supply: this driver's pre-race "
                   "value computed from the Milestone 1 tables (M1 leakage rules), or the training median if the race "
                   "is not in the data.* Edit any value before pressing Predict.")

    # --- 2) feature form -------------------------------------------------------------------------
    values, defaults_used = {}, []
    allow_missing = []
    cols = st.columns(3)
    for i, f in enumerate(pp.features):
        label, unit, help_txt, kind = FEATURE_INFO[f]
        r = pp.ranges[f]
        if manual:                                   # B) manual mode: empty boxes, nothing pre-filled
            start, supplied, tag = None, True, ""
        elif f == "grid_pos" and user_grid is not None:
            start, supplied, tag = float(user_grid), True, " (from your message)"
        elif known.get(f) is not None:               # A) not supplied by the user -> gray default
            start, supplied, tag = float(known[f]), False, " (default: pre-race data)"
        else:
            start, supplied, tag = float(r["median"]), False, " (default: training median)"
        with cols[i % 3]:
            color = "inherit" if supplied else "#9a9a9a"
            st.markdown(f"<span style='color:{color};font-size:0.9rem'>{label} [{unit}]{tag}</span>",
                        unsafe_allow_html=True)
            if f in ("quali_gap_pct", "drv_circuit_podium_rate"):
                none_label = "No qualifying time" if f == "quali_gap_pct" else "First visit to this circuit"
                is_none = st.checkbox(none_label, value=(not manual and found is not None and known.get(f) is None),
                                      key=f"none_{f}_{driver}_{race}_{season}_{manual}")
                if is_none:
                    values[f] = None
                    allow_missing.append(f)
                    continue
            step = 1.0 if kind == "int" else 0.01
            # no min/max on the widget, so that out-of-range values reach validation and get a clear message
            v = st.number_input(label, value=start, step=step, format="%.0f" if kind == "int" else "%.3f",
                                placeholder=f"e.g. {r['median']:g}" if manual else None,
                                help=f"{help_txt} Valid range: {r['min']}–{r['max']} (observed 1950–2024).",
                                label_visibility="collapsed", key=f"in_{f}_{driver}_{race}_{season}_{manual}")
            values[f] = v
            if not supplied:
                defaults_used.append(f)

    # --- 3) predict ------------------------------------------------------------------------------
    if st.button("Predict", type="primary"):
        errors = pp.validate(values, allow_missing=allow_missing)
        if errors:
            ss.pred_result = None
            st.error(f"**Cannot predict: {len(errors)} input(s) need fixing.** No probability is returned.\n\n"
                     + "\n".join(f"- {e}" for e in errors))
            st.stop()
        with st.spinner("Scoring and explaining..."):
            pred = pp.predict(values)
            ex = pp.explain(values)
            facts = {}
            if info:
                try:
                    raw = prediction_facts(info["driverId"], info["constructorId"], info["circuitId"], info["date"])
                    facts = {k: v["rows"] for k, v in raw.items() if v["status"] == "ok"}
                except Exception:
                    facts = {}
            actual = None
            if info:
                try:
                    actual = actual_finish(info["raceId"], info["driverId"])
                except Exception:
                    actual = None
            exp = llm.explain_prediction(
                model_a, driver=DRIVER_NAME.get(driver), race=f"{season} {race}", prob=pred["probability"],
                label=pred["label"], threshold=round(pp.threshold, 3),
                features={k: (None if v is None else round(v, 3)) for k, v in values.items()},
                top_pos=ex["top_pos"], top_neg=ex["top_neg"], global_importance=pp.global_importance(),
                graph_facts=facts)
            llm.log_turn({"user_message": "[prediction]", "intent": "podium_prediction",
                          "entities": {"driver": DRIVER_NAME.get(driver), "race": f"{season} {race}"},
                          "features": values, "defaults_used": defaults_used, "probability": pred["probability"],
                          "label": pred["label"], "top_pos": ex["top_pos"], "top_neg": ex["top_neg"],
                          "graph_facts": facts, "prompt": exp["prompt"], "answer": exp["text"], "model": model_a,
                          "error": exp["error"], "latency_s": exp["latency_s"], "in_tokens": exp["in_tokens"],
                          "out_tokens": exp["out_tokens"]})
            ss.pred_result = {"pred": pred, "ex": ex, "exp": exp, "actual": actual, "facts": facts,
                              "who": f"{DRIVER_NAME.get(driver)} · {season} {race}"}

    res = ss.pred_result
    if res:
        st.divider()
        p = res["pred"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Podium probability", f"{p['probability']:.1%}")
        m2.metric("Predicted class", p["label"].upper())
        if res["actual"]:
            a = res["actual"]
            m3.metric("Actual finish", f"P{a['position']}" if str(a["position_text"]).isdigit()
                      else f"{a['position_text']} ({a['status']})")
        else:
            m3.metric("Actual finish", "unknown")
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("**Local SHAP explanation** (contribution of each input to this prediction)")
            st.pyplot(get_predictor().shap_figure(res["ex"]["shap"]), clear_figure=True)
        with right:
            st.markdown(f"**Explanation** · `{res['exp']['model']}`")
            if res["exp"]["error"]:
                st.error(llm.API_ERROR)
            st.markdown(res["exp"]["text"])
            st.caption("A large contribution means the model relies on that input; it is not a cause of a podium.")
            if res["facts"]:
                with st.expander("Pre-race graph facts used (races strictly before this one)"):
                    st.json(res["facts"])


# ---------------------------------------------------------------------------
if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
