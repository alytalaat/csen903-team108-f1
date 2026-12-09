"""
retrieval.py - Graph retrieval layer (Milestone 3, Section 2)

- Parameterised Cypher templates only (no user text is ever concatenated into Cypher).
- Every template ends with LIMIT or an aggregation.
- run_template(intent, entities) picks the right template, runs it, and returns
  the trace (template name, cypher, params, rows, optional subgraph).
- load_lookups() gives the name tables used by entity extraction (nlu.py).

Entities expected (all optional unless a template requires them):
  driver_id, driver2_id, constructor_id, circuit_id   (ints, resolved by nlu.py)
  race_name  (e.g. "British Grand Prix")
  season     (int)  -> shorthand for year_from = year_to = season
  year_from, year_to (ints)
  before_date ("YYYY-MM-DD") -> only races strictly before this date (prediction path)
"""

import json
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.graph import Node, Path, Relationship

load_dotenv()

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")),
        )
    return _driver


DATABASE = os.getenv("NEO4J_DATABASE") or None

# Shared filters (constant strings, not user text)
YEARS = (
    "($year_from IS NULL OR ra.year >= $year_from) "
    "AND ($year_to IS NULL OR ra.year <= $year_to) "
    "AND ($before_date IS NULL OR ra.date < date($before_date))"
)
FINISHED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
CLASSIFIED = "r.positionText =~ '[0-9]+'"
RACE_PICK = (
    "($race_name IS NULL OR toLower(ra.name) = toLower($race_name)) "
    "AND ($circuit_id IS NULL OR EXISTS { (ra)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuit_id}) })"
)

# Every param any template may use; missing ones are sent as NULL.
ALL_PARAMS = [
    "driver_id", "driver2_id", "constructor_id", "circuit_id",
    "race_name", "season", "year_from", "year_to", "before_date",
]

# ---------------------------------------------------------------------------
# Templates
#   intent    : which intent it serves
#   requires  : entities needed; a tuple means "any one of these"
#   empty_if  : column whose 0/None means "no data" (aggregations always return a row)
#   cypher    : the query (tabular result for the LLM)
#   graph     : optional query returning nodes/relationships for the subgraph view
#   hops      : documentation for the report
# ---------------------------------------------------------------------------
TEMPLATES = {
    # 1. DRIVER PERFORMANCE ------------------------------------------------
    "driver_stats": {
        "intent": "driver_performance",
        "requires": ["driver_id"],
        "empty_if": "races",
        "hops": "Driver<-Result->Race",
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
RETURN d.forename + ' ' + d.surname AS driver,
       min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(r) AS races,
       sum(r.points) AS points,
       sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(CASE WHEN r.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole,
       round(avg(CASE WHEN {CLASSIFIED} THEN r.positionOrder END), 2) AS avg_finish_when_classified
""",
    },

    # 2. DRIVER AT A CIRCUIT (multi-hop, multi-entity) ----------------------
    "driver_circuit_record": {
        "intent": "driver_circuit_record",
        "requires": ["driver_id", "circuit_id"],
        "empty_if": "starts",
        "hops": "Driver<-Result->Race->Circuit",
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE {YEARS}
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit,
       min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(r) AS starts,
       sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       min(CASE WHEN {CLASSIFIED} THEN r.positionOrder END) AS best_finish,
       round(avg(CASE WHEN {CLASSIFIED} THEN r.positionOrder END), 2) AS avg_finish_when_classified
""",
        "graph": f"""
MATCH p1 = (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      p2 = (ra)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE {YEARS} AND r.positionOrder <= 3
RETURN p1, p2 ORDER BY ra.date DESC LIMIT 10
""",
    },

    # 3. CONSTRUCTOR PERFORMANCE / RELIABILITY (multi-hop) ------------------
    "constructor_stats": {
        "intent": "constructor_performance",
        "requires": ["constructor_id"],
        "empty_if": "entries",
        "hops": "Constructor<-Result->Race, Result->Status",
        "cypher": f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS}
WITH c, ra, r, st
WITH c.constructor_name AS constructor,
     min(ra.year) AS from_year, max(ra.year) AS to_year,
     count(DISTINCT ra) AS races, count(r) AS entries,
     sum(r.points) AS points,
     sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(CASE WHEN {FINISHED} THEN 1 ELSE 0 END) AS finishes
RETURN constructor, from_year, to_year, races, entries, points, wins, podiums, finishes,
       entries - finishes AS non_finishes,
       round(100.0 * finishes / entries, 1) AS finish_rate_pct
""",
    },

    # 4. HEAD-TO-HEAD (teammates, multi-entity) -----------------------------
    "head_to_head": {
        "intent": "head_to_head",
        "requires": ["driver_id", "driver2_id"],
        "empty_if": "shared_races",
        "hops": "Driver<-Result->Race<-Result->Driver, Result->Constructor",
        "cypher": f"""
MATCH (d1:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2_id}})
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE {YEARS} AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
RETURN d1.forename + ' ' + d1.surname AS driver_1,
       d2.forename + ' ' + d2.surname AS driver_2,
       collect(DISTINCT c.constructor_name) AS teams,
       min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(ra) AS shared_races,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
       sum(r1.points) AS driver_1_points,
       sum(r2.points) AS driver_2_points
""",
    },

    # 5. RACE RESULT / PODIUM (multi-hop via Season) ------------------------
    "race_podium": {
        "intent": "race_result",
        "requires": ["season", ("race_name", "circuit_id")],
        "empty_if": None,
        "hops": "Result->Race->Season, Result->Driver, Result->Constructor",
        "cypher": f"""
MATCH (ra:Race)-[:IN_SEASON]->(:Season {{year: $season}})
WHERE {RACE_PICK}
MATCH (r:Result)-[:FOR_RACE]->(ra), (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.positionOrder <= 3
RETURN ra.name AS race, ra.year AS season, toString(ra.date) AS date,
       r.positionOrder AS position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, r.points AS points, r.time AS race_time
ORDER BY ra.date, position
LIMIT 6
""",
        "graph": f"""
MATCH (ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
WHERE {RACE_PICK}
MATCH p1 = (r:Result)-[:FOR_RACE]->(ra), p2 = (r)-[:BY_DRIVER]->(:Driver),
      p3 = (r)-[:FOR_CONSTRUCTOR]->(:Constructor), p4 = (ra)-[:IN_SEASON]->(s)
WHERE r.positionOrder <= 3
RETURN p1, p2, p3, p4 LIMIT 6
""",
    },

    # 6. QUALIFYING & GRID --------------------------------------------------
    "grid_gainers": {
        "intent": "qualifying_grid",
        "requires": ["season", ("race_name", "circuit_id")],
        "empty_if": None,
        "hops": "Result->Race->Season, Result->Driver",
        "cypher": f"""
MATCH (ra:Race)-[:IN_SEASON]->(:Season {{year: $season}})
WHERE {RACE_PICK}
MATCH (r:Result)-[:FOR_RACE]->(ra), (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND {CLASSIFIED}
RETURN ra.name AS race, ra.year AS season, d.forename + ' ' + d.surname AS driver,
       r.grid AS grid, r.positionOrder AS finish, r.grid - r.positionOrder AS places_gained
ORDER BY places_gained DESC
LIMIT 5
""",
    },
    "driver_qualifying": {
        "intent": "qualifying_grid",
        "requires": ["driver_id"],
        "empty_if": "sessions",
        "hops": "Driver<-Qualifying->Race",
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
RETURN d.forename + ' ' + d.surname AS driver,
       min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(q) AS sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS poles,
       sum(CASE WHEN q.q3 =~ '[0-9].*' THEN 1 ELSE 0 END) AS q3_appearances,
       round(avg(q.position), 2) AS avg_quali_position
""",
    },

    # 7. PIT STOPS ------------------------------------------------------------
    "fastest_pitstops": {
        "intent": "pit_stops",
        "requires": ["season", ("race_name", "circuit_id")],
        "empty_if": None,
        "hops": "PitStop->Race->Season, PitStop->Driver",
        "cypher": f"""
MATCH (ra:Race)-[:IN_SEASON]->(:Season {{year: $season}})
WHERE {RACE_PICK}
MATCH (p:PitStop)-[:FOR_RACE]->(ra), (p)-[:BY_DRIVER]->(d:Driver)
RETURN ra.name AS race, ra.year AS season, d.forename + ' ' + d.surname AS driver,
       p.lap AS lap, p.stop AS stop_number, p.duration AS duration_s, p.milliseconds AS ms
ORDER BY p.milliseconds ASC
LIMIT 5
""",
    },
    "driver_pitstops": {
        "intent": "pit_stops",
        "requires": ["driver_id"],
        "empty_if": "total_stops",
        "hops": "Driver<-PitStop->Race",
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
WITH d, count(p) AS total_stops, count(DISTINCT ra) AS races_with_stops,
     avg(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds END) AS avg_ms,
     sum(CASE WHEN p.milliseconds >= 60000 THEN 1 ELSE 0 END) AS long_stops_excluded,
     min(ra.year) AS from_year, max(ra.year) AS to_year
RETURN d.forename + ' ' + d.surname AS driver, from_year, to_year,
       races_with_stops, total_stops,
       round(1.0 * total_stops / races_with_stops, 2) AS avg_stops_per_race,
       round(avg_ms / 1000.0, 3) AS avg_pitlane_time_s,
       long_stops_excluded
""",
    },

    # 8. SEASON & HISTORY ---------------------------------------------------
    "team_changes": {
        "intent": "season_history",
        "requires": ["year_from", "year_to"],
        "empty_if": None,
        "hops": "Driver<-Result->Race, Result->Constructor (two seasons)",
        "cypher": """
MATCH (d:Driver)<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(:Race {year: $year_from}),
      (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
WITH d, collect(DISTINCT c1.constructor_name) AS teams_before
MATCH (d)<-[:BY_DRIVER]-(r2:Result)-[:FOR_RACE]->(:Race {year: $year_to}),
      (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WITH d, teams_before, collect(DISTINCT c2.constructor_name) AS teams_after
WHERE NONE(t IN teams_after WHERE t IN teams_before)
RETURN d.forename + ' ' + d.surname AS driver, teams_before, teams_after
ORDER BY driver
LIMIT 30
""",
    },
    "season_leaders": {
        "intent": "season_history",
        "requires": ["season"],
        "empty_if": None,
        "hops": "Driver<-Result->Race->Season",
        "cypher": """
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(:Season {year: $season})
WITH d, sum(r.points) AS points,
     sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins, count(r) AS races
RETURN d.forename + ' ' + d.surname AS driver, points, wins, races
ORDER BY points DESC, wins DESC
LIMIT 5
""",
    },

    # 9. CIRCUIT FACTS (extra intent) --------------------------------------
    "circuit_info": {
        "intent": "circuit_info",
        "requires": ["circuit_id"],
        "empty_if": None,
        "hops": "Circuit<-Race, Circuit<-Race<-Result->Driver",
        "cypher": """
MATCH (c:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (ra:Race)-[:AT_CIRCUIT]->(c)
WITH c, count(ra) AS races_held, min(ra.year) AS first_year, max(ra.year) AS last_year
OPTIONAL MATCH (r:Result)-[:FOR_RACE]->(:Race)-[:AT_CIRCUIT]->(c)
WHERE r.positionOrder = 1
OPTIONAL MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH c, races_held, first_year, last_year, d, count(r) AS wins
ORDER BY wins DESC
RETURN c.circuit_name AS circuit, c.circuit_loc AS city, c.circuit_country AS country,
       races_held, first_year, last_year,
       collect(d.forename + ' ' + d.surname + ' (' + toString(wins) + ' wins)')[0..3] AS top_winners
""",
    },
}

# Intent -> templates to try, in order (first whose required entities are present wins)
INTENT_TEMPLATES = {
    "driver_performance": ["driver_stats"],
    "driver_circuit_record": ["driver_circuit_record"],
    "constructor_performance": ["constructor_stats"],
    "head_to_head": ["head_to_head"],
    "race_result": ["race_podium"],
    "qualifying_grid": ["grid_gainers", "driver_qualifying"],
    "pit_stops": ["fastest_pitstops", "driver_pitstops"],
    "season_history": ["team_changes", "season_leaders"],
    "circuit_info": ["circuit_info"],
}

RETRIEVAL_INTENTS = list(INTENT_TEMPLATES)  # + "out_of_scope", "podium_prediction" in nlu.py


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _has(entities, req):
    if isinstance(req, tuple):
        return any(entities.get(r) is not None for r in req)
    return entities.get(req) is not None


def _missing(entities, requires):
    out = []
    for req in requires:
        if not _has(entities, req):
            out.append(" or ".join(req) if isinstance(req, tuple) else req)
    return out


def choose_template(intent, entities):
    """Return (template_name, missing_list)."""
    names = INTENT_TEMPLATES.get(intent, [])
    for name in names:
        if not _missing(entities, TEMPLATES[name]["requires"]):
            return name, []
    if not names:
        return None, []
    # nothing fits: report what the first (most specific) template still needs
    best = min(names, key=lambda n: len(_missing(entities, TEMPLATES[n]["requires"])))
    return None, _missing(entities, TEMPLATES[best]["requires"])


def build_params(entities):
    p = {k: entities.get(k) for k in ALL_PARAMS}
    if p["season"] is not None:
        p["year_from"] = p["year_from"] if p["year_from"] is not None else p["season"]
        p["year_to"] = p["year_to"] if p["year_to"] is not None else p["season"]
    return p


def _plain(v):
    """Make values JSON/Streamlit friendly (neo4j dates -> str)."""
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if hasattr(v, "iso_format"):
        return v.iso_format()
    return v


def _to_graph(records):
    """Collect nodes/edges from any Node / Relationship / Path values."""
    nodes, edges = {}, {}

    def add_node(n):
        props = _plain(dict(n))
        label = next(iter(n.labels), "")
        caption = (
            props.get("surname") or props.get("constructor_name") or props.get("circuit_name")
            or (f"{props.get('name')} {props.get('year')}" if label == "Race" else None)
            or (str(props.get("year")) if label == "Season" else None)
            or (f"P{props.get('positionOrder')}" if label == "Result" else label)
        )
        nodes[n.element_id] = {"id": n.element_id, "label": label, "caption": caption, "props": props}

    def add_rel(r):
        add_node(r.start_node)
        add_node(r.end_node)
        edges[r.element_id] = {
            "source": r.start_node.element_id,
            "target": r.end_node.element_id,
            "type": r.type,
            "statement": f"({next(iter(r.start_node.labels))})-[:{r.type}]->({next(iter(r.end_node.labels))})",
        }

    for rec in records:
        for v in rec.values():
            if isinstance(v, Path):
                for n in v.nodes:
                    add_node(n)
                for r in v.relationships:
                    add_rel(r)
            elif isinstance(v, Relationship):
                add_rel(v)
            elif isinstance(v, Node):
                add_node(v)
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


def _is_empty(rows, empty_if):
    if not rows:
        return True
    if empty_if:
        val = rows[0].get(empty_if)
        return val in (None, 0)
    return False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_template(intent, entities):
    """
    Returns a dict:
      status   : "ok" | "empty" | "missing" | "no_template"
      template, cypher, params, rows, graph (or None), missing (list)
    """
    name, missing = choose_template(intent, entities)
    if name is None:
        return {"status": "missing" if missing else "no_template", "missing": missing,
                "template": None, "cypher": None, "params": None, "rows": [], "graph": None}

    t = TEMPLATES[name]
    params = build_params(entities)
    with get_driver().session(database=DATABASE) as s:
        rows = [_plain(r.data()) for r in s.run(t["cypher"], params)]
        graph = None
        if t.get("graph") and not _is_empty(rows, t["empty_if"]):
            graph = _to_graph(list(s.run(t["graph"], params)))

    status = "empty" if _is_empty(rows, t["empty_if"]) else "ok"
    return {"status": status, "template": name, "cypher": t["cypher"].strip(),
            "params": params, "rows": rows if status == "ok" else [], "graph": graph,
            "missing": []}


def prediction_facts(driver_id, constructor_id, circuit_id, race_date):
    """Pre-race graph facts for the explainer: only races strictly before race_date."""
    year = int(race_date[:4])
    facts = {}
    if driver_id and circuit_id:
        facts["driver_at_circuit"] = run_template(
            "driver_circuit_record",
            {"driver_id": driver_id, "circuit_id": circuit_id, "before_date": race_date})
    if constructor_id:
        facts["constructor_last_3_seasons"] = run_template(
            "constructor_performance",
            {"constructor_id": constructor_id, "year_from": year - 3, "before_date": race_date})
    return facts


# ---------------------------------------------------------------------------
# Lookup tables for entity extraction (cached to lookups.json)
# ---------------------------------------------------------------------------
LOOKUP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lookups.json")


def load_lookups(refresh=False):
    if os.path.exists(LOOKUP_FILE) and not refresh:
        with open(LOOKUP_FILE, encoding="utf-8") as f:
            return json.load(f)
    q = {
        "drivers": """MATCH (d:Driver)
                      OPTIONAL MATCH (d)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(ra:Race)
                      RETURN d.driverId AS id, d.forename AS forename, d.surname AS surname,
                             d.code AS code, d.driverRef AS ref,
                             min(ra.year) AS first_year, max(ra.year) AS last_year""",
        "constructors": """MATCH (c:Constructor)
                           OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(ra:Race)
                           RETURN c.constructorId AS id, c.constructor_name AS name,
                                  c.constructorRef AS ref,
                                  min(ra.year) AS first_year, max(ra.year) AS last_year""",
        "circuits": """MATCH (c:Circuit) RETURN c.circuitId AS id, c.circuit_name AS name,
                       c.circuit_loc AS city, c.circuit_country AS country, c.circuitRef AS ref""",
        "race_names": "MATCH (r:Race) RETURN DISTINCT r.name AS name ORDER BY name",
        "seasons": "MATCH (s:Season) RETURN min(s.year) AS min_year, max(s.year) AS max_year",
    }
    out = {}
    with get_driver().session(database=DATABASE) as s:
        for k, cy in q.items():
            out[k] = [_plain(r.data()) for r in s.run(cy)]
    out["seasons"] = out["seasons"][0]
    with open(LOOKUP_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


# ---------------------------------------------------------------------------
# Quick self-test:  python retrieval.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    lk = load_lookups(refresh=True)
    print(f"Lookups: {len(lk['drivers'])} drivers, {len(lk['constructors'])} constructors, "
          f"{len(lk['circuits'])} circuits, seasons {lk['seasons']}")

    def did(ref):
        return next(d["id"] for d in lk["drivers"] if d["ref"] == ref)

    def cid(ref):
        return next(c["id"] for c in lk["constructors"] if c["ref"] == ref)

    def tid(ref):
        return next(c["id"] for c in lk["circuits"] if c["ref"] == ref)

    tests = [
        ("driver_performance", {"driver_id": did("leclerc"), "season": 2022}),
        ("driver_circuit_record", {"driver_id": did("hamilton"), "circuit_id": tid("silverstone"), "year_to": 2019}),
        ("constructor_performance", {"constructor_id": cid("williams"), "year_from": 2014, "year_to": 2021}),
        ("head_to_head", {"driver_id": did("norris"), "driver2_id": did("ricciardo"), "constructor_id": cid("mclaren")}),
        ("race_result", {"race_name": "German Grand Prix", "season": 2019}),
        ("qualifying_grid", {"circuit_id": tid("monza"), "season": 2021}),
        ("qualifying_grid", {"driver_id": did("max_verstappen"), "season": 2023}),
        ("pit_stops", {"race_name": "Qatar Grand Prix", "season": 2023}),
        ("pit_stops", {"driver_id": did("hamilton"), "season": 2021}),
        ("season_history", {"year_from": 2020, "year_to": 2021}),
        ("season_history", {"season": 2021}),
        ("circuit_info", {"circuit_id": tid("monaco")}),
        ("race_result", {"race_name": "German Grand Prix", "season": 2022}),   # expect empty
        ("race_result", {"race_name": "German Grand Prix"}),                   # expect missing season
    ]
    for intent, ents in tests:
        res = run_template(intent, ents)
        print(f"\n### {intent} -> {res['template']} [{res['status']}] missing={res['missing']}")
        for row in res["rows"][:5]:
            print("   ", row)
        if res["graph"]:
            print(f"    graph: {len(res['graph']['nodes'])} nodes, {len(res['graph']['edges'])} edges")
    get_driver().close()
