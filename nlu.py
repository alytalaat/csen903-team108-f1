"""
nlu.py - Input preprocessing (Milestone 3, Section 1)

1.a Intent classification - two approaches on the same label set:
    * RuleClassifier       : keyword / pattern rules (+ paraphrase patterns)
    * EmbeddingClassifier  : nearest intent by cosine similarity, with a minimum
                             score and a margin; low confidence -> ask to rephrase
1.b Entity extraction      : drivers, constructors, circuits, races (GP name + year),
                             seasons / year ranges, grid position (prediction)
    + session cache, follow-ups, clarification for missing / ambiguous entities

Main entry point:  NLU.process(message, session) -> dict
"""

import re
import unicodedata

from retrieval import TEMPLATES, choose_template, load_lookups

# ---------------------------------------------------------------------------
# Intent label set
# ---------------------------------------------------------------------------
INTENTS = {
    "driver_performance": "A driver's points, wins, podiums, races or average finish in a season or career",
    "driver_circuit_record": "A driver's record (wins, podiums, average finish) at one specific circuit",
    "constructor_performance": "A team's points, wins, podiums or reliability (finish rate / DNFs) over a period",
    "head_to_head": "Compare two drivers in races they shared as teammates (who finished ahead)",
    "race_result": "Winner / podium of a specific Grand Prix in a specific year",
    "qualifying_grid": "Pole positions, Q3 appearances, qualifying position, or places gained from the grid",
    "pit_stops": "Fastest pit stops in a race, or a driver's average number / duration of stops",
    "season_history": "Season points leaders, or drivers who changed teams between two seasons",
    "circuit_info": "Where a circuit is, how many races it hosted, first/last year, most successful winners",
    "podium_prediction": "Predict whether a driver will finish on the podium in a race (opens the prediction view)",
    "out_of_scope": "Anything the F1 knowledge graph cannot answer, or not about Formula 1",
}

# Example phrasings used ONLY to build the embedding classifier.
# (The evaluation set in eval/ must be phrased differently.)
EXAMPLES = {
    "driver_performance": [
        "How many points did Leclerc score in 2022?",
        "How many races has Alonso won in his career?",
        "Number of podiums for Vettel in 2013",
        "What was Bottas's average finishing position in 2019?",
        "How did Russell do in the 2023 season?",
        "Total wins for Verstappen in 2023",
        "Career podium count of Raikkonen",
    ],
    "driver_circuit_record": [
        "How many times did Hamilton win at Silverstone?",
        "What is Alonso's record at Monaco?",
        "Average finish of Leclerc at Monza",
        "How many podiums has Perez had in Baku?",
        "How does Verstappen usually do at Zandvoort?",
        "Vettel's wins at Singapore before 2015",
    ],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?",
        "How many points did Ferrari score in 2018?",
        "How many DNFs did Haas have in 2019?",
        "What was McLaren's finish rate from 2015 to 2017?",
        "How many wins did Mercedes get in 2016?",
        "Red Bull podiums in 2021",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Compare Hamilton and Bottas as teammates",
        "Vettel vs Leclerc at Ferrari",
        "Head to head between Verstappen and Perez",
        "Did Alonso beat Ocon more often when they were teammates?",
        "Teammate battle Russell versus Hamilton",
    ],
    "race_result": [
        "Who won the 2019 German Grand Prix?",
        "What was the podium of the 2021 Abu Dhabi Grand Prix?",
        "Top three at the 2020 Turkish Grand Prix",
        "Who finished second in the 2018 Brazilian Grand Prix?",
        "Results of the 2016 Spanish Grand Prix",
        "Winner of the race at Interlagos in 2012",
    ],
    "qualifying_grid": [
        "How many pole positions did Leclerc get in 2022?",
        "Which driver gained the most places from the grid at Monza in 2021?",
        "How many times did Norris reach Q3 in 2020?",
        "What was Sainz's average qualifying position in 2023?",
        "Biggest climb from the starting grid at the 2016 Brazilian Grand Prix",
        "Poles for Hamilton in 2015",
    ],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
        "How many pit stops did Hamilton make on average in 2021?",
        "Quickest stops in the 2019 Brazilian Grand Prix",
        "Average pit lane time for Verstappen in 2022",
        "Who had the shortest pit stop at Monza in 2020?",
        "How often did Alonso pit per race in 2018?",
    ],
    "season_history": [
        "Which drivers changed teams between 2020 and 2021?",
        "Who led the championship points in 2016?",
        "Who scored the most points in the 2012 season?",
        "Drivers who switched teams from 2018 to 2019",
        "Top five drivers by points in 2010",
        "Who were the title contenders in 2021?",
    ],
    "circuit_info": [
        "Where is the Suzuka circuit?",
        "How many Grands Prix has Monza hosted?",
        "In which country is Interlagos?",
        "When was the first race held at Silverstone?",
        "Who has won the most at Monaco?",
        "Tell me about the Spa circuit",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix",
        "Will Leclerc finish on the podium at Monza 2024?",
        "What are Piastri's chances of a podium in Singapore 2024?",
        "Podium probability for Sainz starting third at the 2024 Australian Grand Prix",
        "Can Russell get a podium at Silverstone 2024 from P5?",
        "Run the podium model for Hamilton at the 2024 British Grand Prix",
    ],
    "out_of_scope": [
        "What's the weather in Cairo today?",
        "How much does Hamilton earn per year?",
        "Who will win the 2026 championship?",
        "Which tyre compound did Verstappen use at Monza?",
        "Recommend a good restaurant",
        "Who won the Champions League in 2020?",
        "What is Leclerc's girlfriend's name?",
        "Explain how a turbo engine works",
    ],
}

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def norm(text):
    """lowercase, strip accents, keep letters/digits/spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _blank(text, start, end):
    return text[:start] + " " * (end - start) + text[end:]


def _find(phrase, text):
    """Word-boundary search of a normalised phrase in normalised text -> match or None."""
    if not phrase:
        return None
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text)


# Words that must never be read as a driver surname
SURNAME_STOPWORDS = {
    "the", "will", "most", "grand", "prix", "race", "races", "points", "won", "win", "wins",
    "more", "often", "team", "teams", "pole", "poles", "fast", "best", "rate", "between",
    "before", "after", "season", "many", "much", "place", "places", "gained", "stop", "stops",
    "held", "where", "which", "who", "what", "how", "circuit", "first", "last", "time", "times",
    "driver", "drivers", "champion", "leader",
}

CONSTRUCTOR_ALIASES = {  # alias -> constructorRef
    "redbull": "red_bull", "red bull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull",
    "merc": "mercedes", "mercedes amg": "mercedes", "mercedesamg": "mercedes", "amg": "mercedes",
    "aston": "aston_martin", "aston martin": "aston_martin",
    "alpha tauri": "alphatauri", "alphatauri": "alphatauri",
    "toro rosso": "toro_rosso", "tororosso": "toro_rosso",
    "racing bulls": "rb", "visa cash app rb": "rb",
    "alfa": "alfa", "alfa romeo": "alfa", "kick sauber": "sauber", "stake": "sauber",
    "force india": "force_india", "racing point": "racing_point",
    "alpine": "alpine", "haas": "haas", "williams": "williams", "mclaren": "mclaren",
    "ferrari": "ferrari", "scuderia ferrari": "ferrari", "renault": "renault", "sauber": "sauber",
}

CIRCUIT_ALIASES = {  # alias -> circuitRef
    "spa": "spa", "spa francorchamps": "spa", "cota": "americas", "austin": "americas",
    "circuit of the americas": "americas", "interlagos": "interlagos", "imola": "imola",
    "suzuka": "suzuka", "baku": "baku", "jeddah": "jeddah", "zandvoort": "zandvoort",
    "hungaroring": "hungaroring", "budapest": "hungaroring", "monza": "monza",
    "silverstone": "silverstone", "monaco": "monaco", "albert park": "albert_park",
    "melbourne": "albert_park", "red bull ring": "red_bull_ring", "spielberg": "red_bull_ring",
    "yas marina": "yas_marina", "abu dhabi": "yas_marina", "las vegas": "vegas", "vegas": "vegas",
    "miami": "miami", "losail": "losail", "lusail": "losail", "catalunya": "catalunya",
    "barcelona": "catalunya", "sakhir": "bahrain", "shanghai": "shanghai", "singapore": "marina_bay",
    "marina bay": "marina_bay", "montreal": "villeneuve", "circuit gilles villeneuve": "villeneuve",
    "paul ricard": "ricard", "hockenheim": "hockenheimring", "nurburgring": "nurburgring",
    "sochi": "sochi", "portimao": "portimao", "mugello": "mugello", "istanbul": "istanbul",
    "sepang": "sepang", "mexico city": "rodriguez", "hermanos rodriguez": "rodriguez",
}

MODERN_ERA = 2010  # tie-break rule for surnames shared by several drivers (see resolve_driver)
CIRCUIT_INTENTS = {"driver_circuit_record", "circuit_info"}  # intents whose template needs a circuit

YEAR = r"(19[5-9]\d|20\d\d)"
FOLLOWUP_RE = re.compile(
    r"^\s*(and|what about|how about|same for|same but|also|ok and|now)\b"
    r"|^\W*(in\s+)?" + YEAR + r"\W*$"
    r"|\b(he|him|his|she|her|they|them|their)\b",
    re.I,
)
PRONOUN_RE = re.compile(r"\b(he|him|his|she|her)\b", re.I)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------
class EntityExtractor:
    def __init__(self, lookups):
        self.lk = lookups
        self.drivers = {d["id"]: d for d in lookups["drivers"]}
        self.constructors = {c["id"]: c for c in lookups["constructors"]}
        self.circuits = {c["id"]: c for c in lookups["circuits"]}

        # --- race names: "british" -> "British Grand Prix"
        self.race_prefixes = {}
        for r in lookups["race_names"]:
            name = r["name"]
            prefix = norm(re.sub(r"grand prix", "", name, flags=re.I))
            if prefix:
                self.race_prefixes[prefix] = name

        # --- circuits: phrase -> circuitId
        ref_to_circuit = {c["ref"]: c["id"] for c in lookups["circuits"]}
        self.circuit_index = {}
        for c in lookups["circuits"]:
            for phrase in (c["name"], c["city"], c["ref"]):
                if phrase:
                    self.circuit_index.setdefault(norm(phrase), c["id"])
        by_country = {}
        for c in lookups["circuits"]:
            by_country.setdefault(norm(c["country"]), []).append(c["id"])
        for country, ids in by_country.items():  # a country only counts if it has one circuit
            if len(ids) == 1:
                self.circuit_index.setdefault(country, ids[0])
        for alias, ref in CIRCUIT_ALIASES.items():
            if ref in ref_to_circuit:
                self.circuit_index[norm(alias)] = ref_to_circuit[ref]

        # --- constructors: phrase -> list of ids (same name can be several ids)
        ref_to_cons = {c["ref"]: c["id"] for c in lookups["constructors"]}
        self.cons_index = {}
        for c in lookups["constructors"]:
            for phrase in (c["name"], c["ref"]):
                self.cons_index.setdefault(norm(phrase), set()).add(c["id"])
        for alias, ref in CONSTRUCTOR_ALIASES.items():
            if ref in ref_to_cons:
                self.cons_index[norm(alias)] = {ref_to_cons[ref]}

        # --- drivers: full names and surnames -> ids
        self.driver_full, self.driver_surname = {}, {}
        for d in lookups["drivers"]:
            full = norm(f"{d['forename']} {d['surname']}")
            self.driver_full.setdefault(full, set()).add(d["id"])
            if "_" in d["ref"]:  # multi-word refs only ("max_verstappen"); "verstappen" alone is ambiguous
                self.driver_full.setdefault(norm(d["ref"]), set()).add(d["id"])
            sur = norm(d["surname"])
            if sur not in SURNAME_STOPWORDS:
                self.driver_surname.setdefault(sur, set()).add(d["id"])

        # A team name that is also a driver surname ("Hill", "Brabham", "Surtees") is read as the
        # driver, unless it is one of the curated team aliases ("williams", "mclaren", ...).
        curated = {norm(a) for a in CONSTRUCTOR_ALIASES}
        for phrase in list(self.cons_index):
            if phrase in self.driver_surname and phrase not in curated:
                del self.cons_index[phrase]
        # Same for circuits: "Villeneuve" / "Rodriguez" alone are drivers; the circuits stay reachable
        # by their full name, city or curated alias ("Circuit Gilles Villeneuve", "Montreal").
        curated_c = {norm(a) for a in CIRCUIT_ALIASES}
        for phrase in list(self.circuit_index):
            if (phrase in self.driver_surname or phrase in self.driver_full) and phrase not in curated_c:
                del self.circuit_index[phrase]
        self.assumptions = []  # filled by extract(): drivers chosen by the modern-era tie-break

    # -- helpers ------------------------------------------------------------
    def _scan(self, text, index):
        """Longest-phrase-first scan. Returns ([(start, value)], text_with_matches_blanked)."""
        hits = []
        for phrase in sorted(index, key=len, reverse=True):
            m = _find(phrase, text)
            while m:
                hits.append((m.start(), index[phrase]))
                text = _blank(text, m.start(), m.end())
                m = _find(phrase, text)
        return sorted(hits, key=lambda h: h[0]), text

    def resolve_driver(self, ids, years, strict=False):
        """Several drivers share the surname -> pick or ask.
        1) a year is given: keep those who raced in it; if a single season or a closed range
           ("2004", "2014 to 2021") is given and more than one remains, ASK;
        2) no year, or an open range ("before 2020"): if exactly one raced in the modern era
           (last season >= 2010), take it;
        3) otherwise ask the user."""
        cands = [self.drivers[i] for i in ids]
        if years:
            y0, y1 = years
            in_range = [d for d in cands if d["first_year"] and d["first_year"] <= y1 and d["last_year"] >= y0]
            if in_range:
                cands = in_range
            if strict and len(cands) > 1:  # a season / closed range is given and several raced in it -> ask
                return None, [{"id": d["id"], "name": f"{d['forename']} {d['surname']}",
                               "years": f"{d['first_year']}-{d['last_year']}"} for d in cands]
        if len(cands) > 1:  # no year given: the modern-era tie-break below
            modern = [d for d in cands if (d["last_year"] or 0) >= MODERN_ERA]
            if len(modern) == 1:
                others = [f"{d['forename']} {d['surname']} ({d['first_year']}-{d['last_year']})"
                          for d in cands if d["id"] != modern[0]["id"]]
                m = modern[0]
                self.assumptions.append(
                    f"Assuming {m['forename']} {m['surname']} ({m['first_year']}-{m['last_year']}), the only driver "
                    f"with that surname racing since {MODERN_ERA}. Did you mean {', '.join(others)}? "
                    f"Type the full name to switch.")
                cands = modern
            elif len(modern) > 1:
                cands = modern
        if len(cands) == 1:
            return cands[0]["id"], None
        return None, [{"id": d["id"], "name": f"{d['forename']} {d['surname']}",
                       "years": f"{d['first_year']}-{d['last_year']}"} for d in cands]

    def _pick_constructor(self, ids, years):
        cands = [self.constructors[i] for i in ids]
        if years:
            y0, y1 = years
            in_range = [c for c in cands if c["first_year"] and c["first_year"] <= y1 and c["last_year"] >= y0]
            cands = in_range or cands
        return max(cands, key=lambda c: c["last_year"] or 0)["id"]

    # -- main -----------------------------------------------------------------
    def extract(self, message):
        self.assumptions = []
        text = norm(message)
        ents, ambiguous = {}, {}

        # Years / ranges -------------------------------------------------------
        m = re.search(r"(?:between|from)\s+" + YEAR + r"\s+(?:and|to|until|till)\s+" + YEAR, text) \
            or re.search(YEAR + r"\s+(?:to|until|till)\s+" + YEAR, text)
        if m:
            ents["year_from"], ents["year_to"] = int(m.group(1)), int(m.group(2))
        else:
            m_before = re.search(r"(?:before|prior to)\s+" + YEAR, text)
            m_since = re.search(r"(?:since|from)\s+" + YEAR, text)
            m_after = re.search(r"after\s+" + YEAR, text)
            if m_before:
                ents["year_to"] = int(m_before.group(1)) - 1
            if m_since:
                ents["year_from"] = int(m_since.group(1))
            elif m_after:
                ents["year_from"] = int(m_after.group(1)) + 1
            if not (m_before or m_since or m_after):
                years = [int(y) for y in re.findall(YEAR, text)]
                if len(years) == 1:
                    ents["season"] = years[0]
                elif len(years) >= 2:
                    ents["year_from"], ents["year_to"] = min(years), max(years)
        text_wo_years = re.sub(YEAR, " ", text)

        if "season" in ents:
            span = (ents["season"], ents["season"])
        elif "year_from" in ents or "year_to" in ents:
            span = (ents.get("year_from", 1950), ents.get("year_to", 2100))
        else:
            span = None

        # Grid position (prediction) -----------------------------------------
        g = re.search(r"\b(?:from|starting|start|grid|qualif\w*)\s+(?:on\s+)?(?:p|pos|position|grid\s+)?\s*(\d{1,2})(?:st|nd|rd|th)?\b", text_wo_years) \
            or re.search(r"\bp(\d{1,2})\b", text_wo_years)
        if g:
            ents["grid"] = int(g.group(1))
        words = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
                 "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
        gw = re.search(r"\b(?:starting|start|from)\s+(?:on\s+)?(" + "|".join(words) + r")\b", text_wo_years)
        if gw and "grid" not in ents:
            ents["grid"] = words[gw.group(1)]
        work = re.sub(r"\bp\d{1,2}\b", " ", text_wo_years)

        # Race names ("British Grand Prix", "british gp") -----------------------
        for prefix in sorted(self.race_prefixes, key=len, reverse=True):
            m = re.search(r"(?<![a-z0-9])" + re.escape(prefix) + r"\s+(grand prix|gp)(?![a-z0-9])", work)
            if m:
                ents["race_name"] = self.race_prefixes[prefix]
                work = _blank(work, m.start(), m.end())
                break

        # Circuits ---------------------------------------------------------------
        hits, work = self._scan(work, self.circuit_index)
        if hits:
            ents["circuit_id"] = hits[0][1]

        # Constructors (before drivers, so "Williams" is the team) --------------
        hits, work = self._scan(work, self.cons_index)
        if hits:
            ents["constructor_id"] = self._pick_constructor(hits[0][1], span)

        # Drivers: full names first, then surnames ------------------------------
        found = []
        hits, work = self._scan(work, self.driver_full)
        found += hits
        hits, work = self._scan(work, self.driver_surname)
        found += hits
        found.sort(key=lambda h: h[0])
        slots = ["driver_id", "driver2_id"]
        strict = "season" in ents or ("year_from" in ents and "year_to" in ents)
        for (pos, ids), slot in zip(found, slots):
            did, cands = self.resolve_driver(ids, span, strict)
            if did:
                ents[slot] = did
            else:
                ambiguous[slot] = cands
        return ents, ambiguous

    def mask(self, message):
        """Replace entity mentions by placeholders, e.g. "Verstappen's podiums at Spa in 2021"
        -> "DRIVER's podiums at CIRCUIT in YEAR". Used by the embedding classifier so that it
        compares question shapes, not names."""
        text = norm(message)
        text = re.sub(YEAR, " \x01Y\x01 ", text)
        for prefix in sorted(self.race_prefixes, key=len, reverse=True):
            text = re.sub(r"(?<![a-z0-9])" + re.escape(prefix) + r"\s+(grand prix|gp)(?![a-z0-9])", " \x01R\x01 ", text)
        for index, tag in ((self.circuit_index, "C"), (self.cons_index, "T"),
                           (self.driver_full, "D"), (self.driver_surname, "D")):
            for phrase in sorted(index, key=len, reverse=True):
                text = re.sub(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", f" \x01{tag}\x01 ", text)
        names = {"Y": "YEAR", "R": "RACE", "C": "CIRCUIT", "T": "TEAM", "D": "DRIVER"}
        text = re.sub(r"\x01(\w)\x01", lambda m: names[m.group(1)], text)
        return re.sub(r"\s+", " ", text).strip()

    # display helpers for the UI / LLM context
    def describe(self, ents):
        out = {}
        for k, v in ents.items():
            if v is None:
                continue
            if k in ("driver_id", "driver2_id"):
                d = self.drivers[v]
                out[k.replace("_id", "")] = f"{d['forename']} {d['surname']}"
            elif k == "constructor_id":
                out["constructor"] = self.constructors[v]["name"]
            elif k == "circuit_id":
                out["circuit"] = self.circuits[v]["name"]
            else:
                out[k] = v
        return out


# ---------------------------------------------------------------------------
# 1.a  Rule-based intent classifier
# ---------------------------------------------------------------------------
OOS_RE = re.compile(
    r"\b(weather|recipe|restaurant|stock|bitcoin|crypto|football|soccer|champions league|nba|nfl|"
    r"tennis|motogp|nascar|indycar|movie|song|joke|capital of|salary|earn|net worth|contract|"
    r"girlfriend|wife|married|instagram|tyres?|tires?|compound|telemetry|top speed|engine|"
    r"who will win|next season|code|python|homework)\b", re.I)

RULES = [  # (intent, regex) checked in order; entity conditions applied in RuleClassifier
    ("podium_prediction", r"\bpredict\w*|chances? of (a |finishing on the )?podium|podium (probability|chance|odds)"
                          r"|will \w+ (get|finish on|make|reach) (a |the )?podium|likely to (get a )?podium|podium model"),
    ("pit_stops", r"pit ?stops?|pit[- ]lane|\bpitt?(ed|ing|s)?\b|\bstops? per race|quickest stop|fastest stop|shortest stop"),
    ("qualifying_grid", r"\bpoles?\b|pole positions?|qualif\w*|\bq3\b|\bgrid\b|starting position|places? gained"
                        r"|gained the most|climb\w* from|front row|made up the most"),
    ("head_to_head", r"\bvs\.?\b|\bversus\b|head[ -]to[ -]head|teammates?|team mates?|ahead more often|beat .* more often"),
    ("season_history", r"champion(ship)?|standings|points leader|led the|title|changed teams|switch\w* teams|moved teams"
                       r"|topped|points table|top of the (table|standings)"
                       r"|changed team|new team|most points in (the )?\d{4}|top (three|five|\d) drivers"),
    ("circuit_info", r"where is|located|location|which country|how many (races|grands prix|grand prix|gps) (has|have|were|did)"
                     r"|hosted|first (race|held)|last (race|held)|tell me about the .* circuit|won the most at|most successful"),
    ("race_result", r"who won the|winner of|won the .*(grand prix|gp)|podium (of|at|in) the|top three|results? of the"
                    r"|finished (first|second|third|1st|2nd|3rd) (in|at)|who won (at|in)"),
    ("constructor_performance", r"reliab\w*|dependab\w*|\bdnfs?\b|retire\w*|finish rate|constructor"),
    ("driver_circuit_record", r"record at|at \w+ .*(wins?|podiums?)|(wins?|podiums?|won) at|average finish at|usually do at"),
    ("driver_performance", r"\bpoints?\b|\bwins?\b|\bwon\b|podiums?|races|career|perform\w*|average finish|how did .* do"),
]
RULES = [(i, re.compile(p, re.I)) for i, p in RULES]


LAST_SEASON = 2024


class RuleClassifier:
    name = "rules"

    def predict(self, message, ents):
        has_driver = "driver_id" in ents
        two_drivers = has_driver and "driver2_id" in ents
        has_cons = "constructor_id" in ents
        has_place = "circuit_id" in ents or "race_name" in ents
        has_any_f1 = bool(ents) or bool(re.search(r"\b(f1|formula|grand prix|gp|driver|race|circuit|team|season)\b", message, re.I))

        if OOS_RE.search(message):
            return "out_of_scope"
        future = any(isinstance(ents.get(k), int) and ents.get(k) > LAST_SEASON for k in ("season", "year_to", "year_from"))
        if future and not RULES[0][1].search(message):  # a future season is only valid for a prediction
            return "out_of_scope"
        for intent, rx in RULES:
            if not rx.search(message):
                continue
            # entity-aware corrections (paraphrases with the same words)
            if intent == "driver_circuit_record" and not (has_driver and has_place):
                continue
            if intent == "circuit_info" and not has_place:
                continue
            if intent == "driver_performance":
                if has_driver and has_place and not ents.get("season") and "race_name" not in ents:
                    return "driver_circuit_record"
                if has_cons and not has_driver:
                    return "constructor_performance"
                if has_place and ents.get("season") and not has_driver:
                    return "race_result"
            if intent == "race_result" and has_driver and has_place and not ents.get("season"):
                return "driver_circuit_record"
            return intent
        # no keyword matched: fall back on the entities themselves
        if two_drivers:
            return "head_to_head"
        if has_driver and has_place and not ents.get("season"):
            return "driver_circuit_record"
        if has_place and ents.get("season") and not has_driver:
            return "race_result"
        if not has_any_f1:
            return "out_of_scope"
        return None  # unknown -> caller handles follow-up or asks to rephrase


# ---------------------------------------------------------------------------
# 1.a  Neural intent classifier: embedding similarity
# ---------------------------------------------------------------------------
class EmbeddingClassifier:
    name = "embedding"

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", min_score=0.45, margin=0.04,
                 mask_fn=None, calibrate=False, encoder=None):
        import numpy as np

        self.np = np
        if encoder is None:
            from sentence_transformers import SentenceTransformer  # lazy import (heavy)
            model = SentenceTransformer(model_name)
            encoder = lambda texts: model.encode(texts, normalize_embeddings=True)
        self.encode = encoder
        self.mask_fn = mask_fn or (lambda t: t)
        self.min_score, self.margin = min_score, margin
        self.labels, texts = [], []
        for intent, exs in EXAMPLES.items():
            for e in exs:
                self.labels.append(intent)
                texts.append(self.mask_fn(e))
        self.example_texts = texts
        self.emb = np.asarray(self.encode(texts))  # embedded once
        self.calibration = None
        if calibrate:
            self.calibrate()

    def _rank(self, sims, exclude=None):
        best = {}
        for j, (lab, s) in enumerate(zip(self.labels, sims)):
            if j == exclude:
                continue
            best[lab] = max(best.get(lab, -1.0), float(s))
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)

    MIN_MARGIN = 0.02  # the margin rule is always active: never calibrated below this

    def calibrate(self, mins=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50), margins=(0.02, 0.03, 0.04, 0.05)):
        """Choose min_score / margin by leave-one-out on the EXAMPLE phrasings only (never on the
        test set): each example is classified against all the others; a refusal counts as wrong.
        The margin is searched from MIN_MARGIN upwards, so a near-tie with the second-best intent
        always leads to "please rephrase" instead of a guess."""
        margins = tuple(m for m in margins if m >= self.MIN_MARGIN) or (self.MIN_MARGIN,)
        sims = self.emb @ self.emb.T
        ranked = [self._rank(sims[i], exclude=i) for i in range(len(self.labels))]
        best = None
        for mn in mins:
            for mg in margins:
                ok = 0
                for i, r in enumerate(ranked):
                    (top, s1), (_, s2) = r[0], r[1]
                    if s1 >= mn and (s1 - s2) >= mg and top == self.labels[i]:
                        ok += 1
                acc = ok / len(ranked)
                # prefer higher accuracy, then the stricter setting (fewer risky guesses)
                key = (acc, mn, mg)
                if best is None or key > best[0]:
                    best = (key, mn, mg)
        (acc, _, _), self.min_score, self.margin = best[0], best[1], best[2]
        self.calibration = {"loo_accuracy": round(acc, 3), "min_score": self.min_score, "margin": self.margin}
        return self.calibration

    def scores(self, message):
        q = self.np.asarray(self.encode([self.mask_fn(message)]))[0]
        return self._rank(self.emb @ q)

    def predict(self, message, ents):
        ranked = self.scores(message)
        # Out-of-scope is never decided by similarity alone: it also needs "no F1 entity"
        # or an explicit out-of-scope keyword. Otherwise fall through to the next intent.
        if ranked[0][0] == "out_of_scope" and ents and not OOS_RE.search(message):
            ranked = ranked[1:]
        # Near-tie broken by the entities: an intent that needs a circuit cannot win a near-tie when the
        # message names no circuit or race ("How many podiums did Hamilton get?" -> driver_performance).
        (top, s1), (second, s2) = ranked[0], ranked[1]
        if ((s1 - s2) < self.margin and top in CIRCUIT_INTENTS and second not in CIRCUIT_INTENTS
                and not ({"circuit_id", "race_name"} & set(ents or {}))):
            ranked = ranked[1:]
        (top, s1), (second, s2) = ranked[0], ranked[1]
        if s1 < self.min_score or (s1 - s2) < self.margin:
            return None
        return top

    def last_detail(self, message):
        return self.scores(message)[:3]


# ---------------------------------------------------------------------------
# Session-level processing (cache, follow-ups, clarification)
# ---------------------------------------------------------------------------
TIME_SLOTS = {"season", "year_from", "year_to"}
PLACE_SLOTS = {"race_name", "circuit_id"}

ASK = {
    "driver_id": "Which driver do you mean?",
    "driver2_id": "Which second driver should I compare with?",
    "constructor_id": "Which team do you mean?",
    "circuit_id": "Which circuit do you mean?",
    "season": "Which season (year) do you mean?",
    "year_from": "From which year?",
    "year_to": "Up to which year?",
    "race_name or circuit_id": "Which race do you mean? (Grand Prix name or circuit)",
}


def new_session():
    return {"intent": None, "cache": {}, "pending": None}


def merge_cache(cache, new):
    """Replace only the slots the new message names; time and place slots move as a group."""
    out = dict(cache)
    if TIME_SLOTS & new.keys():
        for k in TIME_SLOTS:
            out.pop(k, None)
    if PLACE_SLOTS & new.keys():
        for k in PLACE_SLOTS:
            out.pop(k, None)
    out.update(new)
    return out


class NLU:
    def __init__(self, method="embedding", lookups=None, **emb_kwargs):
        self.lookups = lookups or load_lookups()
        self.extractor = EntityExtractor(self.lookups)
        self.rules = RuleClassifier()
        self.embedding = (EmbeddingClassifier(mask_fn=self.extractor.mask, calibrate=True, **emb_kwargs)
                          if method == "embedding" else None)
        self.method = method

    def classify(self, message, ents):
        clf = self.embedding if self.method == "embedding" else self.rules
        return clf.predict(message, ents)

    def process(self, message, session):
        """
        Returns:
          status   : "ok" | "clarify" | "out_of_scope" | "rephrase"
          intent, entities (ids), entities_readable, reply (clarifying text), followup (bool)
        The session dict is updated in place (cache shown in the UI).
        """
        new, ambiguous = self.extractor.extract(message)

        # Answer to a pending "which Schumacher?" question
        pend = session.get("pending")
        picked = False
        if pend and pend.get("candidates"):
            t = norm(message)
            for c in pend["candidates"]:
                if _find(norm(c["name"]), t) or _find(norm(c["name"].split()[0]), t):
                    new[pend["slot"]] = c["id"]
                    ambiguous.pop(pend["slot"], None)
                    picked = True
                    break

        # "Names a new intent" = contains an intent keyword/pattern or an out-of-scope keyword.
        names_intent = any(rx.search(message) for _, rx in RULES) or bool(OOS_RE.search(message))
        # A pending clarifying question is only continued by an answer to it ("Michael", "2019", "the 2019
        # season"). A full new question ("What's the weather in Cairo?", "Predict Norris at ...") drops it.
        new_question = bool(OOS_RE.search(message)) or (names_intent and len(message.split()) > 4)
        if pend and not picked and new_question:
            pend = None
            session["pending"] = None

        # Pronouns ("he", "his") point to the cached driver. The classifier then sees the driver's surname in
        # place of the pronoun, so "How many points did he score in 2019?" is classified like
        # "How many points did DRIVER score in YEAR" (driver_performance), not as a season question.
        clf_message = message
        if PRONOUN_RE.search(message) and "driver_id" not in new and "driver_id" in session["cache"]:
            new["driver_id"] = session["cache"]["driver_id"]
            surname = self.extractor.drivers[new["driver_id"]]["surname"]
            clf_message = PRONOUN_RE.sub(surname, message)

        intent = self.classify(clf_message, {**new, **{k: True for k in ambiguous}})
        is_followup = bool(FOLLOWUP_RE.search(message)) or bool(pend) or (len(message.split()) <= 4 and bool(new))

        # A follow-up that names no new intent keeps the cached intent. "Names a new intent" = contains
        # an intent keyword/pattern (the embedding classifier always returns its nearest intent, so its
        # guess alone is not evidence of a new question). An answer to our clarifying question always
        # continues the pending question.
        if session.get("intent") and session["intent"] != "out_of_scope":
            if pend or (is_followup and not names_intent) or intent is None and is_followup:
                intent = session["intent"]

        if intent == "out_of_scope":
            session["pending"] = None  # cache is NOT cleared
            return self._out(status="out_of_scope", intent=intent, ents={}, followup=False,
                             reply="Sorry, I don't have the knowledge to answer that. I can answer questions "
                                   "about F1 drivers, teams, races, circuits, qualifying, pit stops and seasons "
                                   "(1950-2024), or predict a podium.")
        if intent is None:
            return self._out(status="rephrase", intent=None, ents={}, followup=False,
                             reply="I'm not sure what you're asking. Could you rephrase it? "
                                   "For example: \"How many wins did Hamilton have at Silverstone?\"")

        # Build the entities for this turn
        same_thread = is_followup and intent == session.get("intent")
        if same_thread:
            ents = merge_cache(session["cache"], new)
        else:
            ents = dict(new)  # new question: only what it names (+ pronoun -> cached driver, set above)

        if pend:  # answering our clarifying question: complete the pending question
            ents = merge_cache(session["cache"], new)
            same_thread = True
        session["intent"] = intent
        session["cache"] = ents  # cache = the entities of the latest in-domain question

        # Ambiguous names -> ask
        if ambiguous:
            slot, cands = next(iter(ambiguous.items()))
            session["pending"] = {"slot": slot, "candidates": cands}
            names = ", ".join(f"{c['name']} ({c['years']})" for c in cands)
            return self._out(status="clarify", intent=intent, ents=ents, followup=same_thread,
                             reply=f"That name matches several drivers: {names}. Which one do you mean?")

        # Missing required entities -> ask
        if intent != "podium_prediction":
            tmpl, missing = choose_template(intent, ents)
            if tmpl is None and missing:
                session["pending"] = {"missing": missing}
                return self._out(status="clarify", intent=intent, ents=ents, followup=same_thread,
                                 reply=" ".join(ASK.get(m, f"Please specify {m}.") for m in missing))
        elif "driver_id" not in ents:
            session["pending"] = {"missing": ["driver_id"]}
            return self._out(status="clarify", intent=intent, ents=ents, followup=same_thread,
                             reply="Which driver should I predict for?")

        session["pending"] = None
        return self._out(status="ok", intent=intent, ents=ents, followup=same_thread, reply=None)

    def _out(self, status, intent, ents, followup, reply):
        notes = list(self.extractor.assumptions) if status in ("ok", "clarify") else []
        return {"status": status, "intent": intent, "entities": ents,
                "entities_readable": self.extractor.describe(ents),
                "followup": followup, "reply": reply, "note": " ".join(notes) or None}


# ---------------------------------------------------------------------------
# Quick manual test:  python nlu.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    nlu = NLU(method="rules")
    s = new_session()
    convo = [
        "How many wins did Hamilton have at Silverstone before 2020?",
        "What about Verstappen?",
        "How many points did Leclerc get in 2022?",
        "And in 2020?",
        "What about Norris?",
        "How many poles did he get in 2021?",
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "How reliable was redbull between 2014 and 2021?",
        "Who won the 2019 German Grand Prix?",
        "What was the fastest pit stop at the 2023 Qatar GP?",
        "Which drivers changed teams between 2020 and 2021?",
        "Where is Suzuka?",
        "What's the weather in Cairo?",
        "How many races did Schumacher win?",
        "Michael",
        "Who won the British Grand Prix?",
        "2019",
        "Predict Norris at the 2024 Miami Grand Prix starting from P3",
    ]
    for msg in convo:
        out = nlu.process(msg, s)
        print(f"\nUSER: {msg}")
        print(f"  -> {out['status']:12} intent={out['intent']}  entities={out['entities_readable']}")
        if out["reply"]:
            print(f"  BOT: {out['reply']}")
        print(f"  cache={nlu.extractor.describe(s['cache'])}")
