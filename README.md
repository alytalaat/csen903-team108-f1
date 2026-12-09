# Pit Wall: F1 Graph-RAG Assistant (Milestone 3)

CSEN 903 Advanced Computer Lab · Team 108

An end-to-end Graph-RAG assistant for Formula 1. It answers questions using the Neo4j knowledge graph from
Milestone 2, and it runs and explains the podium-prediction model from Milestone 1.

- **Grounded question answering:** intent classification → entity extraction → parameterised Cypher template →
  the retrieved rows only → LLM answer (two models side by side).
- **Prediction explainer:** the saved Milestone 1 model predicts whether a driver finishes on the podium, live SHAP
  explains the prediction, and an LLM turns the explanation into plain language.

The knowledge graph and the podium model supply the facts. The language model only turns those facts into sentences.

---

## 1. Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file in the project folder. It is listed in `.gitignore` and is never committed:

```
NEO4J_URI=neo4j+s://<instance>.databases.neo4j.io
NEO4J_USER=<username>
NEO4J_PASSWORD=<password>
NEO4J_DATABASE=<database>
GROQ_API_KEY=<groq key>
```

The `models/` folder must contain the files exported from the Milestone 1 notebook. The export cell is
`m1_export_cell.py`: paste it as the last cell of the M1 notebook and run it.

| File | Content |
|---|---|
| `podium_nn.keras`, `podium_nn_weights.npz` | chosen M1 model (NN-A, 18 inputs → 32 ReLU → sigmoid) |
| `preprocessing.json` | feature order, missing-value flags, training medians, StandardScaler mean/scale |
| `model_meta.json` | validation-chosen threshold (0.4697), global SHAP importance |
| `shap_background.csv` | the 200-row SHAP background used in M1 (seed 42) |
| `lime_training_data.csv` | LIME training data from M1 |
| `modeling_table.csv` | pre-race features of every driver-race 1950–2024 (built by the M1 notebook) |

## 2. Run the application

```bash
python retrieval.py      # once: tests the templates and builds lookups.json (names for entity extraction)
streamlit run app.py
```

- **Chat view:** ask a question; the sidebar sets the two compared models, few-shot prompting and the intent
  classifier, and shows the entity cache. Each answer has a retrieval trace showing the intent,
  entities, Cypher and parameters, raw rows, and the subgraph (drawing, node table, edge table, relationship statements).
- **Prediction view:** reached from the chat ("Predict Norris at the 2024 Miami Grand Prix from P2") with the fields
  pre-filled, or used directly with manual input. It shows the probability, the class, the actual finish, a SHAP
  waterfall plot and the LLM explanation.

If the Groq key is missing or a call fails, the interface shows only "API connection error" and falls back to a
direct reading of the retrieved rows.

## 3. Project structure

```
app.py            Streamlit interface (chat + prediction views)
nlu.py            intent classification (rules + embedding) and entity extraction, session cache, clarification
retrieval.py      parameterised Cypher templates, empty-result handling, subgraph extraction, name lookups
llm.py            grounded prompts (persona / context / task), model calls, fallback, explanation prompt, logging
prediction.py     loads the M1 model + preprocessing, prediction, live SHAP, input validation
m1_export_cell.py cell added to the M1 notebook to export the model (no retraining in the app)
eval/             test sets and evaluation scripts (section 7)
logs/turns.jsonl  one JSON line per turn (created at runtime)
```

## 4. The graph schema is unchanged

No label, relationship or property of the Milestone 2 schema was renamed, removed or added. The application only
**reads** the graph:

`(Result)-[:FOR_RACE]->(Race)`, `(Result)-[:BY_DRIVER]->(Driver)`, `(Result)-[:FOR_CONSTRUCTOR]->(Constructor)`,
`(Result)-[:HAS_STATUS]->(Status)`, `(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`,
`(Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)`, `(PitStop)-[:FOR_RACE|BY_DRIVER]->(...)`.

## 5. How the pre-race features are computed

The podium model is **not retrained** in the application. It is loaded from `models/` together with its full
preprocessing.

- The 15 pre-race features come from `models/modeling_table.csv`. The **Milestone 1 notebook** built this table from
  the Milestone 1 CSVs with the **Milestone 1 leakage rules**: standings are taken after the *previous* round, every
  form feature uses `shift(1)` (only earlier races), team features are aggregated per race before shifting (so a
  teammate's result in the same race cannot leak in), and qualifying and grid are known before the start.
- The table is built by the Milestone 1 notebook in `m1/m1_feature_pipeline.ipynb` (feature engineering and leakage
  rules: Part 3, Sections 9-16; the leakage test is Section 10 and the modeling table Section 14). The export cell
  `m1_export_cell.py` is run after the notebook's last cell.
- Raw data: the notebook was run on Kaggle with the dataset `rohanrao/formula-1-world-championship-1950-2020` attached
  (it reads the CSVs from `/kaggle/input/...`). To reproduce it, run it on Kaggle with that dataset attached, or
  download the CSVs from that Kaggle page and point the notebook's data path (`DATA_DIR`, first code cell) to them
  locally. The notebook writes `modeling_table.csv` to its output folder.
- Standings-based features are **not** added to the graph; they are computed from the CSVs, as the milestone requires.
- Preprocessing is identical to M1: missing-value flags (`no_quali_time`, `first_circuit_visit`,
  `no_team_standings`), then the training medians, then the training StandardScaler. Nothing is re-learned.
- The network's forward pass runs in numpy from the exported weights. The export cell asserts that it reproduces the
  Keras probabilities. Example check: Leclerc, Bahrain 2022 gives p = 0.601, identical to the M1 report.
- SHAP is computed live for the scored row with the M1 setup: `PermutationExplainer`, `Independent` masker, the same
  200-row background, seed 42.
- Pre-race graph facts shown to the explanation LLM use only races whose date is **strictly before** the scored race.
- **Manual input:** each feature's valid range is the range observed in the data (1950–2024). A missing or
  out-of-range value is refused with a message, and no probability is returned. Defaults (training medians) are shown
  in gray.

## 6. Supported questions and refused questions

| Intent | Example | Entities |
|---|---|---|
| driver_performance | How many podiums did Leclerc get in 2022? | driver, season/range (optional) |
| driver_circuit_record | How many wins did Hamilton have at Silverstone before 2020? | driver, circuit, range (optional) |
| constructor_performance | How reliable was Williams between 2014 and 2021? | team, season/range |
| head_to_head | Who finished ahead more often, Norris or Ricciardo at McLaren? | two drivers, team (optional) |
| race_result | Who won the 2019 German Grand Prix? | Grand Prix or circuit, season |
| qualifying_grid | Which driver gained the most places from the grid at Monza in 2021? | race + season, or driver |
| pit_stops | What was the fastest pit stop at the 2023 Qatar Grand Prix? | race + season, or driver |
| season_history | Which drivers changed teams between 2020 and 2021? | season, or two seasons |
| circuit_info | Who has won the most at Monaco? | circuit |
| podium_prediction | Predict Norris at the 2024 Miami Grand Prix from P2 | driver, race, season, grid (optional) |
| out_of_scope | What's the weather in Cairo? | none |

**Refused (out of scope):** anything that is not about Formula 1; F1 questions the graph cannot answer (salaries,
contracts, private life, tyre compounds, telemetry, weather, engines); questions about the future (seasons after
2024, except podium predictions); and questions whose template returns no rows, which get *"The knowledge graph has
no data for that question."* without asking the LLM. Missing or ambiguous entities (e.g. "Schumacher", "Hill",
"Villeneuve") produce a clarifying question instead of a guess. One documented exception (report Section 4.3): when
no year is given and exactly one of the drivers with that surname raced from 2010 on, that driver is used and the
answer shows the assumption ("Assuming Nico Rosberg (2006-2016)… Did you mean Keke Rosberg (1978-1986)? Type the full
name to switch."). A season or range that fits several drivers always triggers the question ("Schumacher in 2004").

Scope of the figures: World Championship Grands Prix 1950–2024. Points are Grand Prix points only (sprint points are
not in the graph). Pit-stop data starts in 2011.

## 7. Evaluation

```bash
python eval/eval_intent.py                          # rules vs embedding: accuracy + confusion matrices
python eval/eval_intent.py --set intent_holdout.csv # fresh questions written after the rule fixes
python eval/eval_qa.py                              # 48 QA items x 4 models x zero/few-shot (prompt v1)
python eval/eval_qa.py --variant v2 --tag after     # improvement round
python eval/eval_qa.py --variant v3 --tag after --models allam-2-7b   # v3 = v2 rules without example names
python eval/compare_runs.py --before before_v1 --after after_v2
python eval/eval_explain.py                         # explanation fidelity + causal-language flag (6 cases)
python eval/qualitative_sheet.py                    # 40-question sheet for two human raters
```

`qualitative_sheet.py` writes an empty sheet (`qualitative_sheet_few.csv`). The hand-rated sheet, filled in by the
two raters, is `eval/results/qualitative_sheet_rated.csv`.

Results are written to `eval/results/`. The gold facts of the QA set are the rows returned by the correct template at
evaluation time, not hand-written numbers.

**Known overlap in the QA set:** QA items 9, 13, 17, 22, 25, 29 and 38 are worded exactly like example phrasings
of the embedding classifier, so the pipeline's intent accuracy on the QA set is optimistic for those items. Item 29
("Which drivers changed teams between 2020 and 2021?") is also few-shot Example 3, so for that item the few-shot
prompt already contains the answer pattern. The intent test sets (`intent_testset.csv`, `intent_holdout.csv`) have
no overlap with the examples and are the clean measure of the classifiers.

Compared models (Groq free tier): `allam-2-7b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`.

**Deployed intent classifier:** embedding similarity (all-MiniLM-L6-v2) with entity masking and thresholds calibrated
leave-one-out on the classifier's own example phrasings. It scored 86% on unseen questions (84% on the main set), against 59% for the
keyword rules (see the report).
