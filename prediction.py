"""
prediction.py - Podium prediction explainer (Milestone 3, Section 4)

- Loads the saved Milestone 1 model (NN-A) and its full preprocessing from models/ (never retrains).
- Pre-race features come from modeling_table.csv, built by the M1 notebook with the M1
  leakage rules (standings after the previous round, shift(1) form, etc.).
- predict(): probability + class with the M1 validation threshold.
- explain(): live SHAP for the scored row, same setup as M1 (PermutationExplainer,
  Independent masker, the same 200-row modern-training background, seed 42).
- validate(): refuses missing / out-of-range manual inputs (ranges taken from the data).
"""

import json
import os

import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Labels, units and help text for the input form (ranges are filled from the data below)
FEATURE_INFO = {
    "grid_pos": ("Starting grid position", "position", "Slot on the grid after penalties. Pit-lane start = last.", "int"),
    "quali_gap_pct": ("Qualifying gap to pole", "%", "How much slower the driver's best qualifying lap was than the fastest lap (0 = pole time).", "float"),
    "drv_points_share": ("Driver points share", "0-1", "Driver's season points before this race ÷ the championship leader's points.", "float"),
    "drv_rank_before": ("Driver championship position", "position", "Championship position after the previous round.", "int"),
    "drv_wins_before": ("Driver wins this season", "wins", "Wins earlier in this season.", "int"),
    "team_points_share": ("Team points share", "0-1", "Team's season points before this race ÷ the leading team's points.", "float"),
    "team_rank_before": ("Team championship position", "position", "Constructors' position after the previous round.", "int"),
    "team_wins_before": ("Team wins this season", "wins", "Team's wins earlier in this season.", "int"),
    "drv_podium_rate_last5": ("Driver podium rate, last 5 races", "0-1", "Share of the driver's previous 5 races that ended on the podium.", "float"),
    "drv_finish_pct_last5": ("Driver finishing percentile, last 5", "0-1", "Average finishing percentile in the previous 5 races (0 = always won, 1 = always last).", "float"),
    "team_podium_share_last5": ("Team podiums per car, last 5", "0-1", "Team podiums per car over its previous 5 races.", "float"),
    "team_grid_pct_last5": ("Team grid percentile, last 5", "0-1", "Team's average grid percentile over its previous 5 races (0 = front).", "float"),
    "team_mech_rate_last10": ("Team mechanical failure rate, last 10", "0-1", "Mechanical retirements per start in the team's previous 10 races.", "float"),
    "drv_circuit_podium_rate": ("Driver podium rate at this circuit", "0-1", "Podium rate in the driver's earlier visits to this circuit (empty = first visit).", "float"),
    "drv_starts_before": ("Driver experience", "races", "Number of earlier Grand Prix starts.", "int"),
}


class PodiumPredictor:
    def __init__(self, model_dir=MODEL_DIR):
        j = lambda f: json.load(open(os.path.join(model_dir, f), encoding="utf-8"))
        self.prep = j("preprocessing.json")
        self.meta = j("model_meta.json")
        w = np.load(os.path.join(model_dir, "podium_nn_weights.npz"))
        self.W = [w[f"arr_{i}"] for i in range(len(w.files))]
        self.features = self.prep["features"]
        self.inputs = self.prep["model_inputs"]
        self.flags = self.prep["flags"]
        self.medians = pd.Series(self.prep["medians"])
        self.mean = np.array(self.prep["scaler_mean"])
        self.scale = np.array(self.prep["scaler_scale"])
        self.threshold = self.meta["threshold"]
        self.background = pd.read_csv(os.path.join(model_dir, "shap_background.csv"))[self.inputs]
        self.table = pd.read_csv(os.path.join(model_dir, "modeling_table.csv"), parse_dates=["date"])
        self.ranges = self._ranges()
        self._explainer = None

    # ---- valid input ranges, justified from the data (all 1950-2024 driver-races) -------------
    def _ranges(self):
        out = {}
        for f in self.features:
            col = self.table[f].dropna()
            lo, hi = float(col.min()), float(col.max())
            kind = FEATURE_INFO[f][3]
            if kind == "int":
                lo, hi = int(np.floor(lo)), int(np.ceil(hi))
                if f in ("grid_pos", "drv_rank_before", "team_rank_before"):
                    lo = max(lo, 1)
            out[f] = {"min": lo, "max": hi, "median": float(self.medians[f])}
        return out

    def defaults(self):
        """Default value per feature = the training median (shown in gray in the form)."""
        return {f: self.ranges[f]["median"] for f in self.features}

    def validate(self, values, allow_missing=()):
        """Returns a list of error messages; empty list = valid."""
        errors = []
        for f in self.features:
            v = values.get(f)
            label = FEATURE_INFO[f][0]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                if f not in allow_missing:
                    errors.append(f"{label}: value is missing.")
                continue
            r = self.ranges[f]
            if not (r["min"] <= float(v) <= r["max"]):
                errors.append(f"{label}: {v} is outside the valid range {r['min']}-{r['max']}.")
        return errors

    # ---- preprocessing + model (identical to M1: flags -> training medians -> scaler) ---------
    def to_model_inputs(self, values):
        """Real-unit model inputs (flags added, gaps filled, NOT scaled) - what SHAP explains."""
        row = pd.DataFrame([{f: values.get(f) for f in self.features}], dtype=float)
        for flag, col in self.flags.items():
            row[flag] = row[col].isna().astype(int)
        return row[self.inputs].fillna(self.medians)

    def _forward(self, X_real):
        h = (np.asarray(X_real, dtype=float) - self.mean) / self.scale
        for i in range(0, len(self.W) - 2, 2):
            h = np.maximum(0, h @ self.W[i] + self.W[i + 1])
        z = h @ self.W[-2] + self.W[-1]
        return (1 / (1 + np.exp(-z))).ravel()

    def predict(self, values):
        X = self.to_model_inputs(values)
        p = float(self._forward(X)[0])
        return {"probability": p, "label": "podium" if p >= self.threshold else "no podium",
                "threshold": self.threshold, "model": self.meta["model_name"],
                "missing_filled": [f for f in self.features if values.get(f) is None]}

    # ---- live SHAP (same setup as M1) -----------------------------------------------------------
    def explain(self, values, top_k=4):
        import shap
        if self._explainer is None:
            masker = shap.maskers.Independent(self.background, max_samples=len(self.background))
            self._explainer = shap.PermutationExplainer(self._forward, masker, feature_names=self.inputs,
                                                        seed=self.meta.get("random_state", 42))
        X = self.to_model_inputs(values)
        sv = self._explainer(X, silent=True)[0]
        contrib = sorted(zip(self.inputs, X.iloc[0].tolist(), sv.values.tolist()), key=lambda t: t[2])
        fmt = lambda t: (t[0], round(t[1], 3), round(100 * t[2], 1))  # contribution in percentage points
        top_pos = [fmt(t) for t in reversed(contrib) if t[2] > 0][:top_k]
        top_neg = [fmt(t) for t in contrib if t[2] < 0][:top_k]
        return {"shap": sv, "base_value": float(sv.base_values), "top_pos": top_pos, "top_neg": top_neg}

    def shap_figure(self, shap_values, max_display=10):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        plt.figure()
        shap.plots.waterfall(shap_values, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.set_size_inches(7, 5)
        plt.tight_layout()
        return fig

    def global_importance(self, top_k=6):
        items = list(self.meta["global_shap_mean_abs"].items())[:top_k]
        return [(k, round(v, 3)) for k, v in items]

    # ---- features of a known driver-race (pre-fill from the chat) -----------------------------
    def lookup(self, driver_id, race_name=None, season=None, circuit_id=None):
        """Pre-race features of a driver-race present in the M1 table (1950-2024), or None."""
        t = self.table[self.table["driverId"] == driver_id]
        if season is not None:
            t = t[t["year"] == season]
        if race_name:
            t = t[t["name"].str.lower() == race_name.lower()]
        if circuit_id is not None:
            t = t[t["circuitId"] == circuit_id]
        if len(t) != 1:
            return None
        r = t.iloc[0]
        feats = {f: (None if pd.isna(r[f]) else float(r[f])) for f in self.features}
        info = {"raceId": int(r["raceId"]), "race": f"{r['year']} {r['name']}", "date": r["date"].strftime("%Y-%m-%d"),
                "driverId": int(r["driverId"]), "constructorId": int(r["constructorId"]),
                "circuitId": int(r["circuitId"]), "podium": int(r["podium"])}
        return feats, info


def actual_finish(race_id, driver_id):
    """Actual classified finish from the knowledge graph (None if the race is unknown)."""
    from retrieval import DATABASE, get_driver
    q = """MATCH (r:Result)-[:FOR_RACE]->(:Race {raceId: $race_id}), (r)-[:BY_DRIVER]->(:Driver {driverId: $driver_id})
           MATCH (r)-[:HAS_STATUS]->(st:Status)
           RETURN r.positionOrder AS position, r.positionText AS position_text, st.status AS status LIMIT 1"""
    with get_driver().session(database=DATABASE) as s:
        rec = s.run(q, race_id=race_id, driver_id=driver_id).single()
    return rec.data() if rec else None


# ---------------------------------------------------------------------------
# Quick test:  python prediction.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pp = PodiumPredictor()
    print(f"Model {pp.meta['model_name']} | threshold {pp.threshold:.4f} | {len(pp.inputs)} inputs")
    print("Global SHAP importance:", pp.global_importance())

    # M1 report, Table 13: Leclerc, Bahrain 2022 -> probability 0.601
    t = pp.table
    lec = t[(t["year"] == 2022) & (t["name"] == "Bahrain Grand Prix") & (t["grid_pos"] == 1)]
    feats, info = pp.lookup(int(lec.iloc[0]["driverId"]), "Bahrain Grand Prix", 2022)
    out = pp.predict(feats)
    print(f"\n{info['race']} (driverId {info['driverId']}): p = {out['probability']:.3f} -> {out['label']} "
          f"(M1 report: 0.601)")
    ex = pp.explain(feats)
    print("Pushed up:", ex["top_pos"])
    print("Pushed down:", ex["top_neg"])
    print("Actual finish:", actual_finish(info["raceId"], info["driverId"]))

    bad = dict(feats, grid_pos=40, quali_gap_pct=None)
    print("\nValidation of a bad manual input:", pp.validate(bad))
