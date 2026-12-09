# ===== MILESTONE 3 EXPORT: last cell of the M1 notebook =====
# Saves the chosen model + full preprocessing + XAI setup for the M3 app (no retraining there).
import json, shutil

# ---- 0) make sure everything we need exists (rebuild what can be rebuilt) ----
for name in ["FINAL", "best_model_name", "threshold", "prep", "FEATURES", "MODEL_FEATURES",
             "FLAGS", "X", "X_raw", "proba", "mt", "add_flags"]:
    assert name in globals(), f"'{name}' is missing: run the notebook from the top (Run All) first."

chosen_model, chosen_cols = FINAL[best_model_name]
assert isinstance(chosen_model, keras.Model), best_model_name
SPLITS = ["train", "validation", "test"]

if "X_filled" not in globals():   # real-unit inputs: flags + training medians, not scaled
    X_filled = {s: add_flags(X_raw[s])[MODEL_FEATURES].fillna(prep["medians"]) for s in SPLITS}

if "modern_train" not in globals() or "background" not in globals():   # same as the M1 XAI section
    modern_train = X_filled["train"][mt.loc[X_filled["train"].index, "year"].ge(2003)]
    background = modern_train.sample(200, random_state=RANDOM_STATE)

if "sv" not in globals():   # global SHAP on the test seasons, same setup as M1
    import shap
    def _xai_f(data):
        Xs = prep["scaler"].transform(pd.DataFrame(np.asarray(data, dtype=float), columns=MODEL_FEATURES))
        return chosen_model.predict(Xs, batch_size=8192, verbose=0).ravel()
    _masker = shap.maskers.Independent(background, max_samples=len(background))
    _explainer = shap.PermutationExplainer(_xai_f, _masker, feature_names=MODEL_FEATURES, seed=RANDOM_STATE)
    print("Computing SHAP on the test seasons (takes a few minutes)...")
    sv = _explainer(X_filled["test"], silent=True)

if "mean_abs" not in globals():
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=MODEL_FEATURES).sort_values(ascending=False)

EXP = os.path.join(OUT_DIR, "m3_export")
os.makedirs(EXP, exist_ok=True)

# ---- 1) the model: Keras file + raw weights (the app runs the same layers in numpy) ----
chosen_model.save(os.path.join(EXP, "podium_nn.keras"))
np.savez(os.path.join(EXP, "podium_nn_weights.npz"), *chosen_model.get_weights())

# ---- 2) full preprocessing learned on the TRAINING seasons (flags -> median fill -> scaler) ----
preprocessing = {
    "features": FEATURES,
    "model_inputs": MODEL_FEATURES,
    "flags": FLAGS,
    "medians": {k: float(v) for k, v in prep["medians"].items()},
    "scaler_mean": prep["scaler"].mean_.tolist(),
    "scaler_scale": prep["scaler"].scale_.tolist(),
}
json.dump(preprocessing, open(os.path.join(EXP, "preprocessing.json"), "w"), indent=1)

# ---- 3) model metadata: validation threshold + global SHAP importance ----
meta = {
    "model_name": best_model_name,
    "threshold": float(threshold[best_model_name]),
    "global_shap_mean_abs": {k: float(v) for k, v in mean_abs.items()},
    "shap_base_value": float(np.ravel(sv.base_values)[0]),
    "random_state": RANDOM_STATE,
}
json.dump(meta, open(os.path.join(EXP, "model_meta.json"), "w"), indent=1)

# ---- 4) same explainer setup: SHAP background + LIME training data ----
background.to_csv(os.path.join(EXP, "shap_background.csv"), index=False)
modern_train.to_csv(os.path.join(EXP, "lime_training_data.csv"), index=False)

# ---- 5) pre-race features of every driver-race 1950-2024 (M1 leakage rules) ----
mt_path = os.path.join(OUT_DIR, "modeling_table.csv")
if not os.path.exists(mt_path):
    ID_COLS = ["raceId", "year", "round", "date", "name", "circuitId", "driverId", "constructorId", "split"]
    mt[ID_COLS + FEATURES + ["podium"]].reset_index(drop=True).to_csv(mt_path, index=False)
shutil.copy(mt_path, os.path.join(EXP, "modeling_table.csv"))

# ---- self-check: numpy forward pass == Keras on the test seasons ----
W = chosen_model.get_weights()
def np_forward(Xs):
    h = Xs
    for i in range(0, len(W) - 2, 2):
        h = np.maximum(0, h @ W[i] + W[i + 1])
    z = h @ W[-2] + W[-1]
    return (1 / (1 + np.exp(-z))).ravel()
assert np.allclose(np_forward(X["test"][MODEL_FEATURES].to_numpy()), proba[best_model_name]["test"], atol=1e-4)

print("Exported to", EXP, "->", sorted(os.listdir(EXP)))
print(f"Model {best_model_name} | threshold {meta['threshold']:.4f} | numpy forward pass matches Keras ✅")
