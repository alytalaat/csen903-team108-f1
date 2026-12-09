"""
Intent classification evaluation (Section 1.a / report "Intent comparison").
Runs the rule-based and the embedding classifier on eval/intent_testset.csv
(phrased differently from the classifier examples), reports accuracy and a confusion
matrix for each, and saves them to eval/results/.

Run from the project folder:  python eval/eval_intent.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

from nlu import INTENTS, EmbeddingClassifier, EntityExtractor, RuleClassifier
from retrieval import load_lookups

OUT = os.path.join(ROOT, "eval", "results")
os.makedirs(OUT, exist_ok=True)

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--set", default="intent_testset.csv",
                help="intent_testset.csv (main, 50) or intent_holdout.csv (written after the rule fixes, never tuned on)")
args = ap.parse_args()
SET = os.path.splitext(args.set)[0]
data = pd.read_csv(os.path.join(ROOT, "eval", args.set))
print(f"{len(data)} labelled questions | per intent:\n{data['intent'].value_counts().to_string()}\n")

lk = load_lookups()
ext = EntityExtractor(lk)
# Three configurations: rules, the first embedding version (raw text, fixed thresholds) and the
# improved one (entity masking + thresholds calibrated leave-one-out on the classifier EXAMPLES).
_raw = EmbeddingClassifier()
_masked = EmbeddingClassifier(encoder=_raw.encode, mask_fn=ext.mask, calibrate=True)
print("Calibrated thresholds (leave-one-out on the examples, not the test set):", _masked.calibration)
classifiers = {"rules": RuleClassifier(), "embedding_raw": _raw, "embedding_masked": _masked}
labels = list(INTENTS) + ["rephrase"]  # "rephrase" = classifier refused to guess

rows, summary = [], []
for name, clf in classifiers.items():
    preds = []
    for q in data["question"]:
        ents, amb = ext.extract(q)
        p = clf.predict(q, {**ents, **{k: True for k in amb}})
        preds.append(p or "rephrase")
    data[f"pred_{name}"] = preds
    acc = accuracy_score(data["intent"], preds)
    refused = sum(p == "rephrase" for p in preds)
    summary.append({"classifier": name, "accuracy": round(acc, 3), "correct": int(acc * len(data)),
                    "total": len(data), "asked to rephrase": refused})
    cm = confusion_matrix(data["intent"], preds, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(os.path.join(OUT, f"confusion_{SET}_{name}.csv"))
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=60, colorbar=False, cmap="Blues")
    ax.set_title(f"Intent classification ({SET}): {name} (accuracy {acc:.1%}, n={len(data)})")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, f"confusion_{SET}_{name}.png"), dpi=150)
    plt.close(fig)

summary = pd.DataFrame(summary)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(OUT, f"intent_summary_{SET}.csv"), index=False)
data.to_csv(os.path.join(OUT, f"intent_predictions_{SET}.csv"), index=False)

print("\nMisclassified questions:")
for name in classifiers:
    wrong = data[data["intent"] != data[f"pred_{name}"]]
    print(f"\n[{name}] {len(wrong)} wrong")
    for _, r in wrong.iterrows():
        print(f"  gold={r['intent']:24} pred={r[f'pred_{name}']:24} | {r['question']}")
print("\nExample of masking:", ext.mask("How many podiums did Verstappen get at Spa in 2021?"))
print(f"\nSaved: {OUT}/confusion_<classifier>.png, intent_summary.csv, intent_predictions.csv")
