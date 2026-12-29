"""Recompute the tuned model's test metrics from saved predictions, without audio or pickle loading."""
import csv
from collections import Counter
from pathlib import Path
import math

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    rows = read_csv(RESULTS / "predictions_50classes_improved.csv")
    ids = {row["Filename"]: row["True_Label"] for row in rows}
    require(len(ids) == len(rows) == 400 and all(x.startswith("5-") for x in ids),
            "Expected 400 unique fold-5 clips.")
    counts = Counter(ids.values())
    require(len(counts) == 50 and set(counts.values()) == {8}, "Unexpected class counts.")
    matrix = Counter((r["True_Label"], r["Predicted_Label"]) for r in rows)
    require(all(b in counts for a, b in matrix), "Unknown predicted class.")
    saved = read_csv(RESULTS / "confusion_matrix_50classes_improved.csv")
    require(len(saved) == 50 and {r[""] for r in saved} == set(counts), "Unexpected matrix labels.")
    for row in saved:
        require(all(int(row[k]) == matrix[row[""], k] for k in counts), "Confusion matrix mismatch.")
    report = {r[""]: r for r in read_csv(RESULTS / "classification_report_50classes_improved.csv")}
    f1 = []
    for label, total in counts.items():
        tp = matrix[label, label]
        called = sum(matrix[x, label] for x in counts)
        score = 2 * tp / (total + called)
        f1.append(score)
        expected = {"precision": tp / called if called else 0, "recall": tp / total,
                    "f1-score": score, "support": total}
        for key, value in expected.items():
            require(math.isclose(float(report[label][key]), value, abs_tol=1e-10),
                    f"Report mismatch for {label} ({key})")
    correct = sum(matrix[k, k] for k in counts)
    macro = sum(f1) / len(f1)
    summary = next(r for r in read_csv(RESULTS / "metrics.csv") if r["experiment"] == "tuned")
    require(correct == int(summary["correct"]) and correct / len(rows) == float(summary["accuracy"]),
            "Summary accuracy mismatch.")
    require(math.isclose(macro, float(report["macro avg"]["f1-score"]), abs_tol=1e-10),
            "Macro F1 mismatch.")
    print(f"Fold 5 | {correct}/{len(rows)} correct | accuracy {correct/len(rows):.2%} | macro F1 {macro:.4%}")
    meta = BASE / "data" / "esc50.csv"
    if meta.is_file():
        source = read_csv(meta)
        require(len(source) == 2000 and len({r["filename"] for r in source}) == 2000,
                "Invalid metadata length or duplicate filenames.")
        require({r["filename"]: r["category"] for r in source if int(r["fold"]) == 5} == ids,
                "Fold 5 metadata mismatch.")
        print("Metadata matches all test labels.")
    try:
        import numpy as np
    except ImportError:
        print("Install numpy for feature checks.")
        return
    with np.load(BASE / "features" / "esc50_advanced_features.npz", allow_pickle=False) as data:
        require(data["X"].shape == (2000, 170) and np.isfinite(data["X"]).all(),
                "Invalid feature matrix.")
        names, y, folds = data["filenames"], data["y"], data["folds"]
        require(len(set(names)) == len(y) == len(folds) == 2000, "Feature index mismatch.")
        require(Counter(folds) == {i:400 for i in range(1,6)}, "Fold membership mismatch.")
        require(dict(zip(names[folds == 5], y[folds == 5])) == ids, "Feature labels mismatch.")
        if meta.is_file():
            require({r["filename"]:(r["category"], int(r["fold"])) for r in source}
                    == dict(zip(names, zip(y, folds))), "Metadata and feature index differ.")
        print("Feature index and fold-5 labels verified.")


if __name__ == "__main__":
    verify()
