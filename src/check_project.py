"""Check the project layout and saved results without loading models or retraining."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    required = [
        "data/dataset.csv", "data/data_dictionary.csv",
        "models/model_config.json", "models/final_model.joblib",
        "models/tuned_random_forest.joblib", "models/tuned_logistic_regression.joblib",
        "models/logistic_regression_pca.joblib", "reports/final_evaluation.csv",
        "reports/selected_features.csv", "reports/model_comparison.csv",
        "reports/feature_reduction_comparison.csv",
    ]
    missing = [name for name in required if not (ROOT/name).is_file() or not (ROOT/name).stat().st_size]
    if missing:
        raise FileNotFoundError("Missing or empty files: " + ", ".join(missing))
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    if not notebooks:
        raise FileNotFoundError("Expected a Jupyter notebook in notebooks/")
    for notebook in notebooks:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        if any(o["output_type"] == "error" for c in cells for o in c.get("outputs", [])):
            raise ValueError(f"Saved error in {notebook.name}")
    data = rows("data/dataset.csv")
    counts = Counter(row["Target"] for row in data)
    if counts != {"Graduate": 2209, "Enrolled": 794, "Dropout": 1421} or len(data[0]) != 35:
        raise ValueError("Dataset dimensions or outcomes differ from the study")
    config = json.loads((ROOT / "models/model_config.json").read_text(encoding="utf-8"))
    if config["Training Size"] + config["Testing Size"] != len(data):
        raise ValueError("Train and test counts do not match the dataset")
    if config["Selected Features"] != len(rows("reports/selected_features.csv")):
        raise ValueError("Feature count differs from model configuration")
    metrics = {list(r.values())[0]: float(r["Independent Test"]) for r in rows("reports/final_evaluation.csv")}
    for name, expected in {"Recall": 228/284, "Precision": 228/351, "Accuracy": 706/885}.items():
        if abs(metrics[name] - expected) > 0.0001:
            raise ValueError(f"{name} differs from the published confusion matrix")
    print("Project files, dataset counts, selected feature count and saved metrics passed.")


if __name__ == "__main__":
    check()
