from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def synthetic_image_features(seed: int, n_samples: int, n_features: int, n_classes: int):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, n_samples)
    centers = rng.normal(0, 1, size=(n_classes, n_features))
    features = np.vstack([
        centers[label] + rng.normal(0, 0.75, n_features)
        for label in labels
    ])
    return features, labels


def compare_models(x_train, x_test, y_train, y_test, seed: int):
    models = {
        "gaussian_naive_bayes": GaussianNB(),
        "random_forest": RandomForestClassifier(n_estimators=180, random_state=seed),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        results[name] = classification_report(y_test, preds, output_dict=True)
        fitted[name] = model
    return results, fitted


def structured_case_summary(model, sample: np.ndarray) -> dict:
    probabilities = model.predict_proba(sample.reshape(1, -1))[0]
    predicted = int(np.argmax(probabilities))
    top_features = np.argsort(np.abs(sample))[::-1][:5].tolist()
    return {
        "predicted_class": predicted,
        "confidence": float(probabilities[predicted]),
        "top_supporting_regions": [f"feature_region_{idx}" for idx in top_features],
        "analyst_summary": (
            "Model output suggests class "
            f"{predicted} with supporting feature regions {top_features}."
        ),
    }


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    x, y = synthetic_image_features(
        cfg["seed"], cfg["n_samples"], cfg["n_features"], cfg["n_classes"]
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
    )
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    metrics, fitted = compare_models(x_train, x_test, y_train, y_test, cfg["seed"])
    best_name = max(metrics, key=lambda name: metrics[name]["macro avg"]["f1-score"])
    report = {
        "best_model": best_name,
        "model_comparison": metrics,
        "sample_case_report": structured_case_summary(fitted[best_name], x_test[0]),
        "disclaimer": "Research prototype only; not for clinical diagnosis.",
    }

    output = Path(cfg["report_path"])
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    run(parser.parse_args().config)
