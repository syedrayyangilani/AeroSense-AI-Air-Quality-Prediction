"""Train and evaluate lightweight air-quality classification models."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "updated_pollution_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
TARGET = "Air Quality"
RANDOM_STATE = 42

def main():
    df = pd.read_csv(DATA)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")
    X = df.drop(columns=[TARGET]).apply(pd.to_numeric, errors="coerce")
    y = df[TARGET].astype(str)
    features = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    candidates = {
        "Dummy (baseline)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=220, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}
    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator, X_train, y_train, cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}, n_jobs=1
        )
        cv_results[name] = {
            "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            "cv_f1_macro_mean": float(scores["test_f1_macro"].mean())
        }
    selected_name = max(
        [name for name in candidates if name != "Dummy (baseline)"],
        key=lambda name: cv_results[name]["cv_f1_macro_mean"]
    )
    model = candidates[selected_name].fit(X_train, y_train)
    predictions = model.predict(X_test)
    labels = sorted(y.unique().tolist())
    report = {
        "dataset_rows": int(len(df)), "dataset_columns": int(df.shape[1]),
        "features": features, "target": TARGET, "classes": labels,
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        "split": {"test_size": 0.20, "random_state": RANDOM_STATE, "stratified": True},
        "cv_results": cv_results, "selected_model": selected_name,
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "class_labels": labels,
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "feature_summary": {
            c: {"min": float(df[c].min()), "max": float(df[c].max()),
                "median": float(df[c].median()), "mean": float(df[c].mean())}
            for c in features
        }
    }
    joblib.dump({"model": model, "features": features, "classes": labels},
                MODEL_DIR / "air_quality_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Selected model: {selected_name}")
    print(f"Test accuracy: {report['test_accuracy']:.3f}")
    print(f"Test macro F1: {report['test_f1_macro']:.3f}")

if __name__ == "__main__":
    main()
