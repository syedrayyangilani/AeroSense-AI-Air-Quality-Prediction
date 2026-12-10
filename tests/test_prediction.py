from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_saved_model_predicts_one_record():
    bundle = joblib.load(ROOT / "models" / "air_quality_model.joblib")
    df = pd.read_csv(ROOT / "data" / "updated_pollution_dataset.csv")
    row = df[bundle["features"]].iloc[[0]]
    prediction = bundle["model"].predict(row)
    assert len(prediction) == 1
    assert str(prediction[0]) in bundle["classes"]
