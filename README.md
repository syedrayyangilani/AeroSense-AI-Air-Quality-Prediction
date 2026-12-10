# AeroSense AI — Air Quality Classification and Prediction

An end-to-end BS Artificial Intelligence project using the supplied `updated_pollution_dataset.csv`. It includes a Jupyter Notebook, reproducible model-training script, saved classifier, FastAPI backend, and a responsive browser frontend.

## Dataset

- **Rows:** 5,000
- **Columns:** 10
- **Target:** `Air Quality`
- **Task:** Supervised multiclass classification
- **Classes:** Good, Hazardous, Moderate, Poor
- **Predictor fields:** Temperature, Humidity, PM2.5, PM10, NO2, SO2, CO, Proximity_to_Industrial_Areas, Population_Density

The uploaded dataset is an air-pollution/air-quality dataset. The telecom churn repository was used only as a structural and workflow reference; telecom-specific columns, target labels, and models were not copied.

## Project structure

```text
Air_Quality_Prediction_Project/
├── backend/
│   ├── app.py
│   └── train_model.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── data/
│   └── updated_pollution_dataset.csv
├── models/
│   ├── air_quality_model.joblib
│   └── metrics.json
├── notebooks/
│   └── Air_Quality_Classification_Project.ipynb
├── reports/
│   └── MODEL_EVALUATION_REPORT.md
├── tests/
│   └── test_prediction.py
├── requirements.txt
├── run_app.bat
└── run_training.bat
```

## Model workflow

1. Load and inspect the dataset.
2. Check missing values and duplicates.
3. Explore class distribution and feature distributions.
4. Perform a stratified 80/20 train-test split (random state 42).
5. Compare Dummy, Logistic Regression, Decision Tree, Random Forest, and Extra Trees using 5-fold stratified cross-validation.
6. Select the non-baseline model with the highest mean cross-validation macro F1.
7. Evaluate once on the held-out test set.
8. Save the fitted pipeline/model with Joblib.
9. Use the FastAPI service to accept new environmental measurements and return a predicted class with class probabilities.

## Evaluation snapshot

The model was selected by 5-fold cross-validation on the training split. The test set was kept separate during model comparison.

- **Selected model:** Extra Trees
- **Test accuracy:** 0.953
- **Test macro precision:** 0.936
- **Test macro recall:** 0.926
- **Test macro F1:** 0.931

These are results for this dataset and this fixed split, not a guarantee of real-world monitoring accuracy.

## Run on Windows

1. Install Python 3.10 or newer and ensure the Python launcher `py` works.
2. Extract the ZIP file.
3. Double-click `run_app.bat`.
4. On first run, if dependencies are not installed, open Command Prompt in this folder and run:

```bat
py -m pip install -r requirements.txt
```

5. Double-click `run_app.bat` again.
6. Open **http://127.0.0.1:8000** in your browser.

The app runs locally; it does not require a cloud account or internet connection after dependencies are installed.

## Retrain the model

```bat
py backend\train_model.py
```

Or double-click `run_training.bat`.

## Run the notebook

```bat
py -m pip install -r requirements.txt
py -m notebook
```

Open `notebooks/Air_Quality_Classification_Project.ipynb` and select **Kernel → Restart & Run All**.

## API endpoints

- `GET /api/health` — service status
- `GET /api/metrics` — dataset/model metrics and feature ranges
- `POST /api/predict` — classification prediction and class probabilities

## Important limitations

- The target is a category label, not a numeric AQI value. This project therefore performs classification, not AQI regression.
- Predictions depend on the quality and coverage of the supplied dataset.
- The frontend accepts numeric measurements; sensible units and ranges should be used.
- The model is for academic demonstration and is not an official environmental or medical instrument.

## Contributors

- Syed Rayyan Gilani — SAP ID: `70176570`
- Aliyan Tanveer Baig — SAP ID: `70176446`
- Section: BSAI-5A

## Reference

Project structure and academic workflow were informed by the public repository:
[Telecom Customer Churn Prediction](https://github.com/SyedHussainAbbas6529/Telecom-Customer-Churn-Prediction)
