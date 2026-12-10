# Model Evaluation Report

## Dataset and task
The supplied dataset contains 5,000 rows and 10 columns. `Air Quality` is the multiclass target. The nine remaining columns are used as predictors. No identifier or target-derived feature was present in the supplied schema.

## Experimental design
- Stratified 80/20 train-test split
- Random state: 42
- Five-fold StratifiedKFold on training data
- Selection criterion: mean cross-validation macro F1
- Final metrics computed on the held-out test set

## Cross-validation comparison

| Model | Mean CV Accuracy | Mean CV Macro F1 |
|---|---:|---:|
| Dummy (baseline) | 0.4000 | 0.1429 |
| Logistic Regression | 0.9383 | 0.9120 |
| Decision Tree | 0.9102 | 0.8710 |
| Random Forest | 0.9530 | 0.9302 |
| Extra Trees | 0.9575 | 0.9372 |

## Selected model and held-out test results
Selected model: **Extra Trees**

| Metric | Test score |
|---|---:|
| Accuracy | 0.9530 |
| Macro precision | 0.9356 |
| Macro recall | 0.9265 |
| Macro F1 | 0.9308 |

## Confusion matrix
Class order: Good, Hazardous, Moderate, Poor

```text
[[399   0   1   0]
 [  0  85   0  15]
 [  1   0 292   7]
 [  0   9  14 177]]
```

## Interpretation
The selected classifier performed well on this held-out split. Macro-averaged metrics summarize performance across classes with equal class weighting. The confusion matrix should be consulted to identify which categories are confused most often.

## Limitations
The dataset's labels and measurement distributions define the task. These scores do not establish performance on new cities, seasons, sensors, or measurement systems. Model feature importance is not causal evidence. This software is not a substitute for official air-quality monitoring.
