# Data sources

## Dataset used by the application

The public GitHub repository intentionally excludes the large dataset CSVs.
To retrain the model, download the source dataset from Kaggle and place it at
`EV_Predictive_Maintenance_Dataset_15min.csv` in this folder. The saved model
artifacts are included, so the app itself does not need the raw CSV to run.

- **Name:** [EVIoT-PredictiveMaint Dataset](https://www.kaggle.com/datasets/datasetengineer/eviot-predictivemaint-dataset)
- **File:** `EV_Predictive_Maintenance_Dataset_15min.csv`
- **Publisher-reported size:** 175,393 records and 30 columns, sampled every 15 minutes.
- **Target:** `Failure_Probability` (0 = no failure, 1 = failure).
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use is non-commercial, attribution is required, and adaptations must use the same license.

`EV_Predictive_Maintenance_Upload.csv` is a batch-upload copy with only the
24 model input columns. It retains all 175,393 rows and removes `Timestamp`,
`Failure_Probability`, `RUL`, `TTF`, `Maintenance_Type`, and
`Component_Health_Score`. The source had no missing or duplicate rows. This copy
is for demonstrating batch predictions, not for independent model evaluation;
most of its rows were used during training.

The Kaggle page describes the data as real-world EV telemetry. The collection
provenance has not been independently verified. Inspection found one timestamped
series and no vehicle identifier, so model performance across different vehicles
cannot be measured. `Failure_Probability` is a single overall target; the data
does not provide separate failure labels for the battery, motor, brakes, or tires.

The training pipeline excludes `RUL`, `TTF`, `Maintenance_Type`, and
`Component_Health_Score` from the predictors because these are maintenance or
health outcome fields and could leak information about the target. It also
excludes `Timestamp` as a direct predictor and evaluates records chronologically.
The first chronological holdout evaluation was near chance-level, so model
outputs are for demonstrating the software workflow only—not for real
maintenance or safety decisions. The current selected model's test ROC-AUC was
0.493.

## Legacy battery-only dataset

`ev_battery_failure_dataset.csv` is the earlier battery-only dataset:
[EV Battery Failure Prediction Dataset (200K)](https://www.kaggle.com/datasets/sarveshchhetri/ev-battery-failure-prediction-dataset-200k).
It contains 200,000 synthetic records and is licensed under CC BY-SA 4.0. It is
retained for the legacy notebook and is not used by the current application.
The CSV itself is not included in the public repository; download it from the
linked source if you need to run the legacy notebook.

`ev_battery_failure_dataset_cleaned.csv` is a basic-cleanup copy of that file.
It preserves all 200,000 rows, all 70 columns, the `battery_failure` target,
and the original missing values. Text whitespace was normalized and duplicate
rows were checked; none were found. This legacy dataset does not match the
current application's EVIoT batch-upload schema.

`data_dictionary_cleaned.csv` is a basic-cleanup copy of `data_dictionary.csv`.
It retains all 70 feature descriptions and six columns. The source had no
missing values, duplicate rows, or text whitespace issues, so its values are
unchanged.
