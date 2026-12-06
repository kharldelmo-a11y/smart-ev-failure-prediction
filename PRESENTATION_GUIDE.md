# Presentation and Q&A Guide

## Suggested presentation (7–9 minutes)

1. **Title and team** — Smart Electric Vehicle Failure Prediction Using Machine Learning.
2. **Problem** — Unexpected EV failures can cause downtime and repair costs. This
   prototype demonstrates how sensor readings might support earlier inspection.
3. **Dataset** — The EVIoT-PredictiveMaint Kaggle CSV has 175,393 timestamped rows
   and 30 columns, including battery, motor, braking, tire, environment, and usage
   measurements. The target is `Failure_Probability` (0 = no failure, 1 = failure).
   Cite the dataset and its CC BY-NC-SA 4.0 license. Kaggle describes it as
   real-world data, but its collection provenance has not been independently
   verified.
4. **Preparation and method** — Sort by timestamp; exclude `Timestamp`,
   `RUL`, `TTF`, `Maintenance_Type`, `Component_Health_Score`, and the target
   from model inputs; compare Logistic Regression, Decision Tree, and Random
   Forest. Use the first 70% of records for training, the next 15% for model
   selection, and the final 15% as a chronological test set.
5. **Evaluation** — Report the test metrics honestly. The current run selected
   Logistic Regression by validation F1, but its test ROC-AUC was **0.493**,
   with **0.097 precision**, **0.505 recall**, and **0.163 F1**. All three
   models had ROC-AUC near 0.50, so they did not demonstrate useful separation
   between failure and no-failure records. Random Forest accuracy was 0.884,
   but its failure recall was only 0.021; the high accuracy is misleading because
   about 90% of records are labeled no-failure.
6. **Prototype demonstration** — Enter sensor readings in the Battery, Motor
   and Drivetrain, Braking, Tires and Suspension, and Environment and Vehicle
   Use sections. Show the predicted overall label and model-estimated probability.
   The app does not state which component failed.
7. **Limitations and next steps** — The CSV has no vehicle identifier, so
   performance across vehicles cannot be tested. The observed performance is
   near chance and probabilities are not calibrated. Obtain documented,
   representative vehicle telemetry with verified failure labels, then validate
   across vehicles and time before making any operational claims.

## Demonstration checklist

- Run `python train_models.py` before launching the app.
- Run `streamlit run app.py` and sign in with the locally configured demo account.
- Enter values from the observed ranges and show the result and probability.
- Explain the near-chance warning before interpreting any output.
- For batch prediction, upload a CSV with all 24 model input columns. The
  `Failure_Probability` target, if present, is ignored.
- Show `outputs/metrics.json` and the confusion matrices.

## Sample Q&A

**What does the app predict?**  
It predicts the dataset's single overall `Failure_Probability` label. It cannot
identify whether the battery, motor, brakes, or tires caused a predicted failure.

**Why use three models?**  
Logistic Regression is a baseline; Decision Tree and Random Forest can represent
nonlinear patterns. They are compared using the same chronological data periods.

**Why is Random Forest accuracy high when its performance is poor?**  
About 90% of rows are labeled no-failure. A model can therefore have high
accuracy while missing nearly all failures. Its current test failure recall is
0.021, so accuracy alone would be misleading.

**Can these predictions be used to service real vehicles?**  
No. The selected model's time-based holdout ROC-AUC is 0.493, near chance.
The source is a classroom prototype dataset, its collection provenance has not
been independently verified, and its probabilities are not calibrated. Safety
concerns require inspection by a qualified technician.

**Is this a component-specific failure model?**  
No. The CSV has sensor columns for several systems but only one general binary
failure target. Separate component predictions would require separate verified
labels for each component.

**What are the dataset terms?**  
The Kaggle page lists CC BY-NC-SA 4.0. Attribute the source, use it only
non-commercially, and share adaptations under the same license.
