# Smart Electric Vehicle Failure Prediction Using Machine Learning

This educational prototype estimates the EVIoT dataset's **overall EV failure
label** from battery, electric motor/drivetrain, braking, tire, environmental,
and vehicle-use readings. It does not identify which component caused a
predicted failure.

## Features

- Data inspection and numeric missing-value imputation
- Chronological train, validation, and test splits
- Comparison of Logistic Regression, Decision Tree, and Random Forest
- Accuracy, precision, recall, F1, ROC-AUC, and confusion matrices
- Streamlit interface for individual and batch predictions
- Explicit warnings for the dataset's near-chance holdout results

## Important limitations

The application uses the [EVIoT-PredictiveMaint dataset](https://www.kaggle.com/datasets/datasetengineer/eviot-predictivemaint-dataset).
Its Kaggle page describes it as real-world data, but its collection provenance
has not been independently verified. The CSV has no vehicle identifier, and
the current chronological test evaluation is near chance-level. Its prediction
probability is not calibrated; do not use the output for vehicle maintenance or
safety decisions. The dataset has one general failure label, not separate
battery, motor, brake, or tire failure labels.

In the current run, the selected Logistic Regression model had test ROC-AUC
0.493, precision 0.097, recall 0.505, and F1 0.163. The Random Forest had
accuracy 0.884 but failure recall 0.021, illustrating why accuracy alone is
misleading for this imbalanced dataset.

See [data/README.md](data/README.md) for attribution and license requirements.
The dataset is licensed CC BY-NC-SA 4.0 (non-commercial use, attribution, and
share-alike requirements).

## Training data

The public repository does not include the large dataset CSVs. To train or
retrain the active model, download the EVIoT-PredictiveMaint dataset from the
Kaggle link above and save it as
`data/EV_Predictive_Maintenance_Dataset_15min.csv`. The existing saved model is
included, so the app can run without downloading the training dataset. See
`data/README.md` for dataset details and license terms.

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

After downloading the active training dataset, run `python train_models.py`
before launching the app if you want to retrain the model.

To open the Jupyter notebook:

```powershell
python -m notebook EV_Failure_Prediction.ipynb
```

The notebook is a **legacy battery-only analysis** using the older synthetic
dataset. It saves outputs under `models/legacy_battery/` and
`outputs/legacy_battery/`; use `train_models.py` for the application model.
The legacy dataset CSV is not included in the public repository and must be
downloaded separately to run the notebook.

## Local demo login

The app uses a local username/password login for classroom demonstrations; it
does not use Google OAuth. This login is intended only for local use and should
not be treated as protection for a publicly deployed app.

1. Copy the example secrets file:

   ```powershell
   Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```

2. Generate a bcrypt password hash. Enter a password when prompted and copy the
   resulting hash:

   ```powershell
   python -c "import getpass, streamlit_authenticator as auth; print(auth.Hasher.hash(getpass.getpass('Choose a password: ')))"
   ```

3. Generate a random cookie key:

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

4. Open `.streamlit\secrets.toml`, replace `REPLACE_WITH_BCRYPT_HASH` and
   `REPLACE_WITH_RANDOM_COOKIE_KEY`, and change the demo username if desired.
   Keep this file private; `.gitignore` excludes it.

## Project structure

- `sample_cleaned.csv`: one-row batch-upload example
- `data/README.md`: dataset attribution, license, and limitations
- `data/data_dictionary.csv` and `data/feature_descriptions.md`: legacy dataset documentation
- `data/data_dictionary_cleaned.csv`: basic-cleanup copy of the data dictionary
- `static/Premiun_HEHE_Login_Background.mp4`: compressed login-screen background video
- `train_models.py`: preprocessing, training, chronological evaluation, and charts
- `app.py`: Streamlit individual and batch prediction interface
- `EV_Failure_Prediction.ipynb`: legacy battery-only exploration notebook
- `models/`: saved model and feature metadata
- `outputs/`: current metrics and charts
- `PRESENTATION_GUIDE.md`: presentation outline and Q&A preparation
