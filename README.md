---
title: FMIC Agentic Diabetes Score Review
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# FMIC Agentic Diabetes Score Review

A Streamlit research prototype based on the latest uploaded Google Colab notebook. It coordinates data-quality validation, DNN score estimation, rule-based recorded-factor identification, explanation, patient-specific review recommendations, and clinician review.

## Important limitation

The notebook trains a regression model against the existing `diabetes_probability` column. The output is an estimate of that dataset target. The notebook does not establish that the target is a clinically validated probability or a confirmed diabetes diagnosis. This application is a research demonstration only. It must not be used to diagnose, treat, triage, or make autonomous clinical decisions. Clinician review is mandatory. Do not enter identifiable patient information or confidential hospital records into a public Space.

## Files to upload to the Space

Upload the project files in this folder, plus the four model artifacts exported from your latest Colab run:

- `diabetes_score_dnn.keras`
- `diabetes_dnn_preprocessor.pkl`
- `feature_columns.json`
- `model_metadata.json`

The DNN and preprocessing object must be exported from the same training run. Do not mix files from different model runs.

## Export the model from your latest Colab notebook

Your uploaded notebook shows completed execution of the DNN training and model-saving cells. However, the actual `.keras` and `.pkl` model files were not included with the notebook upload. You must export and download them:

1. Open the latest notebook in Google Colab.
2. Make sure the dataset `diabetes_data.csv` is available and the training cells have run successfully.
3. At the end of the notebook, add a new code cell.
4. Copy the complete contents of `colab_export_cell.py` into that cell and run it.
5. In Colab's Files panel, download the four files listed above.

The export cell checks that the notebook feature order is exactly the one expected by the Streamlit form. It also prints the exact scikit-learn version used in Colab.

## Deploy to Hugging Face

1. Sign in to Hugging Face and select **New Space**.
2. Give the Space a name, choose **Docker** as the Space SDK, and select the visibility you want. Keep it **Private** while testing, especially because this is a health-related research prototype.
3. Upload `app.py`, `requirements.txt`, `Dockerfile`, and `README.md` from this folder.
4. Upload the four model artifacts from Colab to the root of the Space.
5. Edit `requirements.txt`: replace the scikit-learn version range with the exact version printed by the Colab export cell. This matters because the preprocessing object is serialized with joblib.
6. Commit the files and wait for the Docker build to finish. Open the Space's App tab.
7. If the build fails, open the Space's **Logs** and use the exact error message to troubleshoot.

## Local test (optional)

Install dependencies, put the four model artifacts beside `app.py`, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model inputs

The app expects these ten model features in this order: `age`, `gender`, `bmi`, `systolic`, `diastolic`, `cholesterol`, `glucose`, `physical_activity_level`, `family_history`, and `smoker`. Measurement units and glucose/lipid context are collected for review; extra context fields are not passed into the model unless they are among the saved feature columns.
