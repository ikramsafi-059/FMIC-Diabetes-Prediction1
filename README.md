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



## Local test (optional)

Install dependencies, put the four model artifacts beside `app.py`, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model inputs

The app expects these ten model features in this order: `age`, `gender`, `bmi`, `systolic`, `diastolic`, `cholesterol`, `glucose`, `physical_activity_level`, `family_history`, and `smoker`. Measurement units and glucose/lipid context are collected for review; extra context fields are not passed into the model unless they are among the saved feature columns.
