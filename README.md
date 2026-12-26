---
title: Agentic Ai-Based Deep Learning Framework For Diabetes Risk Prediction And Clinical Decision Support At FMIC, Afghanistan

```
Abstract

This report presents the implementation documented in the supplied notebook for an agentic artificial intelligence (AI) and deep learning framework intended to estimate a dataset-derived diabetes probability score and organize patient-specific information for clinician review. The notebook uses a structured dataset containing 10,000 records and 14 columns, with diabetes_probability as a continuous target. Ten patient attributes are used as model inputs after removing the target and three derived category columns. Four traditional regression algorithms and a TensorFlow deep neural network (DNN) are evaluated on a held-out test set. Gradient Boosting achieves the lowest reported test RMSE (0.003096), followed by Random Forest (0.007172) and the DNN (0.022638). The agentic workflow contains data-quality, prediction, risk-factor identification, explanation, recommendation, and clinician-review components. In the worked patient example, the DNN produces a score of 0.3278 and the workflow generates six review recommendations while retaining a pending clinician-approval status. Importantly, the notebook explicitly states that the score is an estimate of the dataset’s existing target, not a clinically validated probability or diagnosis. The current implementation is a technical prototype; it does not establish clinical validity, safety, or improved outcomes at FMIC. Further data provenance, clinical validation, software testing, and prospective evaluation are required before any clinical use.

## Model inputs

The app expects these ten model features in this order: `age`, `gender`, `bmi`, `systolic`, `diastolic`, `cholesterol`, `glucose`, `physical_activity_level`, `family_history`, and `smoker`. Measurement units and glucose/lipid context are collected for review; extra context fields are not passed into the model unless they are among the saved feature columns.
