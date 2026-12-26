# Agentic AI-Based Deep Learning Framework for Diabetes Risk Prediction and Clinical Decision Support at FMIC, Afghanistan

**Research Project | Master  of Computer Science in Artificial Intelligence**

**Author:** Ikramullah Amini  
**Program:** MSc in Artificial Intelligence  
**Faculty:** Faculty of Computer Science  
**Institution:** Afghan International Islamic University  
**Research Area:** Artificial Intelligence, Deep Learning, Healthcare Decision Support

---

## Abstract

Diabetes is a major public health challenge requiring effective risk assessment and clinical decision support. This research presents an Agentic AI-Based Deep Learning Framework for Diabetes Risk Prediction and Clinical Decision Support at FMIC, Afghanistan.

The proposed framework integrates a deep learning prediction model with multiple specialized AI agents responsible for data quality assessment, risk factor identification, patient-specific recommendations, explanation generation, and clinician review.

The system is designed as a clinician-supervised research prototype. Its purpose is to demonstrate how agent-based workflows can support the interpretation of model outputs and organize information for clinical review. It does not provide autonomous diagnosis or treatment.

## 1. Introduction

Artificial Intelligence and Deep Learning have considerable potential to support healthcare research and clinical decision-making. However, predictive models alone may not provide sufficient explanations, data-quality checks, or structured recommendations.

This project explores the integration of Agentic AI with Deep Learning to develop a structured framework for diabetes-related risk prediction and clinician-supervised decision support.

## 2. Problem Statement

Traditional predictive models generally produce numerical outputs without necessarily providing sufficient explanations, identifying data-quality problems, or generating patient-specific information for clinical review.

This research investigates how specialized AI agents can address these limitations by working alongside a trained deep learning model.

## 3. Research Objectives

- Train and compare traditional machine-learning regressors and a TensorFlow DNN.
- Implement agent components for data validation, prediction, recorded risk-factor identification, explanation, recommendation generation, and clinician reporting.
- Demonstrate the integrated workflow on an example patient record.
- Ensure clinician supervision before any clinical action.

## 4. Proposed System Architecture

The framework consists of the following components:

1. Data Quality Assessment Agent
2. Diabetes Prediction Agent
3. Risk Factor Identification Agent
4. Patient-Specific Recommendation Agent
5. Explanation Agent
6. Clinician Review Agent
7. Agent Orchestrator

The orchestrator coordinates the workflow and collects the outputs of the specialized agents.

## 5. Dataset Description

The research dataset contains 10,000 records and 14 columns. It includes demographic, physiological, lifestyle, and diabetes-related target information.

The model uses the following input features:

- Age
- Gender
- Body Mass Index (BMI)
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Cholesterol
- Glucose
- Physical Activity Level
- Family History
- Smoking Status

The target variable is `diabetes_probability`, which represents the dataset's existing target score. It must not be interpreted as a clinically validated probability of diabetes.

## 6. Deep Learning Methodology

The proposed prediction component uses a feedforward Deep Neural Network (DNN).

The model architecture includes:

- Input layer
- Dense layer with 128 neurons and ReLU activation
- Dropout layer
- Dense layer with 64 neurons and ReLU activation
- Dropout layer
- Dense layer with 32 neurons and ReLU activation
- Output layer with linear activation

**Training configuration:**

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Squared Error (MSE)
- Batch size: 32
- Maximum epochs: 150
- Early stopping: Applied

## 7. Agentic AI Integration

Each specialized agent performs a defined task within the framework. The orchestrator coordinates the agents and produces a consolidated report for clinician review.

## 8. Evaluation and Results

The framework is evaluated using appropriate regression evaluation metrics and analysis of the agent-assisted workflow.

Detailed experimental results, performance metrics, and comparisons should be reported in the accompanying academic research report.

## 9. Application Deployment

**Live Streamlit Application:**

https://fmic-diabetes-prediction1-bppqms3gqbd6lsvnv3vknc.streamlit.app/

The application provides a user interface for entering measurements, obtaining model estimates, identifying potential risk factors, and generating clinician-review information.

## 10. Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Google Colab
- GitHub



## 12. Project Repository

This repository contains the application source code, trained model files, preprocessing components, and research materials.

## 13. Author

**Ikramullah Amini**  
MSc in Artificial Intelligence  
Faculty of Computer Science  
Afghan International Islamic University

---

**Academic Research Project — 2026**
