import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import sklearn
import tensorflow as tf


APP_DIR = Path(__file__).resolve().parent

# Final prediction model: TensorFlow DNN
MODEL_PATH = APP_DIR / "diabetes_score_dnn.keras"

# DNN preprocessing file
PREPROCESSOR_PATH = APP_DIR / "diabetes_dnn_preprocessor.pkl"

# Original model input features
FEATURES_PATH = APP_DIR / "feature_columns.json"

st.set_page_config(
    page_title="FMIC Diabetes Risk Score Review",
    page_icon="🩺",
    layout="wide",
)
st.write("Installed scikit-learn version:", sklearn.__version__)

st.title("Agentic AI-Based Diabetes Risk Prediction")
st.caption("Research prototype | Clinician-supervised review | FMIC, Afghanistan")

st.warning(
    "Research prototype only. This model estimates the existing "
    "diabetes_probability dataset score. It is not a clinically validated "
    "probability, diagnosis, or substitute for professional medical assessment. "
    "Do not use this public demonstration for real patient care."
)

@st.cache_resource(show_spinner="Loading TensorFlow DNN model...")
def load_artifacts():

    # Check whether the DNN model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"DNN model file not found: {MODEL_PATH.name}"
        )

    # Check whether the DNN preprocessor exists
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"DNN preprocessor not found: {PREPROCESSOR_PATH.name}"
        )

    # Check whether the feature file exists
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_PATH.name}"
        )

    # Load trained TensorFlow DNN model
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Load the DNN preprocessing pipeline
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Load the original model input columns
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "feature_columns.json must contain a non-empty list."
        )

    if not hasattr(preprocessor, "transform"):
        raise TypeError(
            "The DNN preprocessor does not support transform."
        )

    if not hasattr(model, "predict"):
        raise TypeError(
            "The DNN model does not support prediction."
        )

    return model, preprocessor, feature_columns


def convert_glucose(value, unit):
    value = float(value)
    if value <= 0:
        raise ValueError("Glucose must be greater than zero.")
    if unit == "mg/dL":
        return value
    if unit == "mmol/L":
        return value * 18.0182
    raise ValueError(f"Unsupported glucose unit: {unit}")

def convert_cholesterol(value, unit, cholesterol_type):

    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            "Cholesterol measurement must be greater than zero."
        )

    if unit == "mg/dL":
        return value

    if unit == "mmol/L":

        if cholesterol_type == "Unknown":
            raise ValueError(
                "Specify the lipid type before converting mmol/L."
            )

        if cholesterol_type == "Triglycerides":
            return value * 88.57

        return value * 38.67

    raise ValueError(
        f"Unsupported cholesterol unit: {unit}"
    )



def validate_measurements(patient_data):
    errors = []
    warnings = []

    # 1. Validate glucose and cholesterol
    for field in ("glucose", "cholesterol"):
        value = patient_data.get(field)

        try:
            numeric_value = float(value)

            if not np.isfinite(numeric_value) or numeric_value <= 0:
                errors.append(
                    f"{field.capitalize()} must be a finite value greater than zero."
                )

            elif numeric_value > 1000:
                warnings.append(
                    f"{field.capitalize()} value is unusually high. "
                    "Verify the value and units."
                )

        except (TypeError, ValueError):
            errors.append(
                f"{field.capitalize()} must be numeric."
            )

    # 2. Validate glucose measurement context
    if patient_data.get("glucose_context") in (None, "Unknown"):
        warnings.append(
            "Confirm whether glucose was measured fasting, randomly, or after a meal."
        )

    # 3. Validate cholesterol type
    if patient_data.get("cholesterol_type") in (None, "Unknown"):
        warnings.append(
            "Confirm whether the lipid measurement is total cholesterol, LDL, HDL, or triglycerides."
        )

    # 4. Validate blood pressure values
    for field in ("systolic", "diastolic"):
        try:
            value = float(patient_data[field])

            if not np.isfinite(value) or value <= 0:
                errors.append(
                    f"{field.capitalize()} must be a positive finite value."
                )

        except (KeyError, TypeError, ValueError):
            errors.append(
                f"{field.capitalize()} must be numeric."
            )

    # 5. Check systolic and diastolic relationship
    try:
        systolic = float(patient_data["systolic"])
        diastolic = float(patient_data["diastolic"])

        if (
            np.isfinite(systolic)
            and np.isfinite(diastolic)
            and systolic > 0
            and diastolic > 0
            and systolic < diastolic
        ):
            warnings.append(
                "Recorded diastolic pressure exceeds systolic pressure. "
                "Verify the original measurements."
            )

    except (KeyError, TypeError, ValueError):
        pass

    # 6. Validate fasting duration
    if patient_data.get("glucose_context") == "Fasting":

        fasting_hours = patient_data.get("fasting_hours")

        try:
            fasting_hours = float(fasting_hours)

            if (
                not np.isfinite(fasting_hours)
                or fasting_hours < 8
                or fasting_hours > 24
            ):
                warnings.append(
                    "Verify whether the fasting duration meets "
                    "the required clinical testing protocol."
                )

        except (TypeError, ValueError):
            warnings.append(
                "Fasting duration is missing or invalid. "
                "Verify the measurement context."
            )

    # 7. Return validation results after all checks
    return {
        "status": "ERROR" if errors else (
            "APPROVED_WITH_WARNINGS" if warnings else "PASSED"
        ),
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0,
        "ready_for_prediction": len(errors) == 0,
        "requires_clinician_review": True,
    }


def predict_dnn_score(
    patient_data,
    model,
    preprocessor,
    feature_columns
):

    # Check required model features
    missing = [
        column for column in feature_columns
        if column not in patient_data
    ]

    if missing:
        raise ValueError(
            f"Missing required DNN input features: {missing}"
        )

    # Prepare patient data in the original feature order
    patient_df = pd.DataFrame(
        [
            {
                column: patient_data[column]
                for column in feature_columns
            }
        ],
        columns=feature_columns
    )

    # Apply the same preprocessing used during DNN training
    processed = preprocessor.transform(patient_df)

    # Convert sparse matrix to dense matrix if necessary
    if hasattr(processed, "toarray"):
        processed = processed.toarray()

    # Convert input to float32 for TensorFlow
    processed = np.asarray(
        processed,
        dtype=np.float32
    )

    # Check for invalid processed values
    if not np.all(np.isfinite(processed)):
        raise ValueError(
            "DNN input contains invalid numerical values."
        )

    # Generate prediction using TensorFlow DNN
    prediction = np.asarray(
        model.predict(processed, verbose=0)
    ).reshape(-1)

    if prediction.size != 1 or not np.isfinite(prediction[0]):
        raise ValueError(
            "DNN returned an invalid prediction."
        )

    return float(prediction[0])

class DiabetesPredictionAgent:

    def __init__(
        self,
        model,
        preprocessor,
        feature_columns
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_columns = feature_columns

    def predict(self, patient):

        score = predict_dnn_score(
            patient,
            self.model,
            self.preprocessor,
            self.feature_columns
        )

        return {
            "score": score,
            "prediction_type": "regression_score",
            "model": "TensorFlow DNN",
            "interpretation": (
                "This is an estimate of the dataset's existing "
                "diabetes_probability score. It is not a clinically "
                "validated probability or diagnosis."
            )
        }



class DataQualityAgent:
    def check_patient(self, patient_data):
        return validate_measurements(patient_data)





class PatientExplanationAgent:
    def explain(self, prediction_result, risk_result):
        return {
            "prediction_explanation": prediction_result.get(
                "interpretation", "Prediction interpretation is unavailable."
            ),
            "identified_recorded_factors": risk_result.get("recorded_factors", []),
            "measurements_for_review": [
                "Verify glucose units and fasting/random/post-meal context.",
                "Verify cholesterol units and whether the result is total cholesterol, LDL, HDL, or triglycerides.",
                "Verify blood-pressure measurements and source documentation.",
            ],
            "limitation": (
                "This output estimates the existing dataset target. "
                "It is not a confirmed clinical diagnosis or validated clinical probability."
            ),
            "clinician_review_required": True,
        }



class RiskFactorAgent:

    def identify(self, patient):

        factors = []
        findings = []

        def number(field):
            try:
                value = float(patient[field])
                return value if np.isfinite(value) else None
            except (KeyError, TypeError, ValueError):
                return None

        # 1. Family history
        family = str(patient.get("family_history", "")).strip().lower()

        if family in ["1", "yes", "true"]:
            factors.append("Positive family history")
            findings.append(
                "A family history of diabetes is recorded."
            )

        # 2. Physical activity
        activity = str(
            patient.get("physical_activity_level", "")
        ).strip().lower()

        if activity in ["low", "sedentary", "inactive"]:
            factors.append("Low physical activity")
            findings.append(
                "The patient's recorded physical activity level is low."
            )

        # 3. Smoking
        smoking = str(patient.get("smoker", "")).strip().lower()

        if smoking in ["1", "yes", "true"]:
            factors.append("Smoking history")
            findings.append(
                "Smoking is recorded as a lifestyle risk factor."
            )

        # 4. BMI
        bmi = number("bmi")
        age = number("age")

        if bmi is not None and age is not None and age >= 20:

            if bmi < 18.5:
                findings.append(
                    f"BMI is {bmi:.2f}, below the usual adult healthy range."
                )

            elif bmi < 25:
                findings.append(
                    f"BMI is {bmi:.2f}, within the usual adult healthy range."
                )

            elif bmi < 30:
                factors.append("BMI in overweight range")
                findings.append(
                    f"BMI is {bmi:.2f}, within the adult overweight range."
                )

            else:
                factors.append("BMI in obesity range")
                findings.append(
                    f"BMI is {bmi:.2f}, within the adult obesity range."
                )

        # 5. Blood pressure
        systolic = number("systolic")
        diastolic = number("diastolic")

        if systolic is not None and diastolic is not None:

            if systolic >= 140 or diastolic >= 90:
                factors.append("High blood pressure reading")
                findings.append(
                    f"Recorded blood pressure is {systolic:.0f}/"
                    f"{diastolic:.0f} mmHg, in the higher BP category."
                )

            elif systolic >= 130 or diastolic >= 80:
                factors.append("Above-normal blood pressure reading")
                findings.append(
                    f"Recorded blood pressure is {systolic:.0f}/"
                    f"{diastolic:.0f} mmHg."
                )

        # 6. Glucose
        glucose = number("glucose")

        if glucose is not None:
            findings.append(
                f"Recorded glucose measurement: {glucose:.1f} "
                f"{patient.get('glucose_unit', 'dataset unit')}."
            )

        # 7. Cholesterol
        cholesterol = number("cholesterol")

        if cholesterol is not None:
            findings.append(
                f"Recorded cholesterol measurement: {cholesterol:.1f} "
                f"{patient.get('cholesterol_unit', 'dataset unit')}."
            )

        if not factors:
            factors.append("No listed rule-based risk indicator identified")

        return {
            "recorded_factors": factors,
            "patient_findings": findings,
            "rule_limitation": (
                "These are screening indicators based on recorded "
                "features, not a validated clinical risk assessment."
            )
        }


risk_factor_agent = RiskFactorAgent()

class PatientSpecificRecommendationAgent:

    def generate(self, patient, prediction_result, risk_result):

        recommendations = []
        findings = []

        def number(field):
            try:
                value = float(patient[field])
                return value if np.isfinite(value) else None
            except (KeyError, TypeError, ValueError):
                return None

        def add(priority, topic, recommendation, reason):

            recommendations.append({
                "priority": priority,
                "topic": topic,
                "recommendation": recommendation,
                "reason": reason
            })

        age = number("age")
        bmi = number("bmi")
        systolic = number("systolic")
        diastolic = number("diastolic")
        glucose = number("glucose")

        activity = str(
            patient.get("physical_activity_level", "")
        ).strip().lower()

        family = str(
            patient.get("family_history", "")
        ).strip().lower()

        smoking = str(
            patient.get("smoker", "")
        ).strip().lower()

        glucose_context = str(
            patient.get("glucose_context", "Unknown")
        ).strip().lower()

        glucose_unit = str(
            patient.get("glucose_unit", "mg/dL")
        ).strip().lower()

        # ---------------------------------
        # 1. BMI-BASED RECOMMENDATIONS
        # ---------------------------------

        if bmi is not None and age is not None and age >= 20:

            if bmi < 18.5:
                add(
                    "MODERATE",
                    "Nutrition and body weight",
                    "Arrange a nutritional assessment and develop "
                    "a balanced meal plan to support a healthy body weight.",
                    f"The recorded BMI is {bmi:.2f}."
                )

            elif bmi < 25:
                add(
                    "MAINTENANCE",
                    "Healthy body weight",
                    "Maintain the current healthy weight through "
                    "balanced nutrition and regular physical activity.",
                    f"The recorded BMI is {bmi:.2f}, within the usual "
                    "adult healthy range."
                )

            elif bmi < 30:
                add(
                    "MODERATE",
                    "Weight management",
                    "Develop a sustainable nutrition and physical "
                    "activity plan to support gradual weight management.",
                    f"The recorded BMI is {bmi:.2f}, within the "
                    "adult overweight range."
                )

            else:
                add(
                    "MODERATE",
                    "Weight management",
                    "Consider a structured, clinician-supported "
                    "weight-management programme.",
                    f"The recorded BMI is {bmi:.2f}, within the "
                    "adult obesity range."
                )

        # ---------------------------------
        # 2. BLOOD PRESSURE RECOMMENDATIONS
        # Assumes values are in mmHg.
        # ---------------------------------

        if systolic is not None and diastolic is not None:

            if systolic >= 180 or diastolic >= 120:

                add(
                    "URGENT",
                    "Blood pressure",
                    "Arrange immediate clinical assessment. If the "
                    "patient has chest pain, shortness of breath, "
                    "weakness, vision changes, or difficulty speaking, "
                    "seek emergency medical care.",
                    f"Recorded blood pressure is "
                    f"{systolic:.0f}/{diastolic:.0f} mmHg."
                )

            elif systolic >= 140 or diastolic >= 90:

                add(
                    "HIGH",
                    "Blood pressure",
                    "Arrange timely clinical follow-up and a structured "
                    "blood-pressure management plan. Discuss reducing "
                    "excess dietary salt and adopting a heart-healthy "
                    "eating pattern.",
                    f"Recorded blood pressure is "
                    f"{systolic:.0f}/{diastolic:.0f} mmHg."
                )

            elif systolic >= 130 or diastolic >= 80:

                add(
                    "MODERATE",
                    "Blood pressure",
                    "Encourage regular physical activity, a heart-healthy "
                    "diet, and follow-up blood-pressure monitoring.",
                    f"Recorded blood pressure is "
                    f"{systolic:.0f}/{diastolic:.0f} mmHg."
                )

        # ---------------------------------
       
        # 3. GLUCOSE-BASED RECOMMENDATIONS

        if glucose is not None and glucose_unit in [
            "mg/dl", "mg/dl."
        ]:

            if glucose_context == "fasting":

                if 100 <= glucose <= 125:
                    add(
                        "HIGH",
                        "Glucose assessment",
                        "Discuss HbA1c testing or repeat fasting "
                        "plasma glucose assessment with the clinician.",
                        f"Fasting glucose is {glucose:.1f} mg/dL."
                    )

                elif glucose >= 126:
                    add(
                        "HIGH",
                        "Glucose assessment",
                        "Arrange clinical assessment and appropriate "
                        "diagnostic testing. Do not establish a diagnosis "
                        "from this single result.",
                        f"Recorded fasting glucose is {glucose:.1f} mg/dL."
                    )

            elif glucose_context == "random":

                if glucose >= 200:
                    add(
                        "HIGH",
                        "Glucose assessment",
                        "Arrange prompt clinical assessment, especially "
                        "if symptoms are present.",
                        f"Recorded random glucose is {glucose:.1f} mg/dL."
                    )

                else:
                    add(
                        "MODERATE",
                        "Glucose assessment",
                        "Consider HbA1c or fasting plasma glucose "
                        "screening according to clinical assessment.",
                        "The recorded glucose was a random measurement."
                    )

            elif glucose_context == "post-meal":
                add(
                    "MODERATE",
                    "Post-meal glucose assessment",
                    "Review the measurement timing and consider "
                    "appropriate validated clinical testing.",
                    f"Recorded post-meal glucose is {glucose:.1f} mg/dL."
                )

            else:
                add(
                    "MODERATE",
                    "Glucose assessment",
                    "Arrange appropriate testing with documented "
                    "glucose measurement context.",
                    "The glucose measurement context is unknown."
                )


        # ---------------------------------
        # 4. FAMILY HISTORY
        # ---------------------------------

        if family in ["1", "yes", "true"]:

            add(
                "MODERATE",
                "Family history",
                "Include family history in the patient's diabetes "
                "screening plan and discuss an appropriate screening "
                "schedule with the clinician.",
                "A positive family history of diabetes is recorded."
            )

        # ---------------------------------
        # 5. PHYSICAL ACTIVITY
        # ---------------------------------

        if activity in ["low", "sedentary", "inactive"]:

            add(
                "MODERATE",
                "Physical activity",
                "Start with regular walking or another suitable "
                "low-impact activity. Gradually increase activity "
                "according to the patient's physical ability and "
                "clinical advice.",
                "The patient's recorded physical activity level is low."
            )

        # ---------------------------------
        # 6. SMOKING
        # ---------------------------------

        if smoking in ["1", "yes", "true"]:

            add(
                "MODERATE",
                "Smoking cessation",
                "Offer smoking cessation counselling and discuss "
                "available cessation support services.",
                "Smoking is recorded in the patient's history."
            )

        # ---------------------------------
        # 7. CHOLESTEROL
        # ---------------------------------

        cholesterol = number("cholesterol")

        cholesterol_type = str(
            patient.get("cholesterol_type", "Unknown")
        ).strip().lower()

        if cholesterol is not None:

            if cholesterol_type in [
                "total", "total cholesterol"
            ]:

                add(
                    "MODERATE",
                    "Cardiovascular health",
                    "Include the lipid profile in cardiovascular risk "
                    "assessment and discuss heart-healthy nutrition "
                    "with the clinician.",
                    "A total cholesterol measurement is recorded."
                )

            elif cholesterol_type in [
                "ldl", "hdl", "triglycerides"
            ]:

                add(
                    "MODERATE",
                    "Lipid management",
                    "Interpret this lipid measurement as part of the "
                    "complete lipid profile and the patient's overall "
                    "cardiovascular risk assessment.",
                    f"The recorded lipid measurement is identified as "
                    f"{cholesterol_type.upper()}."
                )

        # ---------------------------------
        # 8. MODEL SCORE INTERPRETATION
        # ---------------------------------

        score = prediction_result.get("score")

        model_note = (
            "The model output is an estimate of the dataset's "
            "diabetes_probability target. It is not a clinically "
            "validated probability and must not be treated as a diagnosis."
        )

        # ---------------------------------
        # 9. FINAL REPORT
        # ---------------------------------

        if not recommendations:

            add(
                "ROUTINE",
                "Preventive health",
                "Continue healthy eating, regular physical activity, "
                "and routine health screening according to the "
                "patient's clinical needs.",
                "The current rule set did not identify a specific "
                "actionable issue."
            )

        return {

            "patient_findings": risk_result.get(
                "patient_findings", []
            ),

            "identified_risk_factors": risk_result.get(
                "recorded_factors", []
            ),

            "predicted_dataset_score": score,

            "model_interpretation": model_note,

            "recommended_review": recommendations,

            "number_of_recommendations": len(recommendations),

            "approval_required": True,

            "autonomous_clinical_action": False
        }


recommendation_agent = PatientSpecificRecommendationAgent()

class ClinicianReviewAgent:

    def create_report(
        self,
        validation,
        prediction,
        risk_result,
        explanation,
        recommendation
    ):

        return {

            "patient_report": {

                "data_quality_status": validation["status"],

                "prediction_score": prediction["score"],

                "prediction_interpretation": prediction["interpretation"],

                "patient_findings": recommendation["patient_findings"],

                "identified_risk_factors": recommendation[
                    "identified_risk_factors"
                ],

                "personalized_recommendations": recommendation[
                    "recommended_review"
                ],

                "number_of_recommendations": recommendation[
                    "number_of_recommendations"
                ]
            },

            "clinician_approval_required": True,

            "clinical_action_status": "PENDING_CLINICIAN_REVIEW",

            "autonomous_diagnosis_or_treatment": False
        }


clinician_agent = ClinicianReviewAgent()


class AgentOrchestrator:

    def __init__(
        self,
        model,
        preprocessor,
        feature_columns
    ):

        self.data_quality_agent = DataQualityAgent()

        self.prediction_agent = DiabetesPredictionAgent(
            model,
            preprocessor,
            feature_columns
        )

        self.risk_factor_agent = RiskFactorAgent()
        self.explanation_agent = PatientExplanationAgent()
        self.recommendation_agent = PatientSpecificRecommendationAgent()
        self.clinician_agent = ClinicianReviewAgent()

    def run(self, patient_data):

        validation = self.data_quality_agent.check_patient(
            patient_data
        )

        if not validation["ready_for_prediction"]:
            return {
                "status": "DATA_QUALITY_FAILED",
                "quality_report": validation
            }

        prediction = self.prediction_agent.predict(patient_data)

        risk_result = self.risk_factor_agent.identify(
            patient_data
        )

        explanation = self.explanation_agent.explain(
            prediction,
            risk_result
        )

        recommendation = self.recommendation_agent.generate(
            patient_data,
            prediction,
            risk_result
        )

        clinician_report = self.clinician_agent.create_report(
            validation,
            prediction,
            risk_result,
            explanation,
            recommendation
        )

        return {
            "status": "SUCCESS",
            "quality_report": validation,
            "prediction": prediction,
            "risk_factors": risk_result,
            "explanation": explanation,
            "recommendation": recommendation,
            "clinician_report": clinician_report
        }


def render_result(result):
    if result["status"] != "SUCCESS":
        st.error("Input validation failed. Correct the errors before prediction.")
        for issue in result["quality_report"]["errors"]:
            st.write(f"- {issue}")
        return

    report = result["clinician_report"]["patient_report"]
    score = float(report["prediction_score"])

    st.subheader("Model output")
    st.metric("Estimated dataset score", f"{score:.4f}")
    st.caption(
        "This number is the model's regression estimate for the dataset target. "
        "It must not be interpreted as a patient's true probability of diabetes."
    )

    quality = result["quality_report"]
    st.subheader("Data quality")
    st.write(f"Status: **{quality['status']}**")
    for warning in quality["warnings"]:
        st.warning(warning)

    st.subheader("Recorded findings")
    findings = report["patient_findings"]
    if findings:
        for item in findings:
            st.write(f"- {item}")
    else:
        st.write("No findings were generated by the current rule set.")

    st.subheader("Rule-based recorded indicators")
    for item in report["identified_risk_factors"]:
        st.write(f"- {item}")

    st.subheader("Patient-specific review recommendations")
    recommendations = report["personalized_recommendations"]
    for index, item in enumerate(recommendations, start=1):
        with st.expander(
            f"{index}. {item['topic']} — {item['priority']}", expanded=True
        ):
            st.write(item["recommendation"])
            st.caption(f"Reason: {item['reason']}")

    st.subheader("Clinician review")
    st.error("PENDING CLINICIAN REVIEW")
    st.write("Clinician approval required: **Yes**")
    st.write("Autonomous diagnosis or treatment: **No**")
    st.write(
        "Recommended review: Verify measurement units, review medical history, "
        "and assess diabetes using appropriate validated clinical tests. "
        "Clinician approval is required before any clinical action."
    )

    export_payload = {
        "status": result["status"],
        "quality_report": result["quality_report"],
        "prediction": result["prediction"],
        "risk_factors": result["risk_factors"],
        "explanation": result["explanation"],
        "recommendation": result["recommendation"],
        "clinician_report": result["clinician_report"],
    }
    st.download_button(
        "Download review report (JSON)",
        data=json.dumps(export_payload, indent=2, ensure_ascii=False, default=str),
        file_name="diabetes_clinician_review_report.json",
        mime="application/json",
    )


with st.sidebar:
    st.header("About this prototype")
    st.write(
       "This application uses a trained TensorFlow DNN regression model "
"and coordinates data-quality, prediction, risk-factor identification, "
"explanation, patient-specific recommendation, and clinician-review agents."
    )
    st.caption("No autonomous diagnosis, treatment, or clinical action is performed.")

try:

    model, preprocessor, feature_columns = load_artifacts()

    st.success("TensorFlow DNN model loaded successfully.")

except Exception as exc:

    st.error("The trained DNN model is not ready.")
    st.exception(exc)

    st.info(
        "Make sure these three files are uploaded to the root "
        "of your Hugging Face Space: "
        "diabetes_score_dnn.keras, "
        "diabetes_dnn_preprocessor.pkl, "
        "feature_columns.json."
    )

    st.stop()


orchestrator = AgentOrchestrator(
    model,
    preprocessor,
    feature_columns
)
st.header("New patient record")

st.write(
    "Enter demonstration or appropriately de-identified data. "
    "All fields are processed as model inputs only; clinician review remains mandatory."
)
glucose_context = st.selectbox(
    "Glucose context",
    ["Fasting", "Random", "Post-meal", "Unknown"]
)

with st.form("patient_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input(
            "Age (years)", min_value=18, max_value=100, value=30
        )
        gender = st.selectbox("Gender", ["Male", "Female"])
        bmi = st.number_input(
            "BMI", min_value=10.0, max_value=80.0, value=25.0, step=0.1
        )
        systolic = st.number_input(
            "Systolic blood pressure (mmHg)",
            min_value=50, max_value=260, value=120
        )
        diastolic = st.number_input(
            "Diastolic blood pressure (mmHg)",
            min_value=30, max_value=180, value=80
        )

    with right:
        glucose_value = st.number_input(
            "Glucose measurement",
            min_value=0.1, max_value=2000.0, value=100.0, step=0.1
        )

        glucose_unit = st.selectbox(
            "Glucose unit", ["mg/dL", "mmol/L"]
        )

        fasting_hours = None
        hours_after_meal = None

        if glucose_context == "Fasting":
            fasting_hours = st.number_input(
                "Fasting duration (hours)",
                min_value=0.0,
                max_value=24.0,
                value=8.0,
                step=1.0
            )

        elif glucose_context == "Post-meal":
            hours_after_meal = st.number_input(
                "Hours after meal",
                min_value=0.0,
                max_value=24.0,
                value=2.0,
                step=0.5
            )

        cholesterol_value = st.number_input(
            "Cholesterol / lipid measurement",
            min_value=0.1,
            max_value=3000.0,
            value=180.0,
            step=0.1
        )

        cholesterol_unit = st.selectbox(
            "Cholesterol unit", ["mg/dL", "mmol/L"]
        )

        cholesterol_type = st.selectbox(
            "Cholesterol type",
            ["Total cholesterol", "LDL", "HDL", "Triglycerides", "Unknown"]
        )


    st.divider()
    physical_activity = st.selectbox(
        "Physical activity level", ["low", "moderate", "high"]
    )
    family_history = st.selectbox(
        "Family history of diabetes", ["No", "Yes"]
    )
    smoker = st.selectbox("Smoking history", ["No", "Yes"])

    submitted = st.form_submit_button(
        "Run prediction and agent review", type="primary", use_container_width=True
    )



if submitted:

    try:
        # Step 1: Convert glucose to mg/dL
        glucose_mg_dl = convert_glucose(
            glucose_value,
            glucose_unit
        )

        # Step 2: Convert cholesterol to mg/dL
        cholesterol_mg_dl = convert_cholesterol(
            cholesterol_value,
            cholesterol_unit,
            cholesterol_type
        )

        # Step 3: Construct patient data
        patient_data = {
            "age": int(age),
            "gender": gender,
            "bmi": float(bmi),
            "systolic": float(systolic),
            "diastolic": float(diastolic),

            "cholesterol": float(cholesterol_mg_dl),
            "glucose": float(glucose_mg_dl),

            "physical_activity_level": physical_activity,
            "family_history": 1 if family_history == "Yes" else 0,
            "smoker": 1 if smoker == "Yes" else 0,

            "glucose_context": glucose_context,
            "glucose_unit": "mg/dL",

            "fasting_hours": (
                float(fasting_hours)
                if glucose_context == "Fasting"
                else None
            ),

            "hours_after_meal": (
                float(hours_after_meal)
                if glucose_context == "Post-meal"
                else None
            ),

            "cholesterol_unit": "mg/dL",
            "cholesterol_type": cholesterol_type
        }

        # Step 4: Run all six agents
        result = orchestrator.run(patient_data)

        # Step 5: Display results
        render_result(result)

    except Exception as exc:
        st.error("Prediction or agent execution failed.")
        st.exception(exc)


st.divider()
st.caption(
    "Research prototype. The dataset target's provenance and clinical validity "
    "have not been established. This public app is not approved for clinical use."
)
