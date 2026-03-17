"""
============================================================
 College Admission Prediction – Prediction Module
============================================================
Provides a function to make predictions on new applicant data
using any of the trained models.
"""

import numpy as np
import pandas as pd


def predict_admission(
    model,
    scaler,
    gre_score: float,
    toefl_score: float,
    university_rating: int,
    sop: float,
    lor: float,
    cgpa: float,
    research: int,
) -> dict:
    """
    Predict the chance of admission for a single applicant.

    Parameters
    ----------
    model : trained sklearn estimator
    scaler : fitted StandardScaler
    gre_score : GRE score (290-340)
    toefl_score : TOEFL score (90-120)
    university_rating : University rating (1-5)
    sop : SOP strength (1.0-5.0)
    lor : LOR strength (1.0-5.0)
    cgpa : CGPA (6.0-10.0)
    research : 0 or 1

    Returns
    -------
    dict with 'chance_of_admit' and 'admission_status'
    """
    features = np.array(
        [[gre_score, toefl_score, university_rating, sop, lor, cgpa, research]]
    )
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    # Clip to valid range
    prediction = float(np.clip(prediction, 0.0, 1.0))

    return {
        "chance_of_admit": round(prediction, 4),
        "percentage": f"{prediction * 100:.1f}%",
        "admission_status": (
            "[STRONG] High Chance" if prediction >= 0.80
            else "[MODERATE] Fair Chance" if prediction >= 0.60
            else "[LOW] Needs Improvement"
        ),
    }


def predict_batch(model, scaler, applicants_df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict admission chance for a batch of applicants.

    Parameters
    ----------
    model : trained sklearn estimator
    scaler : fitted StandardScaler
    applicants_df : DataFrame with the 7 feature columns

    Returns
    -------
    DataFrame with added 'Predicted Chance' and 'Status' columns
    """
    feature_cols = [
        "GRE Score", "TOEFL Score", "University Rating",
        "SOP", "LOR", "CGPA", "Research",
    ]
    X = applicants_df[feature_cols].values
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    predictions = np.clip(predictions, 0.0, 1.0)

    result = applicants_df.copy()
    result["Predicted Chance"] = predictions.round(4)
    result["Status"] = result["Predicted Chance"].apply(
        lambda p: (
            "Strong" if p >= 0.80
            else "Moderate" if p >= 0.60
            else "Low"
        )
    )
    return result


# ── Demo ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("This module provides predict_admission() and predict_batch().")
    print("Import it from another script or use main.py for the full pipeline.")
