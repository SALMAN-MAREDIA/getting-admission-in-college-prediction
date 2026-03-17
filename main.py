"""
============================================================
 College Admission Prediction – Main Pipeline
============================================================
Entry point that runs the complete ML pipeline:
  1. Data loading & exploration (EDA)
  2. Model training & evaluation
  3. Sample predictions on new applicant profiles
============================================================
"""

import os
import sys

# Fix Windows console encoding
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Make 'src' importable ────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from data_exploration import run_eda, load_data
from model_training import train_and_evaluate
from predict import predict_admission


def main():
    DATA_PATH = os.path.join(BASE_DIR, "dataset", "admission_data.csv")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

    # ── Step 1: EDA ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 1 : Exploratory Data Analysis")
    print("=" * 60 + "\n")
    df = run_eda(DATA_PATH, OUTPUT_DIR)

    # ── Step 2: Model Training ───────────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 2 : Model Training & Evaluation")
    print("=" * 60 + "\n")
    trained_models, results, feature_names = train_and_evaluate(df, OUTPUT_DIR)

    # ── Step 3: Sample Predictions ───────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 3 : Sample Predictions")
    print("=" * 60 + "\n")

    # Pick the best model
    best_name = max(results, key=lambda k: results[k]["R2 Score"])
    best_model, best_scaler = trained_models[best_name]
    print(f"  ** Using best model: {best_name} (R2 = {results[best_name]['R2 Score']:.4f})\n")

    # Test applicants
    sample_applicants = [
        {
            "label": "High-Profile Applicant",
            "gre": 337, "toefl": 118, "univ": 5,
            "sop": 4.5, "lor": 4.5, "cgpa": 9.65, "research": 1,
        },
        {
            "label": "Average Applicant",
            "gre": 310, "toefl": 105, "univ": 3,
            "sop": 3.0, "lor": 3.0, "cgpa": 8.10, "research": 0,
        },
        {
            "label": "Below-Average Applicant",
            "gre": 295, "toefl": 95, "univ": 1,
            "sop": 1.5, "lor": 1.5, "cgpa": 7.10, "research": 0,
        },
        {
            "label": "Strong Candidate with Research",
            "gre": 325, "toefl": 112, "univ": 4,
            "sop": 4.0, "lor": 4.0, "cgpa": 8.80, "research": 1,
        },
        {
            "label": "Moderate Candidate, No Research",
            "gre": 315, "toefl": 107, "univ": 3,
            "sop": 3.5, "lor": 3.0, "cgpa": 8.30, "research": 0,
        },
    ]

    print("-" * 65)
    print(f"  {'Applicant':<36} {'Chance':>8}  {'Status'}")
    print("-" * 65)
    for app in sample_applicants:
        result = predict_admission(
            best_model,
            best_scaler,
            gre_score=app["gre"],
            toefl_score=app["toefl"],
            university_rating=app["univ"],
            sop=app["sop"],
            lor=app["lor"],
            cgpa=app["cgpa"],
            research=app["research"],
        )
        print(f"  {app['label']:<36} {result['percentage']:>8}  {result['admission_status']}")
    print("-" * 65)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print(f"  Check the  outputs/  folder for all charts & reports.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
