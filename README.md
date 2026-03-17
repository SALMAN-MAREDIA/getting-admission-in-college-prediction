# ============================================================
#  College Admission Prediction – README
# ============================================================

# 🎓 College Admission Prediction using Machine Learning

A complete **Machine Learning project** that predicts the **chance of admission** 
into a university based on various academic and profile features.

---

## 📋 Dataset Features

| Feature            | Description                                  |
|--------------------|----------------------------------------------|
| Serial No.         | Unique row identifier                        |
| GRE Score          | Graduate Record Examination score (290-340)  |
| TOEFL Score        | Test of English as a Foreign Language (90-120)|
| University Rating  | Rating of the university (1-5)               |
| SOP                | Statement of Purpose strength (1-5)          |
| LOR                | Letter of Recommendation strength (1-5)      |
| CGPA               | Undergraduate CGPA (6.5-10.0)                |
| Research           | Research experience (0 or 1)                 |
| Chance of Admit    | Probability of admission (0-1) – **Target**  |

---

## 🚀 Project Structure

```
college admission prediction/
│
├── dataset/
│   └── admission_data.csv          # Dataset (200 records)
│
├── src/
│   ├── data_exploration.py         # EDA & visualizations
│   ├── model_training.py           # Train & evaluate ML models
│   └── predict.py                  # Make predictions on new data
│
├── outputs/                        # Auto-generated plots & results
│
├── requirements.txt                # Python dependencies
├── main.py                         # Run the full pipeline
└── README.md                       # This file
```

---

## ⚙️ Setup & Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py
```

---

## 🧠 Models Used

1. **Linear Regression** – Baseline model
2. **Random Forest Regressor** – Ensemble tree-based model
3. **Gradient Boosting Regressor** – Advanced boosting model

---

## 📊 Outputs

Running `main.py` generates the following in the `outputs/` folder:

- `correlation_heatmap.png` – Feature correlation matrix
- `feature_distributions.png` – Distribution of all features
- `gre_vs_admit.png` – GRE Score vs Chance of Admit
- `cgpa_vs_admit.png` – CGPA vs Chance of Admit
- `model_comparison.png` – Visual comparison of model performance
- `model_results.txt` – Detailed metrics (MAE, MSE, RMSE, R²)

---

## 📈 Key Findings

- **CGPA** and **GRE Score** are the strongest predictors of admission.
- **Research experience** provides a noticeable boost.
- **Gradient Boosting** typically achieves the best R² score.

---

## 👤 Author

Made by **Salman Maredia** as a Machine Learning academic project.
