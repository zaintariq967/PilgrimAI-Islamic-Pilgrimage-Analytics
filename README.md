# PilgrimAI 🕋

**Global Islamic Pilgrimage Analytics & Predictive Intelligence Platform**

Professional Streamlit application for exploring historical Islamic pilgrimage data (2000–2026) and predicting **Economic Impact (USD)** with an optimized Gradient Boosting model.

## Features

- **Home Dashboard** — KPIs, temporal trends, pilgrimage type mix, top countries
- **Exploratory Analysis** — Interactive filters, trends, geography, demographics, correlation matrix, data export
- **Predict Impact** — Live inference form with engineered temporal features and historical context
- **Model Insights** — Hold-out metrics (R² 0.8173), hyperparameters, feature importance, model comparison
- **About** — Methodology, dataset summary, run instructions

## Project Structure

```
PilgrimAI/
├── main.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
└── assets/
    ├── dataset/Islamic_Pilgrimage_2000_2026_Dataset.csv
    ├── model/
    │   ├── PilgrimAI_Final_Model.pkl   # Full Pipeline (preprocessor + GB)
    │   ├── PilgrimAI_Encoder.pkl
    │   └── PilgrimAI_Scaler.pkl
    ├── notebook/pilgrimai-muhammadzaintariq.ipynb
    └── srs/
```

## Quick Start (PyCharm / Terminal)

```bash
# Create virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Install dependencies (scikit-learn version must match training)
pip install -r requirements.txt

# Run
streamlit run main.py
```

App opens at `http://localhost:8501`.

## Model Summary

| Item | Value |
|------|-------|
| Algorithm | GradientBoostingRegressor (optimized) |
| Preprocessing | StandardScaler + OneHotEncoder (ColumnTransformer) |
| Test R² | **0.8173** |
| Test MAE | ~$439.9 M |
| Test RMSE | ~$636.5 M |
| Train/Test | 80/20, `random_state=42` |

Engineered features: `Year_Index = Year - 2000`, `Year_Squared = Year_Index²`.

## Important

- Install **scikit-learn==1.6.1** (same version used when the model was serialized).
- Dataset is synthetically generated for educational / research use (CC0).
- Metrics are honest hold-out results; no artificial leakage or metric manipulation.

## Author

Portfolio / CV Machine Learning project — PilgrimAI.
