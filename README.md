# PilgrimAI 🕋

**Global Islamic Pilgrimage Analytics & Predictive Intelligence Platform**

PilgrimAI is a Streamlit-based machine learning application for analyzing historical Islamic pilgrimage data (2000–2026) and predicting **economic impact in USD** using an optimized Gradient Boosting model.

## Features

* 📊 **Dashboard** — Key statistics, trends, pilgrimage types, and country analysis
* 🔎 **Exploratory Analysis** — Interactive filtering, demographics, correlations, and data export
* 🤖 **Impact Prediction** — Predict economic impact using historical and temporal features
* 📈 **Model Insights** — Performance metrics, feature importance, and model details
* ℹ️ **About** — Dataset, methodology, and project information

## Project Structure

```text
PilgrimAI/
├── main.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
└── assets/
    ├── dataset/
    │   └── Islamic_Pilgrimage_2000_2026_Dataset.csv
    ├── model/
    │   ├── PilgrimAI_Final_Model.pkl
    │   ├── PilgrimAI_Encoder.pkl
    │   └── PilgrimAI_Scaler.pkl
    ├── notebook/
    │   └── pilgrimai-muhammadzaintariq.ipynb
    └── srs/
```

## Machine Learning Model

| Metric           |                      Result |
| ---------------- | --------------------------: |
| Algorithm        | Gradient Boosting Regressor |
| Test R²          |                  **0.8173** |
| Test MAE         |                 **$439.9M** |
| Test RMSE        |                 **$636.5M** |
| Train/Test Split |                       80/20 |
| Random State     |                          42 |

**Preprocessing:** StandardScaler + OneHotEncoder

**Feature Engineering:**

* `Year_Index = Year - 2000`
* `Year_Squared = Year_Index²`

## Dataset

The dataset covers Islamic pilgrimage data from **2000–2026** and is synthetically generated for educational and research purposes.

## Installation & Usage

```bash
git clone https://github.com/zaintariq967/PilgrimAI-Islamic-Pilgrimage-Analytics
cd PilgrimAI

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

streamlit run main.py
```

> **Note:** The project requires `scikit-learn==1.6.1` to maintain compatibility with the serialized model.

## Author

**Muhammad Zain Tariq**
Machine Learning / AI / datascience Project
