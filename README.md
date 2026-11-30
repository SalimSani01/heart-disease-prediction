# Heart Disease Prediction 🫀

A portfolio-grade machine learning project that predicts the likelihood of heart disease using routine clinical measurements — with a Streamlit web interface.

## Problem Statement
Cardiovascular disease is the #1 cause of death globally (~17.9M deaths/year). This project builds an ML classifier trained on 1025 real patient records to flag heart disease risk from 13 non-invasive clinical inputs.

## Dataset
- **Source:** [UCI Heart Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- **Records:** 1025 patients
- **Features:** 13 clinical attributes (age, blood pressure, cholesterol, ECG results, etc.)
- **Target:** 1 = heart disease, 0 = no disease

## Results
| Model | Test Accuracy |
|-------|--------------|
| Random Forest (Tuned) | ~90% |
| Logistic Regression | ~87% |
| SVM | ~86% |

## Project Structure
```
heart-disease-prediction/
├── data/heart.csv          # Dataset
├── src/
│   ├── preprocess.py       # Data loading & preprocessing
│   ├── train.py            # Model training, evaluation, tuning
│   └── predict.py          # Inference helper
├── model/                  # Saved model + scaler
├── app/app.py              # Streamlit web application
├── plots/                  # Generated charts
├── run_pipeline.py         # Master training script
└── requirements.txt
```

## Setup & Run

```bash
# 1. Clone and enter the project
cd heart-disease-prediction

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset
# Place heart.csv from Kaggle into data/

# 5. Train the model
python run_pipeline.py

# 6. Launch the web app
streamlit run app/app.py
```

## Tech Stack
- Python 3.10+
- scikit-learn · pandas · numpy
- matplotlib · seaborn
- Streamlit
- joblib
