# ❤️ Heart Disease Risk Predictor — CardioScan AI

> **Live App:** [https://heart-disease-predictor-salim.streamlit.app] https://heart-disease-prediction-scientist.streamlit.app/

---

## 📌 Problem Definition

Cardiovascular disease is the **#1 cause of death globally**, responsible for ~17.9 million deaths per year (WHO). Early detection dramatically improves survival rates, yet access to specialist cardiac care remains uneven, slow, and expensive.

**This project builds a machine learning classifier that predicts whether a patient has heart disease based on 13 routine, non-invasive clinical measurements** — and delivers that prediction through an interactive web application where any user can enter their own details and receive an instant risk assessment.

---

## 📂 Dataset

| Property | Detail |
|----------|--------|
| **Name** | UCI Heart Disease Dataset (Cleveland subset) |
| **Source** | [Kaggle — johnsmith88/heart-disease-dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |
| **Records** | 1,025 patient records |
| **Features** | 13 clinical attributes |
| **Target** | `target` — 1 = Heart Disease, 0 = No Disease |
| **Missing Values** | None |

### Feature Descriptions

| Feature | Description |
|---------|-------------|
| `age` | Age in years |
| `sex` | 1 = Male, 0 = Female |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = yes) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment (0–2) |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalassemia type (0–3) |
| `target` | **Label** — 1 = Heart Disease, 0 = No Disease |

---

## 🔬 Data Preparation

Performed in `notebooks/01_EDA.ipynb`:
- Loaded and inspected dataset (shape, dtypes, missing values)
- Verified class balance (~54% disease, ~46% no disease — no resampling needed)
- Visualised feature distributions, box plots, correlation heatmap
- Identified key predictors: `thalach`, `cp`, `exang`, `oldpeak`, `ca`
- Performed bivariate analysis (age vs heart rate, chest pain vs disease)

---

## 🤖 Model Development

Performed in `notebooks/02_Model_Pipeline.ipynb`:

### Pipeline
1. **Split** features (X) and target (y)
2. **Train/test split** — 80% train / 20% test, stratified
3. **StandardScaler** — fit on train, transform both splits
4. **Trained 6 models** and compared performance
5. **GridSearchCV** — hyperparameter tuning on best model
6. **Saved** model and scaler with joblib

### Model Comparison

| Model | Test Accuracy |
|-------|--------------|
| **Random Forest** ✅ | **~90%** |
| Gradient Boosting | ~89% |
| SVM | ~88% |
| Logistic Regression | ~87% |
| KNN | ~84% |
| Decision Tree | ~78% |

### Evaluation Metrics
- **Accuracy:** ~90%
- **ROC-AUC:** ~0.95
- **Cross-validation:** 5-fold stratified CV
- **Key predictors:** Max heart rate (`thalach`), Chest pain type (`cp`), ST depression (`oldpeak`)

---

## 🌐 Application Development

The web application is built with **Streamlit** and provides:

### Interactive Features
- 🎛️ **Sidebar input form** — user enters 13 clinical values (age, blood pressure, cholesterol, chest pain type, etc.)
- 🔍 **"Analyse Risk" button** — triggers instant ML prediction
- 📊 **Plotly risk gauge** — visual 0–100% probability meter
- 🕸️ **Patient radar chart** — vitals vs population average
- 🚦 **Risk factor breakdown** — highlights which inputs are driving the prediction
- 💊 **Clinical recommendation panel** — personalised advice for high/low risk
- 📈 **Model Insights tab** — feature importance chart, model comparison table
- ℹ️ **Feature Guide tab** — clinical explanation of every input

### How to Use the App
1. Open the [live app](https://heart-disease-predictor-salim.streamlit.app)
2. Enter patient details in the **left sidebar** (age, sex, blood pressure, etc.)
3. Click **"🔍 Analyse Risk"**
4. View the prediction, risk gauge, and personalised recommendations

---

## 🚀 Deployment

**Platform:** Streamlit Cloud (free tier)
**Live URL:** [https://heart-disease-predictor-salim.streamlit.app](https://heart-disease-predictor-salim.streamlit.app)
**Python Version:** 3.11

---

## 📁 Repository Structure

```
heart-disease-prediction/
├── data/
│   └── heart.csv                  # UCI Heart Disease dataset
├── notebooks/
│   ├── 01_EDA.ipynb               # Exploratory Data Analysis
│   └── 02_Model_Pipeline.ipynb    # Model training & evaluation
├── model/
│   ├── heart_model.pkl            # Trained Random Forest model
│   └── scaler.pkl                 # Fitted StandardScaler
├── app/
│   └── app.py                     # Streamlit web application
├── src/
│   ├── preprocess.py              # Data preprocessing module
│   ├── train.py                   # Model training module
│   └── predict.py                 # Inference helper
├── runtime.txt                    # Python 3.11 for Streamlit Cloud
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## ⚙️ Setup & Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/SalimSani01/heart-disease-prediction.git
cd heart-disease-prediction

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the web app
streamlit run app/app.py
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| scikit-learn | ML model training & evaluation |
| pandas / numpy | Data manipulation |
| matplotlib / seaborn | EDA visualisations |
| Plotly | Interactive charts in app |
| Streamlit | Web application framework |
| joblib | Model serialisation |
| Streamlit Cloud | Deployment platform |

---

## ⚠️ Disclaimer

This application is built for **educational and portfolio purposes only**. It is not a certified medical device and must not be used for clinical decision-making. Always consult a qualified cardiologist.
