# ❤️ Heart Attack Risk Prediction using Machine Learning & PyTorch

> An end-to-end Machine Learning project that predicts the risk of heart attack using patient health data. This project compares multiple classical machine learning algorithms with a PyTorch Neural Network and demonstrates why classical ML often outperforms deep learning on structured tabular datasets.

---

## 📌 Project Overview

Heart disease remains one of the leading causes of death worldwide. Early prediction of heart attack risk can assist healthcare professionals in making informed decisions and encourage preventive care.

This project builds a complete machine learning pipeline for predicting heart attack risk using patient medical information. The workflow includes data cleaning, exploratory data analysis, feature engineering, preprocessing, model training, hyperparameter tuning, cross-validation, evaluation, and comparison of classical machine learning models with a PyTorch neural network.

---

## 🎯 Objectives

- Predict whether a patient is at risk of a heart attack.
- Perform complete data preprocessing and feature engineering.
- Compare multiple machine learning algorithms.
- Evaluate model performance using various metrics.
- Implement a Neural Network using PyTorch.
- Analyze why classical ML performs better on tabular data.

---

# 📂 Dataset

The dataset contains patient health information including:

- Age
- Gender
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise Induced Angina
- ST Depression (Oldpeak)
- ST Slope
- Number of Major Vessels
- Thalassemia
- BMI
- Diabetes
- Smoking Status
- Alcohol Consumption
- Physical Activity
- Family History

### Target Variable

```
heart_attack_risk
```

- 0 → Low Risk
- 1 → High Risk

---

# 🛠️ Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- XGBoost
- PyTorch
- Joblib

---

# 📊 Exploratory Data Analysis (EDA)

Performed various visualizations including:

- Age Distribution
- Gender Distribution
- Chest Pain Analysis
- Smoking Status Analysis
- Alcohol Consumption Analysis
- Physical Activity Analysis
- Salary Distribution (if applicable)
- Correlation Analysis
- Feature Importance
- ROC Curve
- Model Comparison
- Actual vs Predicted Analysis

---

# ⚙️ Data Preprocessing

### Missing Value Handling

- Mean Imputation
- Mode Imputation

### Feature Engineering

- Feature Selection
- Categorical Encoding

### Data Transformation

- One-Hot Encoding
- Standard Scaling

### Pipeline

Implemented using

- Pipeline
- ColumnTransformer

to automate preprocessing.

---

# 🤖 Machine Learning Models

The following models were implemented and compared.

## Logistic Regression

- Binary Classification
- Baseline Model

---

## Decision Tree

- Tree-based Classification

---

## Random Forest

- Ensemble Learning
- Feature Importance

---

## XGBoost

- Gradient Boosting
- Optimized Tree Ensemble

---

## PyTorch Neural Network

Implemented a Feedforward Neural Network using:

- Linear Layers
- ReLU Activation
- BCEWithLogitsLoss
- Adam Optimizer
- DataLoader
- Mini Batch Training

Architecture

```
Input Layer
      ↓
64 Neurons
      ↓
32 Neurons
      ↓
16 Neurons
      ↓
Output Layer
```

---

# 📈 Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report
- ROC Curve

---

# 🔍 Hyperparameter Tuning

Random Forest was optimized using **GridSearchCV**.

### Parameters Tuned

- n_estimators
- max_depth
- min_samples_split

### Best Parameters

```python
{
    "max_depth": 15,
    "min_samples_split": 5,
    "n_estimators": 300
}
```

### Cross Validation

```
Mean CV Accuracy ≈ 77.75%
```

5-Fold Cross Validation was used to ensure the model generalized well on unseen data.

---

# 📊 Feature Importance

Feature importance analysis identified the most influential variables affecting heart attack prediction.

Some important features included:

- Number of Major Vessels
- Oldpeak
- Smoking Status
- Chest Pain Type
- Physical Activity
- Family History
- Age
- Exercise Angina
- Cholesterol

---

# 🧠 Classical ML vs Deep Learning

One of the key findings of this project was comparing classical machine learning models with a PyTorch Neural Network.

### Observation

The PyTorch Neural Network achieved lower performance than Logistic Regression and XGBoost.

### Reason

This dataset is a structured tabular dataset with a moderate number of samples.

Classical machine learning algorithms such as:

- Logistic Regression
- Random Forest
- XGBoost

often outperform simple neural networks on structured tabular data.

---

# 📁 Project Structure

```
Heart-Attack-Risk-Prediction/
│
├── Classical ML Model/
│   └── main.py
│
├── NN Model/
│   └── NN.py
│
├── Cleaning/
│   └── Cleaning.py
│
├── Dataset/
│   └── Dataset.csv
│
├── EDA/
│   ├── EDA.py
│
├── Feature Engineering/
│   └── feature_engineering.py
│
├── HyperTuning/
│   └── hyperparameter_tuning.py
│
├── Results/
│   ├── ALL Models
│
├── Saved Models/
│   ├── Heart_Attack_Model.pkl
│   └── Preprocessing_Pipeline.pkl
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 🚀 How to Run

Clone the repository

```bash
git clone https://github.com/yourusername/Heart-Attack-Risk-Prediction.git
```

Move into the project directory

```bash
cd Heart-Attack-Risk-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

Run the Neural Network

```bash
python NN.py
```

---

# 📌 Results

| Model | Accuracy |
|--------|---------:|
| Logistic Regression | ~78% |
| Random Forest | ~76% |
| Decision Tree | ~71% |
| XGBoost | ~78% |
| PyTorch Neural Network | ~71% |

---

# 🔮 Future Improvements

- Deploy using Streamlit
- SHAP Explainability
- LIME Explainability
- CatBoost Comparison
- LightGBM Comparison
- Automated Hyperparameter Optimization
- Model Monitoring
- Docker Deployment
- REST API using FastAPI

---

# 📚 Key Learning Outcomes

Through this project, I learned:

- End-to-End Machine Learning Workflow
- Data Cleaning
- Feature Engineering
- Pipeline Creation
- Cross Validation
- Hyperparameter Tuning
- Ensemble Learning
- XGBoost
- PyTorch Fundamentals
- Neural Networks
- Model Evaluation
- Explainability
- Comparing Classical ML with Deep Learning

---

# 👨‍💻 Author

**Arpit Shirbhate**

B.Tech Computer Science Engineering

Machine Learning | Data Science | AI Enthusiast

---

## ⭐ If you found this project useful, consider giving it a star!