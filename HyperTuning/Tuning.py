import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Cleaning import clean_data
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score,recall_score,precision_score,confusion_matrix,classification_report
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


data = clean_data().drop(["gender","resting_ecg","alcohol_consumption"],axis = 1)
data.columns = data.columns.str.strip()

print(data.head())

print(data.tail())

print(data.info())

print(data.describe())

#Null Values
print("\n")
null_count = data.isnull().sum()
print("Null values After in Dataset: ", null_count)

x = data.drop(["patient_id","heart_attack_risk"],axis = 1)
y = data["heart_attack_risk"]

print("\n")
print("Input Shape: ", x.shape)
print("Output Shape: ", y.shape)

#Data Seperation
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print("\n")

print("Training Shape: ",x_train.shape)
print("Testing Shape: ",x_test.shape)
print("Training Shape: ",y_train.shape)
print("Testing Shape: ",y_test.shape)

num_attributes = ["age","resting_bp","cholesterol","fasting_blood_sugar","max_heart_rate","exercise_angina",
                  "oldpeak","num_major_vessels","bmi","family_history","diabetes"]

cat_attributes = ["chest_pain_type","st_slope","thalassemia","smoking_status",
                  "physical_activity"]


num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler())
])

cat_pipeline = Pipeline([
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    ("cat",cat_pipeline,cat_attributes)
])

x_train_prepared = full_pipeline.fit_transform(x_train)
x_test_prepared = full_pipeline.transform(x_test)

print("\n")

print("Training Shape: ",x_train_prepared.shape)
print("Testing Shape: ",x_test_prepared.shape)

print("=" * 50)
print("Logistic Regression")
model = LogisticRegression(
    max_iter=100,
    random_state=42
)

model.fit(x_train_prepared,y_train)

predictions = model.predict(x_test_prepared)
print("=" * 50)
log_acc = accuracy_score(y_test,predictions)
print("Accuracy: ", log_acc)
print("Precision: ", precision_score(y_test,predictions))
print("Recall: ", recall_score(y_test,predictions))
print("Matrix: ", confusion_matrix(y_test,predictions))
print("=" * 50)
print("Classification Report: ")
print(classification_report(y_test,predictions))
print("=" * 50)

print("=" * 50)
print("Random Forest Classifier")
ran_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)

ran_model.fit(x_train_prepared,y_train)

ran_predictions = ran_model.predict(x_test_prepared)
print("=" * 50)
rf_acc = accuracy_score(y_test,ran_predictions)
print("Accuracy: ", rf_acc)
print("Precision: ", precision_score(y_test,ran_predictions))
print("Recall: ", recall_score(y_test,ran_predictions))
print("Matrix: ", confusion_matrix(y_test,ran_predictions))
print("=" * 50)
print("Classification Report:")
print(classification_report(y_test,ran_predictions))
print("=" * 50)

print("=" * 50)
print("Decision Tree Classifier")
dec_model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_split=5,
    random_state=42
)

dec_model.fit(x_train_prepared,y_train)

dec_predictions = dec_model.predict(x_test_prepared)
print("=" * 50)
dt_acc = accuracy_score(y_test,dec_predictions)
print("Accuracy: ",dt_acc)
print("Precision: ", precision_score(y_test,dec_predictions))
print("Recall: ", recall_score(y_test,dec_predictions))
print("Matrix: ", confusion_matrix(y_test,dec_predictions))
print("=" * 50)
print("Classification Report:")
print(classification_report(y_test,dec_predictions))
print("=" * 50)

print("=" * 50)
print("XGB Classifier")
x_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)

x_model.fit(x_train_prepared,y_train)

x_predictions = x_model.predict(x_test_prepared)
print("=" * 50)
xgb_acc = accuracy_score(y_test,x_predictions)
print("Accuracy: ", xgb_acc)
print("Precision: ", precision_score(y_test,x_predictions))
print("Recall: ", recall_score(y_test,x_predictions))
print("Matrix: ", confusion_matrix(y_test,x_predictions))
print("=" * 50)
print("Classification Report:")
print(classification_report(y_test,x_predictions))
print("=" * 50)

from sklearn.metrics import RocCurveDisplay

RocCurveDisplay.from_estimator(ran_model, x_test_prepared, y_test)
plt.show()

import pandas as pd

importance = pd.Series(
    ran_model.feature_importances_,
    index=full_pipeline.get_feature_names_out()
)

importance.sort_values().tail(15).plot(
    kind="barh",
    figsize=(8,6)
)

plt.title("Top 15 Feature Importance")
plt.show()


models = [
    "Logistic",
    "Random Forest",
    "Decision Tree",
    "XGBoost"
]

accuracy = [
    log_acc,
    rf_acc,
    dt_acc,
    xgb_acc
]

plt.figure(figsize=(7,4))
plt.barh(models, accuracy)

plt.ylabel("Accuracy")
plt.title("Model Comparison")

plt.show()


scores = cross_val_score(
    model,
    x_train_prepared,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Mean CV Accuracy:", scores.mean())
print("Fold Scores:", scores)
print("Mean Accuracy:", scores.mean())
print("Standard Deviation:", scores.std())


#Hyper Tuning
param_grids = {
    "n_estimators" : [100,200,300],
    "max_depth":[5,10,15],
    "min_samples_split":[2,5,10]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=param_grids,
    cv = 5,
    scoring="accuracy",
    n_jobs=1,
    verbose=3
)

grid.fit(x_train_prepared,y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV Accuracy:", grid.best_score_)
print(grid.best_estimator_)

best_model = grid.best_estimator_

best_predictions = best_model.predict(x_test_prepared)

print("Accuracy:", accuracy_score(y_test, best_predictions))
print(classification_report(y_test, best_predictions))

# refer Heart Disease/GridSearch_Results.md

probabilities = ran_model.predict_proba(x_test_prepared)[:, 1]

actual_vs_predicted = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": ran_predictions,
    "Probability": probabilities
})

actual_vs_predicted.to_csv(
    "Actual_vs_Predicted_XGBoost_after_tuning.csv",
    index=False
)

print(actual_vs_predicted.head())