import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Cleaning import clean_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,recall_score,precision_score,confusion_matrix,classification_report,f1_score)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


data = clean_data()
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

cat_attributes = ["gender","chest_pain_type","resting_ecg","st_slope","thalassemia","smoking_status","alcohol_consumption",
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

x_train = torch.tensor(x_train_prepared, dtype=torch.float32)
x_test = torch.tensor(x_test_prepared, dtype=torch.float32)

y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32).view(-1, 1)


from torch.utils.data import TensorDataset,DataLoader

train_data = TensorDataset(x_train,y_train)
test_data = TensorDataset(x_test,y_test)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False
)

class Model(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)

model = Model(input_features=x_train.shape[1])

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

losses = []   # <-- Add here

print(model)

epochs = 100

for epoch in range(epochs):

    model.train()

    for features, labels in train_loader:

        outputs = model(features)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    losses.append(loss.item())   # <-- Add here (stores loss for each epoch)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():

    for features, labels in test_loader:

        outputs = model(features)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).float()

        all_preds.append(predictions)
        all_labels.append(labels)

y_pred = torch.cat(all_preds).numpy()
y_true = torch.cat(all_labels).numpy()


model.eval()

with torch.no_grad():
    outputs = model(x_test)
    probabilities = torch.sigmoid(outputs)
    predictions = (probabilities >= 0.5).float()

y_true = y_test.numpy()
y_pred = predictions.numpy()

print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_true, y_pred):.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report")


# A feedforward neural network implemented in PyTorch achieved lower performance than Logistic Regression and XGBoost.
# This aligns with the observation that classical machine learning methods often outperform neural networks on medium-sized tabular datasets. 
# Therefore, Logistic Regression was selected as the final model.
