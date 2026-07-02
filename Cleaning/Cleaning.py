import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def clean_data():
    data = pd.read_csv(r"D:\Data Science\Models\Heart Disease\Dataset.csv")
    data.columns = data.columns.str.strip()

    # print(data.head())

    # print(data.tail())

    # print(data.info())

    # print(data.describe())

    #Null Values
    null_count = data.isnull().sum()
    print("Null values in Before Dataset: ", null_count)

    print("\n")

    # print("Null Values Before in Resting BP: ", data["resting_bp"].isnull().sum())
    data["resting_bp"] = data["resting_bp"].fillna(data["resting_bp"].mean())
    # print("Null Values After in Resting BP: ", data["resting_bp"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Cholesterol: ", data["cholesterol"].isnull().sum())
    data["cholesterol"] = data["cholesterol"].fillna(data["cholesterol"].mean())
    # print("Null Values After in Cholesterol: ", data["cholesterol"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Fasting Blood Sugar: ", data["fasting_blood_sugar"].isnull().sum())

    data["fasting_blood_sugar"] = data["fasting_blood_sugar"].fillna(
    data["fasting_blood_sugar"].mode()[0]
    )
    # print("Null Values After in Fasting Blood Sugar: ", data["fasting_blood_sugar"].isnull().sum())

    # print("\n")

    # print("Null Values Before:", data["resting_ecg"].isnull().sum())
    data["resting_ecg"] = data["resting_ecg"].fillna(
        data["resting_ecg"].mode()[0]
    )
    # print("Null Values After:", data["resting_ecg"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Max Heart Rate : ", data["max_heart_rate"].isnull().sum())
    data["max_heart_rate"] = data["max_heart_rate"].fillna(data["max_heart_rate"].mean())
    # print("Null Values After in Max Heart Rate: ", data["max_heart_rate"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Old Peak : ", data["oldpeak"].isnull().sum())
    data["oldpeak"] = data["oldpeak"].fillna(data["oldpeak"].mean())
    # print("Null Values After in Old Peak: ", data["oldpeak"].isnull().sum())

    # print("\n")

    # print("Null Values Before in BMI : ", data["bmi"].isnull().sum())
    data["bmi"] = data["bmi"].fillna(data["bmi"].mean())
    # print("Null Values After in BMI: ", data["bmi"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Smoking:", data["smoking_status"].isnull().sum())
    data["smoking_status"] = data["smoking_status"].fillna(
        data["smoking_status"].mode()[0]
    )
    # print("Null Values After in Smoking:", data["smoking_status"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Alcohol Consumption:", data["alcohol_consumption"].isnull().sum())
    data["alcohol_consumption"] = data["alcohol_consumption"].fillna(
        data["alcohol_consumption"].mode()[0]
    )
    # print("Null Values After in Alcohol Consumption:", data["alcohol_consumption"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Physical Activity:", data["physical_activity"].isnull().sum())
    data["physical_activity"] = data["physical_activity"].fillna(
        data["physical_activity"].mode()[0]
    )
    # print("Null Values After in Physical Activity:", data["physical_activity"].isnull().sum())

    # print("\n")

    # print("Null Values Before in Stress Level : ", data["stress_level"].isnull().sum())
    data["stress_level"] = data["stress_level"].fillna(data["stress_level"].mean())
    # print("Null Values After in Stress Level: ", data["stress_level"].isnull().sum())
    return data
