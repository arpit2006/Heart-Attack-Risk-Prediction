import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(r"D:\Data Science\Models\Heart Disease\Dataset.csv")

print(data.head())

print(data.tail())

print(data.info())

print(data.describe())

#ploting
# plt.plot(data["age"][:100])
# plt.plot(data["heart_attack_risk"][:100])
# plt.show()

plot = data.groupby("age")["heart_attack_risk"].mean()

plt.figure(figsize=(8,5))
plt.plot(plot.index, plot.values)

plt.xlabel("Age")
plt.ylabel("Mean Heart Attack Risk")
plt.title("Heart Attack Risk vs Age")

plt.grid(True)

plt.show()


# plot = data.groupby("diabetes")["heart_attack_risk"].mean()

# plt.figure(figsize=(8,5))
# plt.plot(plot.index, plot.values)

# plt.xlabel("Diabetes")
# plt.ylabel("Mean Heart Attack Risk")
# plt.title("Heart Attack Risk vs Age")

# plt.grid(True)
# plt.show()

plot = data.groupby("diabetes")["heart_attack_risk"].mean()

plt.bar(plot.index, plot.values)

plt.xlabel("Diabetes")
plt.ylabel("Mean Heart Attack Risk")
plt.title("Heart Attack Risk by Diabetes")

plt.show()


plot = data.groupby("gender")["heart_attack_risk"].mean()

plt.figure(figsize=(6,4))
plt.bar(plot.index, plot.values)

plt.xlabel("Gender")
plt.ylabel("Mean Heart Attack Risk")
plt.title("Mean Heart Attack Risk by Gender")

plt.show()

age_counts = data["age"].value_counts().sort_index()

plt.figure(figsize=(15,6))
age_counts.plot(kind='bar')

plt.xlabel("Age")
plt.xticks(rotation=90)

plt.show()


gender_counts = data["gender"].value_counts().sort_index()

plt.figure(figsize=(12,6))
gender_counts.plot(kind='barh')

plt.xlabel("Gender")
plt.xticks(rotation=90)

plt.show()

alcohol_counts = data["alcohol_consumption"].value_counts().sort_index()

plt.figure(figsize=(12,6))
alcohol_counts.plot(kind='barh')

plt.xlabel("Alcohol Consumer")
plt.xticks(rotation=90)
plt.show()

plot_alcohol = data.groupby("alcohol_consumption")["heart_attack_risk"].mean()

plt.figure(figsize=(6,4))
plt.barh(["Heavy", "Non-drinker","Moderate"], plot_alcohol.values)

plt.xlabel("Mean Heart Attack Risk")
plt.ylabel("Alcohol Consumption")
plt.title("Mean Heart Attack Risk by Alcohol Consumption")

plt.show()