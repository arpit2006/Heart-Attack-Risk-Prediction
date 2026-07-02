from flask import Flask, render_template, jsonify
import pandas as pd
import os

app = Flask(__name__)

def load_data():
    try:
        return pd.read_csv("../Dataset/Dataset.csv")
    except FileNotFoundError:
        return pd.read_csv(r"D:\Data Science\Models\Heart Disease\Dataset.csv")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    data = load_data()
    
    # 1. Heart Attack Risk vs Age
    age_risk = data.groupby("age")["heart_attack_risk"].mean().reset_index()
    
    # 2. Heart Attack Risk by Diabetes
    diabetes_risk = data.groupby("diabetes")["heart_attack_risk"].mean().reset_index()
    
    # 3. Heart Attack Risk by Gender
    gender_risk = data.groupby("gender")["heart_attack_risk"].mean().reset_index()
    
    # 4. Age counts
    age_counts = data["age"].value_counts().sort_index().reset_index()
    age_counts.columns = ['age', 'count']
    
    # 5. Gender counts
    gender_counts = data["gender"].value_counts().sort_index().reset_index()
    gender_counts.columns = ['gender', 'count']
    
    # 6. Alcohol counts
    alcohol_counts = data["alcohol_consumption"].value_counts().sort_index().reset_index()
    alcohol_counts.columns = ['alcohol_consumption', 'count']
    
    # 7. Heart Attack Risk by Alcohol
    alcohol_risk = data.groupby("alcohol_consumption")["heart_attack_risk"].mean().reset_index()
    
    return jsonify({
        "age_risk": {"labels": age_risk["age"].tolist(), "values": age_risk["heart_attack_risk"].tolist()},
        "diabetes_risk": {"labels": diabetes_risk["diabetes"].astype(str).tolist(), "values": diabetes_risk["heart_attack_risk"].tolist()},
        "gender_risk": {"labels": gender_risk["gender"].tolist(), "values": gender_risk["heart_attack_risk"].tolist()},
        "age_counts": {"labels": age_counts["age"].tolist(), "values": age_counts["count"].tolist()},
        "gender_counts": {"labels": gender_counts["gender"].tolist(), "values": gender_counts["count"].tolist()},
        "alcohol_counts": {"labels": alcohol_counts["alcohol_consumption"].tolist(), "values": alcohol_counts["count"].tolist()},
        "alcohol_risk": {"labels": alcohol_risk["alcohol_consumption"].tolist(), "values": alcohol_risk["heart_attack_risk"].tolist()}
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
