import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Set page configuration for a modern look
st.set_page_config(
    page_title="Heart Attack Risk EDA",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #2c3e50;
        font-family: 'Inter', sans-serif;
    }
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🫀 Heart Attack Risk Exploratory Data Analysis")
st.markdown("An interactive dashboard to explore the factors contributing to heart attack risks.")

@st.cache_data
def load_data():
    # Load dataset using a relative path based on repo structure
    try:
        return pd.read_csv("../Dataset/Dataset.csv")
    except FileNotFoundError:
        # Fallback to the hardcoded path from the original script
        return pd.read_csv(r"D:\Data Science\Models\Heart Disease\Dataset.csv")

data = load_data()

st.sidebar.header("Navigation")
section = st.sidebar.radio("Go to", ["Data Overview", "Distributions", "Risk Factors Analysis"])

if section == "Data Overview":
    st.header("📊 Data Overview")
    st.write("A quick glance at the first few rows of the dataset:")
    st.dataframe(data.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset Info")
        buffer = io.StringIO()
        data.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)

    with col2:
        st.subheader("Statistical Summary")
        st.dataframe(data.describe(), use_container_width=True)

elif section == "Distributions":
    st.header("📈 Data Distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data['age'], bins=20, kde=True, color='#3498db', ax=ax)
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)

    with col2:
        st.subheader("Gender Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        gender_counts = data["gender"].value_counts()
        sns.barplot(x=gender_counts.index, y=gender_counts.values, palette="pastel", ax=ax)
        ax.set_xlabel("Gender")
        ax.set_ylabel("Count")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)
        
    st.subheader("Alcohol Consumption Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    alcohol_counts = data["alcohol_consumption"].value_counts()
    sns.barplot(y=alcohol_counts.index, x=alcohol_counts.values, palette="viridis", ax=ax)
    ax.set_xlabel("Count")
    ax.set_ylabel("Alcohol Consumption")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)

elif section == "Risk Factors Analysis":
    st.header("🔍 Risk Factors Analysis")
    
    st.subheader("Heart Attack Risk vs Age")
    plot = data.groupby("age")["heart_attack_risk"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(plot.index, plot.values, color='#e74c3c', marker='o', linestyle='-', markersize=4)
    ax.set_xlabel("Age")
    ax.set_ylabel("Mean Heart Attack Risk")
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Risk by Diabetes")
        plot = data.groupby("diabetes")["heart_attack_risk"].mean()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=plot.index, y=plot.values, palette="Set2", ax=ax)
        ax.set_xlabel("Diabetes")
        ax.set_ylabel("Mean Risk")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)

    with col2:
        st.subheader("Risk by Gender")
        plot = data.groupby("gender")["heart_attack_risk"].mean()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=plot.index, y=plot.values, palette="Set3", ax=ax)
        ax.set_xlabel("Gender")
        ax.set_ylabel("Mean Risk")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)
        
    st.subheader("Risk by Alcohol Consumption")
    plot_alcohol = data.groupby("alcohol_consumption")["heart_attack_risk"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(y=plot_alcohol.index, x=plot_alcohol.values, palette="magma", ax=ax)
    ax.set_xlabel("Mean Heart Attack Risk")
    ax.set_ylabel("Alcohol Consumption")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)
