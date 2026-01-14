import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

data= pd.read_csv('Student_Data_500_Cleaned.csv')
# =========================
# Function: Data Cleaning & Understanding
# =========================
# =========================
def understand(df):
    """
    Performs data inspection, cleaning, grade recalculation,
    duplicate removal, and column name correction for a student dataset.
    """

    st.header("🔎 Initial Data Info")
    st.write("Shape:", df.shape)
    st.write("Missing values per column:")
    st.write(df.isnull().sum())
    st.write("Data types:")
    st.write(df.dtypes)

    # =========================
    # Correct Column Names
    # =========================
    # Mapping wrong/misspelled column names to correct ones
    correct_cols = {
        "Mathemetics": "Mathematics",
        "Matematics": "Mathematics",
        "Scince": "Science",
        "Histry": "History",
        "Geogrphy": "Geography"
    }
    df.rename(columns=correct_cols, inplace=True)
    st.success("✅ Column names corrected if any typo was present.")

    # =========================
    # Handle Missing Values
    # =========================
    numeric_cols = ["Mathematics", "Science", "History", "Geography"]
    categorical_cols = ["Student_Name", "School_Name", "Grade"]

    # Fill numeric missing values with column mean
    for col in numeric_cols:
        if col in df.columns:
            df[col].fillna(df[col].mean(), inplace=True)

    # Fill categorical missing values with "Unknown"
    for col in categorical_cols:
        if col in df.columns:
            df[col].fillna("Unknown", inplace=True)

    # =========================
    # Remove duplicates
    # =========================
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        st.warning(f"⚠️ Found {duplicate_count} duplicate rows. Removing them...")
        df.drop_duplicates(inplace=True)
    else:
        st.info("✅ No duplicate rows found.")

    # =========================
    # Ensure numeric columns are correct type
    # =========================
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].mean(), inplace=True)

    # =========================
    # Recalculate Grade
    # =========================
    def calculate_grade(row):
        avg = sum([row[col] for col in numeric_cols]) / len(numeric_cols)
        if avg >= 90:
            return "A+"
        elif avg >= 80:
            return "A"
        elif avg >= 70:
            return "B+"
        elif avg >= 60:
            return "B"
        elif avg >= 50:
            return "C"
        else:
            return "D"

    df["Grade"] = df.apply(calculate_grade, axis=1)

    # =========================
    # Final Check
    # =========================
    st.header("✅ After Cleaning")
    st.write("Shape:", df.shape)
    st.write("Missing values per column:")
    st.write(df.isnull().sum())
    st.subheader("Sample Records")
    st.dataframe(df.head())

    if "Gender" not in df.columns: 
        df["Gender"] = [random.choice(["Male", "Female"]) for _ in range(len(df))]
        st.header("👫 Gender Distribution")
        gender_counts = df["Gender"].value_counts()
        st.bar_chart(gender_counts)
        st.write("Counts:", gender_counts)

    st.subheader("Data Types & Missing Values")
    info = pd.DataFrame({
        "Data Type": df.dtypes,
        "Missing Values": df.isnull().sum(),
        "Unique Values": df.nunique(),
        "First Value": df.iloc[0],
        "Last Value": df.iloc[-1]
    })
    st.write(info)

    st.subheader("Descriptive Statistics (Numeric)")
    st.write(df.describe().T)

    # Quick Stats for categorical
    st.subheader("Descriptive Statistics (Categorical)")
    st.write(df.describe(include="object").T)

    # Correlation (just values, no heatmap)
    st.subheader("Correlation (Numeric Only)")
    st.write(df.corr(numeric_only=True))

    return df
# =========================
# Streamlit App
# =========================
st.title("📊 Student Data Cleaning & Analysis")

# Load dataset
understand(data)