import streamlit as st
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

st.title("Heart Disease Prediction App")

# --- Step 1: Load dataset (fixed CSV file) ---
df = pd.read_csv("HeartDiseaseTrain-Test.csv")  # apna dataset yahan rakho

# --- Step 2: Define categorical & numeric columns ---
cat_cols = ['sex','chest_pain_type','rest_ecg','thalassemia',
            'fasting_blood_sugar','exercise_induced_angina',
            'slope','vessels_colored_by_flourosopy']
num_cols = ['age','resting_blood_pressure','cholestoral',
            'Max_heart_rate','oldpeak']

# --- Step 3: Preprocessor + Pipeline ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ]
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# --- Step 4: Train/Test split + Fit pipeline ---
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
pipeline.fit(X_train, y_train)

# --- Step 5: Save pipeline ---
joblib.dump(pipeline, "heart_pipeline.pkl")

# --- Step 6: Patient input form ---
st.header("Enter Patient Data")

age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex", ["Male","Female"])
chest_pain_type = st.selectbox("Chest Pain Type", ["Typical angina","Atypical angina","Non-anginal pain","Asymptomatic"])
resting_bp = st.number_input("Resting BP", 80, 200, 120)
cholestoral = st.number_input("Cholestoral", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar", ["Lower than 120 mg/ml","Greater than 120 mg/ml"])
rest_ecg = st.selectbox("Rest ECG", ["Normal","ST-T wave abnormality","Left ventricular hypertrophy"])
max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes","No"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", ["Upsloping","Flat","Downsloping"])
vessels = st.selectbox("Vessels Colored", ["Zero","One","Two","Three","Four"])
thal = st.selectbox("Thalassemia", ["Normal","Fixed Defect","Reversable Defect"])

# --- Step 7: Convert inputs to DataFrame ---
patient_df = pd.DataFrame([{
    'age': age,
    'sex': sex,
    'chest_pain_type': chest_pain_type,
    'resting_blood_pressure': resting_bp,
    'cholestoral': cholestoral,
    'fasting_blood_sugar': fasting_bs,
    'rest_ecg': rest_ecg,
    'Max_heart_rate': max_hr,
    'exercise_induced_angina': exercise_angina,
    'oldpeak': oldpeak,
    'slope': slope,
    'vessels_colored_by_flourosopy': vessels,
    'thalassemia': thal
}])

# --- Step 8: Predict ---
if st.button("Predict"):
    pipeline = joblib.load("heart_pipeline.pkl")
    prediction = pipeline.predict(patient_df)[0]
    if prediction == 1:
        st.error("⚠️ Patient is likely to have Heart Disease")
    else:
        st.success("✅ Patient is NOT likely to have Heart Disease")
