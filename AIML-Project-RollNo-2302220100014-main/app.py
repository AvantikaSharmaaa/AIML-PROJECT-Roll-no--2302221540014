"""
=============================================================
 SALARY PREDICTION SYSTEM - STREAMLIT WEB UI
=============================================================
Description: Interactive web interface for salary prediction.
             Run with: streamlit run salary_prediction_streamlit_app.py
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Salary Prediction System", page_icon="💰", layout="wide")

# =============================================================
# DATASET GENERATION (same as original pipeline)
# =============================================================

def generate_synthetic_dataset(n_samples=3000, random_state=42):
    """Generate a synthetic employee salary dataset."""
    np.random.seed(random_state)

    age = np.random.randint(22, 66, size=n_samples)
    gender = np.random.choice(['Male', 'Female', 'Other'], size=n_samples, p=[0.5, 0.4, 0.1])
    education = np.random.choice(
        ['High School', 'Bachelor', 'Master', 'PhD'],
        size=n_samples, p=[0.1, 0.45, 0.35, 0.1]
    )
    job_titles = [
        'Software Engineer', 'Senior Software Engineer', 'Data Scientist',
        'Product Manager', 'UX Designer', 'DevOps Engineer',
        'Machine Learning Engineer', 'Business Analyst',
        'QA Engineer', 'Technical Lead', 'Engineering Manager',
        'Full Stack Developer', 'Frontend Developer', 'Backend Developer',
        'Data Analyst', 'Cloud Architect'
    ]
    job_title = np.random.choice(job_titles, size=n_samples)
    experience = np.random.uniform(0, 25, size=n_samples).round(1)
    locations = ['New York', 'San Francisco', 'Austin', 'Seattle',
                 'Chicago', 'Los Angeles', 'Boston', 'Remote', 'Denver', 'Atlanta']
    location = np.random.choice(locations, size=n_samples)
    company_size = np.random.choice(['Startup', 'Small', 'Medium', 'Large', 'Enterprise'], size=n_samples)

    title_mult = {
        'Software Engineer': 1.0, 'Senior Software Engineer': 1.3,
        'Data Scientist': 1.1, 'Product Manager': 1.15, 'UX Designer': 0.9,
        'DevOps Engineer': 1.1, 'Machine Learning Engineer': 1.35,
        'Business Analyst': 0.85, 'QA Engineer': 0.8, 'Technical Lead': 1.4,
        'Engineering Manager': 1.5, 'Full Stack Developer': 0.95,
        'Frontend Developer': 0.85, 'Backend Developer': 0.9,
        'Data Analyst': 0.8, 'Cloud Architect': 1.3,
    }
    edu_mult = {'High School': 0.75, 'Bachelor': 1.0, 'Master': 1.15, 'PhD': 1.25}
    loc_mult = {
        'San Francisco': 1.3, 'New York': 1.25, 'Seattle': 1.15, 'Boston': 1.15,
        'Los Angeles': 1.1, 'Austin': 1.05, 'Denver': 1.0, 'Chicago': 1.0,
        'Atlanta': 0.95, 'Remote': 0.9,
    }
    size_mult = {'Startup': 0.85, 'Small': 0.9, 'Medium': 1.0, 'Large': 1.15, 'Enterprise': 1.3}
    gender_mult = {'Male': 1.0, 'Female': 0.92, 'Other': 0.92}

    base_salary = 35000
    salaries = (
        base_salary
        * np.array([title_mult[j] for j in job_title])
        * np.array([edu_mult[e] for e in education])
        * np.array([loc_mult[l] for l in location])
        * np.array([size_mult[s] for s in company_size])
        * np.array([gender_mult[g] for g in gender])
        * (1 + experience * 0.04)
    )
    noise = np.random.normal(0, salaries * 0.05, size=n_samples)
    salaries = np.maximum(salaries + noise, 20000).round(2)

    df = pd.DataFrame({
        'Age': age, 'Gender': gender, 'Education Level': education,
        'Job Title': job_title, 'Years of Experience': experience,
        'Location': location, 'Company Size': company_size, 'Salary': salaries,
    })
    return df


# =============================================================
# TRAINING (cached so it only runs once per app session)
# =============================================================

@st.cache_resource(show_spinner="Training model...")
def train_and_save():
    """Train the best model and cache it for the session."""
    df = generate_synthetic_dataset(3000)
    df['Experience_Ratio'] = df['Years of Experience'] / (df['Age'] + 1)
    edu_order = {'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
    df['Education_Numeric'] = df['Education Level'].map(edu_order).fillna(1)
    df['Age_Experience_Gap'] = df['Age'] - 22 - df['Years of Experience']

    X = df.drop('Salary', axis=1)
    y = df['Salary']

    categorical_features = ['Gender', 'Education Level', 'Job Title', 'Location', 'Company Size']
    numerical_features = ['Age', 'Years of Experience', 'Experience_Ratio',
                           'Education_Numeric', 'Age_Experience_Gap']

    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                           ('scaler', StandardScaler())]), numerical_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                           ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_features),
    ])

    X_processed = preprocessor.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42),
    }

    best_model = None
    best_r2 = -1
    best_name = ""
    all_metrics = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        all_metrics.append({"Model": name, "R2": round(r2, 4), "RMSE": round(rmse, 2), "MAE": round(mae, 2)})

        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name

    joblib.dump({'model': best_model, 'preprocessor': preprocessor}, 'salary_model.joblib')
    return best_model, preprocessor, best_name, best_r2, all_metrics


# =============================================================
# PREDICTION
# =============================================================

def predict_salary(model, preprocessor, age, gender, education, job_title, experience, location, company_size):
    candidate = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Education Level': education,
        'Job Title': job_title,
        'Years of Experience': experience,
        'Location': location,
        'Company Size': company_size,
        'Experience_Ratio': experience / (age + 1),
        'Education_Numeric': {'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}.get(education, 1),
        'Age_Experience_Gap': age - 22 - experience,
    }])

    X_processed = preprocessor.transform(candidate)
    predicted = model.predict(X_processed)[0]
    return predicted


# =============================================================
# STREAMLIT UI
# =============================================================

st.title("💰 Salary Prediction System")
st.write("Enter employee details to predict their salary using machine learning.")

model, preprocessor, best_name, best_r2, all_metrics = train_and_save()

job_titles = [
    'Software Engineer', 'Senior Software Engineer', 'Data Scientist',
    'Product Manager', 'UX Designer', 'DevOps Engineer',
    'Machine Learning Engineer', 'Business Analyst',
    'QA Engineer', 'Technical Lead', 'Engineering Manager',
    'Full Stack Developer', 'Frontend Developer', 'Backend Developer',
    'Data Analyst', 'Cloud Architect'
]
locations = ['New York', 'San Francisco', 'Austin', 'Seattle',
             'Chicago', 'Los Angeles', 'Boston', 'Remote', 'Denver', 'Atlanta']

col1, col2 = st.columns(2)

with col1:
    st.subheader("Candidate Details")
    age = st.number_input("Age", min_value=18, max_value=70, value=28)
    gender = st.selectbox("Gender", ['Male', 'Female', 'Other'])
    education = st.selectbox("Education Level", ['High School', 'Bachelor', 'Master', 'PhD'], index=1)
    job_title = st.selectbox("Job Title", job_titles)
    experience = st.slider("Years of Experience", min_value=0.0, max_value=25.0, value=4.0, step=0.5)
    location = st.selectbox("Location", locations, index=1)
    company_size = st.selectbox("Company Size", ['Startup', 'Small', 'Medium', 'Large', 'Enterprise'], index=2)

    predict_clicked = st.button("Predict Salary", type="primary", use_container_width=True)

with col2:
    st.subheader("Prediction Results")

    if predict_clicked:
        predicted = predict_salary(model, preprocessor, age, gender, education,
                                    job_title, experience, location, company_size)
        st.metric("Predicted Salary", f"${predicted:,.2f}")
        st.info(f"Salary Range: ${predicted * 0.9:,.2f} - ${predicted * 1.1:,.2f}")
        st.success(f"Confidence: {'High' if predicted > 50000 else 'Medium'}")
    else:
        st.write("Fill in the details and click **Predict Salary**.")

    st.divider()
    st.subheader("Model Information")
    st.write(f"**Best Model:** {best_name} (R² = {best_r2:.4f})")
    st.dataframe(pd.DataFrame(all_metrics), hide_index=True, use_container_width=True)

st.divider()
st.subheader("Example Predictions")
examples = pd.DataFrame(
    [
        [28, 'Male', 'Bachelor', 'Software Engineer', 4, 'San Francisco', 'Medium'],
        [35, 'Female', 'Master', 'Data Scientist', 8, 'New York', 'Large'],
        [42, 'Male', 'PhD', 'Machine Learning Engineer', 12, 'Seattle', 'Enterprise'],
        [24, 'Female', 'Bachelor', 'QA Engineer', 1, 'Austin', 'Startup'],
        [38, 'Male', 'Master', 'Engineering Manager', 10, 'Chicago', 'Large'],
    ],
    columns=['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience', 'Location', 'Company Size']
)
st.dataframe(examples, hide_index=True, use_container_width=True)
