"""
=============================================================
 SALARY PREDICTION SYSTEM - GRADIO WEB UI
=============================================================
Description: Interactive web interface for salary prediction.
             Run with: python salary_prediction_app.py
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
import gradio as gr
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================================================
# DATASET GENERATION (same as main pipeline)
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
# TRAINING FUNCTION (called once at startup)
# =============================================================

def train_and_save():
    """Train the best model and save it."""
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
        all_metrics.append(f"{name}: R2={r2:.4f}, RMSE=${rmse:,.2f}, MAE=${mae:,.2f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name

    joblib.dump({'model': best_model, 'preprocessor': preprocessor}, 'salary_model.joblib')
    return best_name, best_r2, all_metrics


# =============================================================
# PREDICTION FUNCTION
# =============================================================

def predict_salary(age, gender, education, job_title, experience, location, company_size):
    """Predict salary from Gradio inputs."""
    model_data = joblib.load('salary_model.joblib')
    model = model_data['model']
    preprocessor = model_data['preprocessor']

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

    return (
        f"${predicted:,.2f}",
        f"Predicted Salary Range: ${predicted * 0.9:,.2f} - ${predicted * 1.1:,.2f}",
        f"Confidence: {'High' if predicted > 50000 else 'Medium'}"
    )


# =============================================================
# GRADIO UI
# =============================================================

def create_ui(best_name, best_r2, metrics):
    """Create the Gradio interface."""

    summary_text = (f"**Best Model:** {best_name} (R² = {best_r2:.4f})\n\n"
                    f"**All Model Scores:**\n" + "\n".join([f"- {m}" for m in metrics]))

    with gr.Blocks(
        title="Salary Prediction System",
        theme=gr.themes.Soft(),
    ) as demo:

        gr.Markdown("# Salary Prediction System")
        gr.Markdown("Enter employee details to predict their salary using machine learning.")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Candidate Details")

                age = gr.Number(label="Age", value=28, minimum=18, maximum=70)
                gender = gr.Dropdown(['Male', 'Female', 'Other'], label="Gender", value="Male")
                education = gr.Dropdown(['High School', 'Bachelor', 'Master', 'PhD'], label="Education Level", value="Bachelor")
                job_title = gr.Dropdown([
                    'Software Engineer', 'Senior Software Engineer', 'Data Scientist',
                    'Product Manager', 'UX Designer', 'DevOps Engineer',
                    'Machine Learning Engineer', 'Business Analyst',
                    'QA Engineer', 'Technical Lead', 'Engineering Manager',
                    'Full Stack Developer', 'Frontend Developer', 'Backend Developer',
                    'Data Analyst', 'Cloud Architect'
                ], label="Job Title", value="Software Engineer")
                experience = gr.Slider(label="Years of Experience", minimum=0, maximum=25, value=4, step=0.5)
                location = gr.Dropdown(['New York', 'San Francisco', 'Austin', 'Seattle',
                                        'Chicago', 'Los Angeles', 'Boston', 'Remote', 'Denver', 'Atlanta'],
                                       label="Location", value="San Francisco")
                company_size = gr.Dropdown(['Startup', 'Small', 'Medium', 'Large', 'Enterprise'],
                                           label="Company Size", value="Medium")

                predict_btn = gr.Button("Predict Salary", variant="primary", size="lg")

            with gr.Column():
                gr.Markdown("### Prediction Results")

                predicted_salary = gr.Textbox(label="Predicted Salary", interactive=False)
                salary_range = gr.Textbox(label="Salary Range", interactive=False)
                confidence = gr.Textbox(label="Confidence Level", interactive=False)

                gr.Markdown("---")
                gr.Markdown("### Model Information")
                model_info = gr.Textbox(value=summary_text, label="Training Results", interactive=False, lines=8)

        predict_btn.click(
            fn=predict_salary,
            inputs=[age, gender, education, job_title, experience, location, company_size],
            outputs=[predicted_salary, salary_range, confidence],
        )

        # Sample predictions section
        gr.Markdown("---")
        gr.Markdown("### Example Predictions")

        examples = gr.Examples(
            examples=[
                [28, 'Male', 'Bachelor', 'Software Engineer', 4, 'San Francisco', 'Medium'],
                [35, 'Female', 'Master', 'Data Scientist', 8, 'New York', 'Large'],
                [42, 'Male', 'PhD', 'Machine Learning Engineer', 12, 'Seattle', 'Enterprise'],
                [24, 'Female', 'Bachelor', 'QA Engineer', 1, 'Austin', 'Startup'],
                [38, 'Male', 'Master', 'Engineering Manager', 10, 'Chicago', 'Large'],
            ],
            inputs=[age, gender, education, job_title, experience, location, company_size],
        )

    return demo


# =============================================================
# MAIN
# =============================================================

if __name__ == '__main__':
    print("Training model (this may take a moment)...")
    best_name, best_r2, metrics = train_and_save()
    print(f"Best model: {best_name} (R2 = {best_r2:.4f})")

    demo = create_ui(best_name, best_r2, metrics)
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
    
