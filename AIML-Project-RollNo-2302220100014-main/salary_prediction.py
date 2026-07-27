"""
=============================================================
 SALARY PREDICTION SYSTEM - END-TO-END MACHINE LEARNING
=============================================================
Description: Complete ML pipeline for predicting employee
             salaries based on demographic & professional
             features using multiple regression models.
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score
)

# =============================================================
# SECTION 1: SYNTHETIC DATASET GENERATION
# =============================================================

def generate_synthetic_dataset(n_samples=2000, random_state=42):
    """
    Generates a realistic synthetic employee salary dataset.
    
    Parameters
    ----------
    n_samples : int
        Number of employee records to generate.
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with features: Age, Gender, Education Level,
        Job Title, Years of Experience, Location, Company Size
        and target: Salary.
    """
    np.random.seed(random_state)

    # --- Age (22 to 65) ---
    age = np.random.randint(22, 66, size=n_samples)

    # --- Gender ---
    gender = np.random.choice(['Male', 'Female', 'Other'], size=n_samples, p=[0.5, 0.4, 0.1])

    # --- Education Level ---
    education = np.random.choice(
        ['High School', 'Bachelor', 'Master', 'PhD'],
        size=n_samples,
        p=[0.1, 0.45, 0.35, 0.1]
    )

    # --- Job Title ---
    job_titles = [
        'Software Engineer', 'Senior Software Engineer', 'Data Scientist',
        'Product Manager', 'UX Designer', 'DevOps Engineer',
        'Machine Learning Engineer', 'Business Analyst',
        'QA Engineer', 'Technical Lead', 'Engineering Manager',
        'Full Stack Developer', 'Frontend Developer', 'Backend Developer',
        'Data Analyst', 'Cloud Architect'
    ]
    job_title = np.random.choice(job_titles, size=n_samples)

    # --- Years of Experience ---
    experience = np.random.uniform(0, 25, size=n_samples).round(1)

    # --- Location ---
    locations = ['New York', 'San Francisco', 'Austin', 'Seattle',
                 'Chicago', 'Los Angeles', 'Boston', 'Remote', 'Denver', 'Atlanta']
    location = np.random.choice(locations, size=n_samples)

    # --- Company Size ---
    company_size = np.random.choice(['Startup', 'Small', 'Medium', 'Large', 'Enterprise'], size=n_samples)

    # --- Base Salary Calculation (realistic formula) ---
    base_salary = 35000

    # Job title multiplier
    title_mult = {
        'Software Engineer': 1.0,
        'Senior Software Engineer': 1.3,
        'Data Scientist': 1.1,
        'Product Manager': 1.15,
        'UX Designer': 0.9,
        'DevOps Engineer': 1.1,
        'Machine Learning Engineer': 1.35,
        'Business Analyst': 0.85,
        'QA Engineer': 0.8,
        'Technical Lead': 1.4,
        'Engineering Manager': 1.5,
        'Full Stack Developer': 0.95,
        'Frontend Developer': 0.85,
        'Backend Developer': 0.9,
        'Data Analyst': 0.8,
        'Cloud Architect': 1.3,
    }

    # Education multiplier
    edu_mult = {
        'High School': 0.75,
        'Bachelor': 1.0,
        'Master': 1.15,
        'PhD': 1.25,
    }

    # Location multiplier (cost of living adjustment)
    loc_mult = {
        'San Francisco': 1.3,
        'New York': 1.25,
        'Seattle': 1.15,
        'Boston': 1.15,
        'Los Angeles': 1.1,
        'Austin': 1.05,
        'Denver': 1.0,
        'Chicago': 1.0,
        'Atlanta': 0.95,
        'Remote': 0.9,
    }

    # Company size multiplier
    size_mult = {
        'Startup': 0.85,
        'Small': 0.9,
        'Medium': 1.0,
        'Large': 1.15,
        'Enterprise': 1.3,
    }

    # Gender factor (to simulate real-world bias for educational purposes)
    gender_mult = {'Male': 1.0, 'Female': 0.92, 'Other': 0.92}

    # Calculate salary
    salaries = (
        base_salary
        * np.array([title_mult[j] for j in job_title])
        * np.array([edu_mult[e] for e in education])
        * np.array([loc_mult[l] for l in location])
        * np.array([size_mult[s] for s in company_size])
        * np.array([gender_mult[g] for g in gender])
        * (1 + experience * 0.04)  # 4% increase per year of experience
    )

    # Add realistic noise
    noise = np.random.normal(0, salaries * 0.05, size=n_samples)
    salaries = np.maximum(salaries + noise, 20000).round(2)  # Floor at $20k

    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Education Level': education,
        'Job Title': job_title,
        'Years of Experience': experience,
        'Location': location,
        'Company Size': company_size,
        'Salary': salaries,
    })

    # Inject some missing values (realistic ~3%)
    missing_indices = np.random.choice(df.index, size=int(n_samples * 0.03), replace=False)
    for col in ['Gender', 'Education Level', 'Location']:
        idx = np.random.choice(missing_indices, size=int(len(missing_indices) * 0.5), replace=False)
        df.loc[idx, col] = np.nan

    return df


# =============================================================
# SECTION 2: DATA PREPROCESSING
# =============================================================

def preprocess_data(df, is_training=True, preprocessor=None):
    """
    Preprocess the dataset: handle missing values, encode
    categorical variables, and scale numerical features.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw input data.
    is_training : bool
        Whether this is training data (to fit the preprocessor).
    preprocessor : ColumnTransformer or None
        Fitted preprocessor for inference.
    
    Returns
    -------
    X_processed : np.ndarray or pd.DataFrame
        Processed feature matrix.
    preprocessor : ColumnTransformer
        Fitted ColumnTransformer.
    y : pd.Series
        Target variable (only returned if is_training).
    """
    X = df.drop('Salary', axis=1)
    y = df['Salary'] if is_training else None

    # Define feature types
    categorical_features = ['Gender', 'Education Level', 'Job Title', 'Location', 'Company Size']
    numerical_features = ['Age', 'Years of Experience']

    # Build pipeline for preprocessing
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    preprocessor_obj = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features),
    ])

    if is_training:
        X_processed = preprocessor_obj.fit_transform(X)
    else:
        X_processed = preprocessor_obj.transform(X)

    return X_processed, preprocessor_obj, y


# =============================================================
# SECTION 3: FEATURE ENGINEERING
# =============================================================

def create_engineered_features(df):
    """
    Create new features that may improve model performance.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data with raw features.
    
    Returns
    -------
    df : pd.DataFrame
        DataFrame with additional engineered features.
    """
    df = df.copy()

    # Experience-to-Age ratio
    df['Experience_Ratio'] = df['Years of Experience'] / (df['Age'] + 1)

    # Education numeric encoding
    edu_order = {'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
    df['Education_Numeric'] = df['Education Level'].map(edu_order).fillna(1)

    # Career Stage (based on experience)
    df['Career_Stage'] = pd.cut(
        df['Years of Experience'],
        bins=[-1, 2, 5, 10, 15, 26],
        labels=['Junior', 'Mid', 'Senior', 'Lead', 'Executive']
    )

    # Age Experience Gap
    df['Age_Experience_Gap'] = df['Age'] - 22 - df['Years of Experience']

    return df


# =============================================================
# SECTION 4: MODEL TRAINING & EVALUATION
# =============================================================

def evaluate_model(model, X_test, y_test, model_name=""):
    """
    Evaluate a trained model using standard regression metrics.
    
    Parameters
    ----------
    model : fitted regressor
        Trained model.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test targets.
    model_name : str
        Name of the model for display.
    
    Returns
    -------
    dict
        Dictionary of evaluation metrics.
    """
    y_pred = model.predict(X_test)

    metrics = {
        'Model': model_name,
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred),
        'Explained_Variance': explained_variance_score(y_test, y_pred),
    }
    return metrics


def train_models(X_train, y_train, X_test, y_test):
    """
    Train multiple regression models and compare performance.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training targets.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test targets.
    
    Returns
    -------
    dict
        Dictionary mapping model names to (model, metrics).
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        ),
    }

    results = {}

    print("\n" + "=" * 65)
    print("  MODEL TRAINING & EVALUATION")
    print("=" * 65)

    for name, model in models.items():
        print(f"\n  Training: {name}...")
        model.fit(X_train, y_train)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

        # Evaluate
        metrics = evaluate_model(model, X_test, y_test, name)
        metrics['CV_R2_Mean'] = cv_scores.mean()
        metrics['CV_R2_Std'] = cv_scores.std()

        results[name] = (model, metrics)

        print(f"    R2 Score      : {metrics['R2']:.4f}")
        print(f"    RMSE          : ${metrics['RMSE']:,.2f}")
        print(f"    MAE           : ${metrics['MAE']:,.2f}")
        print(f"    CV R2 (5-fold): {metrics['CV_R2_Mean']:.4f} (+/- {metrics['CV_R2_Std']:.4f})")

    return results


def get_best_model(results):
    """
    Select the best model based on R2 score.
    
    Parameters
    ----------
    results : dict
        Model results dictionary.
    
    Returns
    -------
    tuple
        (model_name, model, metrics) of the best model.
    """
    best_name = max(results, key=lambda k: results[k][1]['R2'])
    return best_name, results[best_name][0], results[best_name][1]


# =============================================================
# SECTION 5: PREDICTION FUNCTION
# =============================================================

def predict_salary(input_data, model, preprocessor):
    """
    Predict salary for a new candidate.
    
    Parameters
    ----------
    input_data : dict
        Dictionary with candidate details:
        - Age (int)
        - Gender (str)
        - Education Level (str)
        - Job Title (str)
        - Years of Experience (float)
        - Location (str)
        - Company Size (str)
    model : fitted regressor
        Trained model.
    preprocessor : ColumnTransformer
        Fitted preprocessor.
    
    Returns
    -------
    float
        Predicted salary.
    """
    df_new = pd.DataFrame([input_data])

    # Apply feature engineering
    df_new = create_engineered_features(df_new)

    # Preprocess
    X_new = preprocessor.transform(df_new)

    # Predict
    predicted_salary = model.predict(X_new)[0]
    return predicted_salary


# =============================================================
# SECTION 6: MODEL SERIALIZATION
# =============================================================

def save_model(model, preprocessor, filepath='salary_model.joblib'):
    """
    Save the trained model and preprocessor to a file.
    """
    artifact = {
        'model': model,
        'preprocessor': preprocessor,
    }
    joblib.dump(artifact, filepath)
    print(f"\n  Model & preprocessor saved to: {filepath}")


def load_model(filepath='salary_model.joblib'):
    """
    Load a saved model and preprocessor.
    """
    artifact = joblib.load(filepath)
    return artifact['model'], artifact['preprocessor']


# =============================================================
# SECTION 7: MAIN EXECUTION PIPELINE
# =============================================================

def main():
    """
    Main execution function that runs the complete pipeline.
    """
    print("=" * 65)
    print("  SALARY PREDICTION SYSTEM - ML PIPELINE")
    print("=" * 65)

    # --- Step 1: Generate Dataset ---
    print("\n  [1/6] Generating synthetic dataset...")
    df = generate_synthetic_dataset(n_samples=3000, random_state=42)
    print(f"  Dataset shape: {df.shape}")
    print(f"  Salary range: ${df['Salary'].min():,.2f} - ${df['Salary'].max():,.2f}")
    print(f"  Salary mean: ${df['Salary'].mean():,.2f}")
    print(f"\n  Sample data:")
    print(df.head(10).to_string(index=False))

    # Save raw dataset
    df.to_csv('employee_salary_data.csv', index=False)
    print(f"\n  Dataset saved to: employee_salary_data.csv")

    # --- Step 2: Feature Engineering ---
    print("\n  [2/6] Performing feature engineering...")
    df_engineered = create_engineered_features(df)
    print(f"  Features after engineering: {df_engineered.shape[1]}")

    # --- Step 3: Preprocessing ---
    print("\n  [3/6] Preprocessing data...")
    # Re-include engineered features
    X_engineered = df_engineered.drop('Salary', axis=1)
    y = df_engineered['Salary']

    # For the preprocessor, use the engineered columns
    categorical_features = ['Gender', 'Education Level', 'Job Title', 'Location', 'Company Size', 'Career_Stage']
    numerical_features = ['Age', 'Years of Experience', 'Experience_Ratio',
                          'Education_Numeric', 'Age_Experience_Gap']

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features),
    ])

    X_processed = preprocessor.fit_transform(X_engineered)
    print(f"  Processed feature matrix shape: {X_processed.shape}")

    # --- Step 4: Train/Test Split ---
    print("\n  [4/6] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42
    )
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")

    # --- Step 5: Train & Evaluate Models ---
    print("\n  [5/6] Training and evaluating models...")
    results = train_models(X_train, y_train, X_test, y_test)

    # --- Step 6: Select Best Model ---
    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    best_name, best_model, best_metrics = get_best_model(results)
    print(f"\n  Best Model: {best_name}")
    print(f"  R2 Score  : {best_metrics['R2']:.4f}")
    print(f"  RMSE      : ${best_metrics['RMSE']:,.2f}")
    print(f"  MAE       : ${best_metrics['MAE']:,.2f}")

    # Print comparison table
    print("\n\n  Model Comparison:")
    print(f"  {'Model':<25} {'R2':>8} {'RMSE':>12} {'MAE':>12} {'CV R2':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*12} {'-'*12} {'-'*10}")
    for name, (model, metrics) in results.items():
        print(f"  {name:<25} {metrics['R2']:>8.4f} ${metrics['RMSE']:>10,.2f} ${metrics['MAE']:>10,.2f} {metrics['CV_R2_Mean']:>8.4f}")

    # --- Step 7: Save Model ---
    print("\n  [6/6] Saving best model...")
    save_model(best_model, preprocessor, 'salary_model.joblib')

    # --- Step 8: Test Prediction ---
    print("\n  " + "=" * 65)
    print("  PREDICTION TEST")
    print("=" * 65)

    sample_candidates = [
        {
            'Age': 28, 'Gender': 'Male', 'Education Level': 'Bachelor',
            'Job Title': 'Software Engineer', 'Years of Experience': 4.5,
            'Location': 'San Francisco', 'Company Size': 'Medium'
        },
        {
            'Age': 35, 'Gender': 'Female', 'Education Level': 'Master',
            'Job Title': 'Data Scientist', 'Years of Experience': 8.0,
            'Location': 'New York', 'Company Size': 'Large'
        },
        {
            'Age': 42, 'Gender': 'Male', 'Education Level': 'PhD',
            'Job Title': 'Machine Learning Engineer', 'Years of Experience': 12.0,
            'Location': 'Seattle', 'Company Size': 'Enterprise'
        },
    ]

    for i, candidate in enumerate(sample_candidates, 1):
        predicted = predict_salary(candidate, best_model, preprocessor)
        print(f"\n  Candidate {i}:")
        print(f"    {candidate['Job Title']}, {candidate['Education Level']}, "
              f"{candidate['Years of Experience']} yrs exp")
        print(f"    Location: {candidate['Location']}, "
              f"Company: {candidate['Company Size']}")
        print(f"    Predicted Salary: ${predicted:,.2f}")

    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE!")
    print("=" * 65)
    print("\n  To predict a new salary, use:")
    print("    candidate = {'Age': 30, 'Gender': 'Male', ...}")
    print("    salary = predict_salary(candidate, model, preprocessor)")
    print()


if __name__ == '__main__':
    main()
