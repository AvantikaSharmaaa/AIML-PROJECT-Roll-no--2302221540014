"""
=============================================================
 SALARY PREDICTION - HYPERPARAMETER TUNING & ANALYSIS
=============================================================
Description: Advanced features: hyperparameter tuning with
             GridSearchCV, feature importance analysis,
             and residual analysis for the salary prediction
             model.
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    residual_score
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================
# REUSABLE FUNCTIONS (imported from main pipeline)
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


def create_engineered_features(df):
    """Create engineered features."""
    df = df.copy()
    df['Experience_Ratio'] = df['Years of Experience'] / (df['Age'] + 1)
    edu_order = {'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
    df['Education_Numeric'] = df['Education Level'].map(edu_order).fillna(1)
    df['Age_Experience_Gap'] = df['Age'] - 22 - df['Years of Experience']
    return df


def build_preprocessor():
    """Build the ColumnTransformer preprocessor."""
    categorical_features = ['Gender', 'Education Level', 'Job Title', 'Location', 'Company Size']
    numerical_features = ['Age', 'Years of Experience', 'Experience_Ratio',
                          'Education_Numeric', 'Age_Experience_Gap']

    return ColumnTransformer(transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('scaler', StandardScaler())]), numerical_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_features),
    ])


# =============================================================
# HYPERPARAMETER TUNING
# =============================================================

def hyperparameter_tuning(X_train, y_train, model_name='Gradient Boosting'):
    """
    Perform GridSearchCV hyperparameter tuning.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features (preprocessed).
    y_train : np.ndarray
        Training targets.
    model_name : str
        Which model to tune.
    
    Returns
    -------
    tuple
        (best_params, best_cv_score, best_model)
    """
    if model_name == 'Random Forest':
        model = RandomForestRegressor(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        }
    elif model_name == 'Gradient Boosting':
        model = GradientBoostingRegressor(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.7, 0.8, 0.9],
        }
    else:
        model = LinearRegression()
        param_grid = {}

    if param_grid:
        grid_search = GridSearchCV(
            model, param_grid,
            cv=5, scoring='r2',
            n_jobs=-1, verbose=0
        )
        grid_search.fit(X_train, y_train)
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        best_model = grid_search.best_estimator_

        print(f"\n  Hyperparameter Tuning Results ({model_name}):")
        print(f"  Best Parameters: {best_params}")
        print(f"  Best CV R2 Score: {best_score:.4f}")

        return best_params, best_score, best_model
    else:
        print(f"\n  {model_name} has no hyperparameters to tune.")
        return {}, 0.0, model


# =============================================================
# FEATURE IMPORTANCE ANALYSIS
# =============================================================

def feature_importance_analysis(model, preprocessor, X_test, y_test):
    """
    Analyze and display feature importances.
    
    Parameters
    ----------
    model : fitted regressor
        Trained model with feature_importances_ attribute.
    preprocessor : ColumnTransformer
        Fitted preprocessor.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test targets.
    
    Returns
    -------
    pd.DataFrame
        Feature importance DataFrame.
    """
    if not hasattr(model, 'feature_importances_'):
        print("  Model does not support feature importance analysis.")
        return None

    # Get feature names after preprocessing
    try:
        feature_names = []
        # Numerical features
        num_cols = preprocessor.transformers_[0][2]
        feature_names.extend(num_cols)
        # Categorical features (after one-hot encoding)
        cat_cols = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(
            preprocessor.transformers_[1][2]
        )
        feature_names.extend(cat_cols)
    except Exception as e:
        print(f"  Could not extract feature names: {e}")
        feature_names = [f"feature_{i}" for i in range(model.n_features_in_)]

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices if i < len(feature_names)],
        'Importance': [importances[i] for i in indices if i < len(feature_names)],
    }).head(15)

    print("\n  Top 15 Feature Importances:")
    for _, row in importance_df.iterrows():
        print(f"    {row['Feature']:<40} {row['Importance']:.4f}")

    return importance_df


# =============================================================
# RESIDUAL ANALYSIS
# =============================================================

def residual_analysis(model, X_test, y_test):
    """
    Perform residual analysis to check model assumptions.
    
    Parameters
    ----------
    model : fitted regressor
        Trained model.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test targets.
    
    Returns
    -------
    dict
        Residual statistics.
    """
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    stats = {
        'Mean Residual': np.mean(residuals),
        'Std Residual': np.std(residuals),
        'Max Residual': np.max(residuals),
        'Min Residual': np.min(residuals),
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred),
    }

    print("\n  Residual Analysis:")
    for key, value in stats.items():
        if 'Residual' in key:
            print(f"    {key:<20}: ${value:>12,.2f}")
        else:
            print(f"    {key:<20}: {value:>12.4f}")

    return stats


# =============================================================
# VISUALIZATION GENERATION
# =============================================================

def generate_plots(model, preprocessor, X_test, y_test, importance_df, output_dir='.'):
    """Generate analysis plots."""
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Salary Prediction Model Analysis', fontsize=16, fontweight='bold')

    # 1. Actual vs Predicted
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.5, edgecolors='none', s=20)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual Salary')
    ax1.set_ylabel('Predicted Salary')
    ax1.set_title('Actual vs Predicted Salary')
    ax1.grid(True, alpha=0.3)

    # 2. Residuals vs Predicted
    ax2 = axes[0, 1]
    ax2.scatter(y_pred, residuals, alpha=0.5, edgecolors='none', s=20)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Salary')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residuals vs Predicted')
    ax2.grid(True, alpha=0.3)

    # 3. Feature Importance
    ax3 = axes[1, 0]
    if importance_df is not None and len(importance_df) > 0:
        top_features = importance_df.head(10).iloc[::-1]
        ax3.barh(top_features['Feature'], top_features['Importance'])
        ax3.set_xlabel('Importance')
        ax3.set_title('Top 10 Feature Importances')
        ax3.grid(True, alpha=0.3)

    # 4. Residual Distribution
    ax4 = axes[1, 1]
    ax4.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax4.axvline(x=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('Residual ($)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Residual Distribution')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = f'{output_dir}/salary_prediction_analysis.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Analysis plots saved to: {plot_path}")


# =============================================================
# MAIN EXECUTION
# =============================================================

def main():
    """Run advanced analysis pipeline."""
    print("=" * 65)
    print("  SALARY PREDICTION - ADVANCED ANALYSIS")
    print("=" * 65)

    # Generate data
    print("\n  [1/5] Generating dataset...")
    df = generate_synthetic_dataset(3000)
    df = create_engineered_features(df)
    print(f"  Dataset: {df.shape}")

    # Preprocess
    print("\n  [2/5] Preprocessing...")
    X = df.drop('Salary', axis=1)
    y = df['Salary']
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42
    )

    # Hyperparameter Tuning
    print("\n  [3/5] Hyperparameter Tuning...")
    for model_name in ['Random Forest', 'Gradient Boosting']:
        params, score, tuned_model = hyperparameter_tuning(X_train, y_train, model_name)

        # Evaluate tuned model
        y_pred = tuned_model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"    Test R2: {r2:.4f}, Test RMSE: ${rmse:,.2f}\n")

    # Train final model with best params
    print("\n  [4/5] Training final model (Gradient Boosting)...")
    final_model = GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    final_model.fit(X_train, y_train)

    y_pred = final_model.predict(X_test)
    print(f"    R2: {r2_score(y_test, y_pred):.4f}")
    print(f"    RMSE: ${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")
    print(f"    MAE: ${mean_absolute_error(y_test, y_pred):,.2f}")

    # Feature Importance
    print("\n  [5/5] Analyzing features...")
    importance_df = feature_importance_analysis(final_model, preprocessor, X_test, y_test)
    residual_stats = residual_analysis(final_model, X_test, y_test)

    # Generate plots
    generate_plots(final_model, preprocessor, X_test, y_test, importance_df)

    print("\n" + "=" * 65)
    print("  ADVANCED ANALYSIS COMPLETE!")
    print("=" * 65)


if __name__ == '__main__':
    main()
