"""
=========================================================================
 PROJECT 4: SALARY PREDICTION
 Difficulty: Intermediate | Model: Linear Regression
 Dataset: Salary Prediction Dataset (Kaggle - rkiattisak)
=========================================================================
 Complete pipeline: Data Cleaning → EDA → Feature Engineering →
 Model Building → Evaluation → Visualization
=========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set consistent style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Directory for outputs
import os
os.makedirs('Images', exist_ok=True)
os.makedirs('Dataset', exist_ok=True)

# Random state for reproducibility (same for both models = fair comparison)
RANDOM_STATE = 42

print("=" * 70)
print("  PROJECT 4: SALARY PREDICTION — COMPLETE PIPELINE")
print("=" * 70)

# =====================================================================
# STEP 1: DATA COLLECTION & LOADING
# =====================================================================
print("\n[1/8] Loading dataset...")

# Load the Kaggle dataset
df = pd.read_csv('Salary_Data.csv', encoding='utf-8-sig')
print(f"  Original dataset shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")

# =====================================================================
# STEP 2: DATA CLEANING
# =====================================================================
print("\n[2/8] Data Cleaning...")

# --- 2a. Check for missing values ---
print("\n  --- Missing Values (before cleaning) ---")
print(df.isnull().sum())

# Drop rows with missing Salary or Years of Experience (critical fields)
df_clean = df.dropna(subset=['Salary', 'Years of Experience'])
print(f"\n  After dropping rows with missing Salary/Experience: {df_clean.shape}")

# Impute remaining missing values
df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
df_clean['Gender'] = df_clean['Gender'].fillna(df_clean['Gender'].mode()[0])
df_clean['Education Level'] = df_clean['Education Level'].fillna(df_clean['Education Level'].mode()[0])
df_clean['Job Title'] = df_clean['Job Title'].fillna(df_clean['Job Title'].mode()[0])
print(f"  After imputation: {df_clean.shape}")
print(f"  Remaining missing: {df_clean.isnull().sum().sum()}")

# --- 2b. Remove duplicate rows ---
dup_before = df_clean.shape[0]
df_clean = df_clean.drop_duplicates()
print(f"  Duplicates removed: {dup_before - df_clean.shape[0]}")
print(f"  Shape after removing duplicates: {df_clean.shape}")

# --- 2c. Standardize Education Level text ---
edu_mapping = {
    "Bachelor's": "Bachelor's",
    "Bachelor's Degree": "Bachelor's",
    "Masters": "Master's",
    "Master's": "Master's",
    "Master's Degree": "Master's",
    "PhD": "PhD",
    "phd": "PhD",
    "High School": "High School",
    "high school": "High School",
    "None": "High School",
}
df_clean['Education Level'] = df_clean['Education Level'].replace(edu_mapping)
print(f"\n  Standardized Education Levels: {sorted(df_clean['Education Level'].unique())}")

# --- 2d. Group rare job titles ---
THRESHOLD = 10  # job titles appearing fewer than 10 times → 'Other'
job_counts = df_clean['Job Title'].value_counts()
rare_jobs = job_counts[job_counts < THRESHOLD].index.tolist()
df_clean['Job Title'] = df_clean['Job Title'].apply(
    lambda x: 'Other' if x in rare_jobs else x
)
n_after_grouping = df_clean['Job Title'].nunique()
print(f"  Job titles before grouping: 193")
print(f"  Job titles after grouping (<{THRESHOLD} occurrences → 'Other'): {n_after_grouping}")

# Save cleaned dataset
df_clean.to_csv('Dataset/Salary_Data_Cleaned.csv', index=False)
print(f"\n  Cleaned dataset saved to Dataset/Salary_Data_Cleaned.csv")
print(f"  Final cleaned shape: {df_clean.shape}")

# =====================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
print("\n[3/8] Exploratory Data Analysis (4+ visualizations)...")

# --- Plot 1: Distribution of Salary ---
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(df_clean['Salary'], bins=50, kde=True, color='steelblue', ax=ax)
ax.set_title('Distribution of Employee Salary', fontsize=14, fontweight='bold')
ax.set_xlabel('Salary (USD)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.ticklabel_format(style='plain', axis='x')
plt.tight_layout()
plt.savefig('Images/01_salary_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/01_salary_distribution.png")

# --- Plot 2: Average Salary by Education Level ---
fig, ax = plt.subplots(figsize=(8, 5))
edu_salary = df_clean.groupby('Education Level')['Salary'].mean().sort_values()
colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
bars = edu_salary.plot(kind='bar', color=colors[:len(edu_salary)], ax=ax, edgecolor='black')
ax.set_title('Average Salary by Education Level', fontsize=14, fontweight='bold')
ax.set_xlabel('Education Level', fontsize=12)
ax.set_ylabel('Average Salary (USD)', fontsize=12)
ax.set_xticklabels(edu_salary.index, rotation=0)
# Add value labels
for i, (idx, val) in enumerate(edu_salary.items()):
    ax.text(i, val + 1000, f'${val:,.0f}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('Images/02_salary_by_education.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/02_salary_by_education.png")

# --- Plot 3: Average Salary by Gender ---
fig, ax = plt.subplots(figsize=(7, 5))
gender_salary = df_clean.groupby('Gender')['Salary'].mean()
bars = gender_salary.plot(kind='bar', color=['#4C72B0', '#C44E52', '#DDBB44'],
                           ax=ax, edgecolor='black', width=0.5)
ax.set_title('Average Salary by Gender', fontsize=14, fontweight='bold')
ax.set_xlabel('Gender', fontsize=12)
ax.set_ylabel('Average Salary (USD)', fontsize=12)
ax.set_xticklabels(gender_salary.index, rotation=0)
for i, val in enumerate(gender_salary):
    ax.text(i, val + 1000, f'${val:,.0f}', ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('Images/03_salary_by_gender.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/03_salary_by_gender.png")

# --- Plot 4: Scatter Plot - Years of Experience vs Salary ---
fig, ax = plt.subplots(figsize=(10, 6))
# Color by education level
edu_order = {'High School': 0, "Bachelor's": 1, "Master's": 2, 'PhD': 3}
df_clean_plot = df_clean.copy()
df_clean_plot['Edu_Numeric'] = df_clean_plot['Education Level'].map(edu_order).fillna(0)
scatter = ax.scatter(df_clean_plot['Years of Experience'], df_clean_plot['Salary'],
                     c=df_clean_plot['Edu_Numeric'], cmap='viridis', alpha=0.5, s=30, edgecolors='none')
cbar = plt.colorbar(scatter, ax=ax, label='Education Level (0=HS, 1=Bach, 2=Master, 3=PhD)')
ax.set_title('Years of Experience vs Salary (colored by Education Level)', fontsize=14, fontweight='bold')
ax.set_xlabel('Years of Experience', fontsize=12)
ax.set_ylabel('Salary (USD)', fontsize=12)
plt.tight_layout()
plt.savefig('Images/04_experience_vs_salary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/04_experience_vs_salary.png")

# --- Plot 5: Top 10 Highest-Paying Job Titles ---
fig, ax = plt.subplots(figsize=(10, 6))
top_jobs = df_clean.groupby('Job Title')['Salary'].mean().nlargest(10)
top_jobs.plot(kind='barh', color='#4C72B0', ax=ax, edgecolor='black')
ax.set_title('Top 10 Highest-Paying Job Titles (Average Salary)', fontsize=14, fontweight='bold')
ax.set_xlabel('Average Salary (USD)', fontsize=12)
ax.set_ylabel('Job Title', fontsize=12)
plt.tight_layout()
plt.savefig('Images/05_top_job_titles.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/05_top_job_titles.png")

# --- Plot 6: Box Plot - Salary by Education Level ---
fig, ax = plt.subplots(figsize=(10, 6))
edu_sorted = ['High School', "Bachelor's", "Master's", 'PhD']
edu_sorted = [e for e in edu_sorted if e in df_clean['Education Level'].values]
df_plot = df_clean[df_clean['Education Level'].isin(edu_sorted)]
sns.boxplot(x='Education Level', y='Salary', data=df_plot, order=edu_sorted,
            palette='Set2', ax=ax)
ax.set_title('Salary Distribution by Education Level', fontsize=14, fontweight='bold')
ax.set_xlabel('Education Level', fontsize=12)
ax.set_ylabel('Salary (USD)', fontsize=12)
plt.tight_layout()
plt.savefig('Images/06_salary_boxplot_education.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/06_salary_boxplot_education.png")

print("\n  Total EDA plots created: 6")

# =====================================================================
# STEP 4: FEATURE ENGINEERING
# =====================================================================
print("\n[4/8] Feature Engineering...")

# --- Engineered Feature 1: experience_level bucket ---
bins = [-1, 3, 7, 30]
labels = ['Entry', 'Mid', 'Senior']
df_clean['experience_level'] = pd.cut(df_clean['Years of Experience'], bins=bins, labels=labels)

print("  Feature 1: experience_level (Entry/Mid/Senior)")
print(f"  Distribution:\n{df_clean['experience_level'].value_counts()}")

# --- Engineered Feature 2: age_experience_ratio ---
df_clean['age_experience_ratio'] = df_clean['Years of Experience'] / (df_clean['Age'] + 1)
print("\n  Feature 2: age_experience_ratio")
print(f"  Stats: mean={df_clean['age_experience_ratio'].mean():.4f}, "
      f"std={df_clean['age_experience_ratio'].std():.4f}")

# =====================================================================
# STEP 5: PREPARE DATA FOR MODELING
# =====================================================================
print("\n[5/8] Preparing data for modeling...")

# Encode categorical features
df_model = df_clean.copy()

# One-hot encode: Gender, Education Level, experience_level
# For Job Title: already grouped to reduce cardinality, now one-hot encode

# Encode Gender
df_model['Gender_Encoded'] = df_model['Gender'].map({'Male': 0, 'Female': 1, 'Other': 2}).fillna(0)

# Encode Education Level
df_model['Education_Numeric'] = df_model['Education Level'].map(
    {'High School': 1, "Bachelor's": 2, "Master's": 3, 'PhD': 4}
).fillna(2)

# Encode experience_level
df_model['exp_level_encoded'] = df_model['experience_level'].map(
    {'Entry': 0, 'Mid': 1, 'Senior': 2}
).fillna(1)

# One-hot encode Job Title (after grouping)
job_dummies = pd.get_dummies(df_model['Job Title'], prefix='JobTitle', drop_first=True)
df_model = pd.concat([df_model, job_dummies], axis=1)

print(f"  Feature matrix after one-hot encoding: {df_model.shape}")

# =====================================================================
# STEP 6: MODEL BUILDING — BASELINE (without engineered features)
# =====================================================================
print("\n[6/8] Model Building: Baseline (without engineered features)...")

# Baseline features (original + standard encodings only)
baseline_features = [
    'Age', 'Gender_Encoded', 'Education_Numeric',
    'Years of Experience'
]
# Add one-hot encoded job titles
job_cols = [c for c in df_model.columns if c.startswith('JobTitle_')]
baseline_features += job_cols

X_baseline = df_model[baseline_features]
y = df_model['Salary']

# Split with fixed random_state for fair comparison
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_baseline, y, test_size=0.2, random_state=RANDOM_STATE
)

# Train baseline Linear Regression
lr_baseline = LinearRegression()
lr_baseline.fit(X_train_b, y_train_b)
y_pred_b = lr_baseline.predict(X_test_b)

# Baseline metrics
r2_b = r2_score(y_test_b, y_pred_b)
mae_b = mean_absolute_error(y_test_b, y_pred_b)
rmse_b = np.sqrt(mean_squared_error(y_test_b, y_pred_b))

print(f"  Baseline Model Metrics:")
print(f"    R²  = {r2_b:.4f}")
print(f"    MAE = ${mae_b:,.2f}")
print(f"    RMSE = ${rmse_b:,.2f}")

# =====================================================================
# STEP 7: MODEL BUILDING — ENGINEERED (with engineered features)
# =====================================================================
print("\n[7/8] Model Building: Feature-Engineered (with engineered features)...")

# Engineered features: add experience_level encoded + age_experience_ratio
engineered_features = [
    'Age', 'Gender_Encoded', 'Education_Numeric',
    'Years of Experience',
    'experience_level',  # already encoded as exp_level_encoded column
    'age_experience_ratio'
]
# Replace experience_level with its numeric encoding
engineered_features_final = [
    'Age', 'Gender_Encoded', 'Education_Numeric',
    'Years of Experience',
    'exp_level_encoded',
    'age_experience_ratio'
]
engineered_features_final += job_cols  # Add one-hot encoded job titles

X_engineered = df_model[engineered_features_final]
y = df_model['Salary']

# Split with SAME random_state for fair comparison
X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
    X_engineered, y, test_size=0.2, random_state=RANDOM_STATE
)

# Train engineered Linear Regression
lr_engineered = LinearRegression()
lr_engineered.fit(X_train_e, y_train_e)
y_pred_e = lr_engineered.predict(X_test_e)

# Engineered metrics
r2_e = r2_score(y_test_e, y_pred_e)
mae_e = mean_absolute_error(y_test_e, y_pred_e)
rmse_e = np.sqrt(mean_squared_error(y_test_e, y_pred_e))

print(f"  Engineered Model Metrics:")
print(f"    R²  = {r2_e:.4f}")
print(f"    MAE = ${mae_e:,.2f}")
print(f"    RMSE = ${rmse_e:,.2f}")

# --- Comparison ---
print("\n" + "=" * 70)
print("  METRICS COMPARISON: BASELINE vs ENGINEERED")
print("=" * 70)
print(f"  {'Metric':<15} {'Baseline':>15} {'Engineered':>15} {'Difference':>15}")
print(f"  {'-'*15} {'-'*15} {'-'*15} {'-'*15}")
print(f"  {'R²':<15} {r2_b:>15.4f} {r2_e:>15.4f} {r2_e - r2_b:>+15.4f}")
print(f"  {'MAE ($)':<15} {mae_b:>15,.2f} {mae_e:>15,.2f} {mae_b - mae_e:>+15,.2f}")
print(f"  {'RMSE ($)':<15} {rmse_b:>15,.2f} {rmse_e:>15,.2f} {rmse_b - rmse_e:>+15,.2f}")

# =====================================================================
# STEP 8: EVALUATION & VISUALIZATION
# =====================================================================
print("\n[8/8] Evaluation & Final Visualizations...")

# --- Plot 7: R² Comparison Bar Chart ---
fig, ax = plt.subplots(figsize=(8, 5))
models = ['Baseline\n(Original\nFeatures)', 'Engineered\n(+ experience_level\n+ age_exp_ratio)']
r2_values = [r2_b, r2_e]
colors = ['#C44E52', '#55A868']
bars = ax.bar(models, r2_values, color=colors, edgecolor='black', width=0.5)
ax.set_title('R² Score: Baseline vs Feature-Engineered Model', fontsize=14, fontweight='bold')
ax.set_ylabel('R² Score', fontsize=12)
ax.set_ylim(0, 1)
for bar, val in zip(bars, r2_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.4f}', ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('Images/07_r2_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/07_r2_comparison.png")

# --- Plot 8: Predicted vs Actual (Best Model) ---
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_test_e, y_pred_e, alpha=0.4, s=20, color='steelblue', edgecolors='none')
ax.plot([y_test_e.min(), y_test_e.max()], [y_test_e.min(), y_test_e.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_title(f'Predicted vs Actual Salary (Feature-Engineered Model)\nR² = {r2_e:.4f}',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Actual Salary (USD)', fontsize=12)
ax.set_ylabel('Predicted Salary (USD)', fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('Images/08_predicted_vs_actual.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/08_predicted_vs_actual.png")

# --- Plot 9: All Metrics Comparison ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# R2
axes[0].bar(['Baseline', 'Engineered'], [r2_b, r2_e], color=['#C44E52', '#55A868'], edgecolor='black')
axes[0].set_title('R² Score', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Score')
axes[0].set_ylim(0, 1)

# MAE
axes[1].bar(['Baseline', 'Engineered'], [mae_b, mae_e], color=['#C44E52', '#55A868'], edgecolor='black')
axes[1].set_title('MAE ($)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Error ($)')

# RMSE
axes[2].bar(['Baseline', 'Engineered'], [rmse_b, rmse_e], color=['#C44E52', '#55A868'], edgecolor='black')
axes[2].set_title('RMSE ($)', fontsize=13, fontweight='bold')
axes[2].set_ylabel('Error ($)')

plt.suptitle('Model Comparison: Baseline vs Feature-Engineered', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('Images/09_all_metrics_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/09_all_metrics_comparison.png")

# --- Plot 10: Residual Distribution ---
fig, ax = plt.subplots(figsize=(8, 5))
residuals = y_test_e - y_pred_e
sns.histplot(residuals, bins=50, kde=True, color='steelblue', ax=ax)
ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Residual')
ax.set_title('Residual Distribution (Engineered Model)', fontsize=14, fontweight='bold')
ax.set_xlabel('Residual (Actual - Predicted) ($)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig('Images/10_residual_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: Images/10_residual_distribution.png")

# --- Summary of which engineered feature helped most ---
print("\n" + "=" * 70)
print("  FEATURE ENGINEERING IMPACT ANALYSIS")
print("=" * 70)

# Test each feature individually to see contribution
# Model with only experience_level added
X_exp_level = df_model[['Age', 'Gender_Encoded', 'Education_Numeric',
                        'Years of Experience', 'exp_level_encoded'] + job_cols]
X_train_el, X_test_el, _, _ = train_test_split(X_exp_level, y, test_size=0.2, random_state=RANDOM_STATE)
lr_el = LinearRegression()
lr_el.fit(X_train_el, y_train_b)  # use same training split for fair comparison
# Note: train/test split uses same random state, but we need to re-split
X_train_el, X_test_el, y_train_el, y_test_el = train_test_split(
    X_exp_level, y, test_size=0.2, random_state=RANDOM_STATE
)
lr_el.fit(X_train_el, y_train_el)
r2_exp = r2_score(y_test_el, lr_el.predict(X_test_el))

# Model with only age_experience_ratio added
X_age_ratio = df_model[['Age', 'Gender_Encoded', 'Education_Numeric',
                        'Years of Experience', 'age_experience_ratio'] + job_cols]
X_train_ar, X_test_ar, y_train_ar, y_test_ar = train_test_split(
    X_age_ratio, y, test_size=0.2, random_state=RANDOM_STATE
)
lr_ar = LinearRegression()
lr_ar.fit(X_train_ar, y_train_ar)
r2_age = r2_score(y_test_ar, lr_ar.predict(X_test_ar))

print(f"  {'Feature Added':<40} {'R² Score':>10}")
print(f"  {'-'*40} {'-'*10}")
print(f"  {'Baseline (no engineered features)':<40} {r2_b:>10.4f}")
print(f"  {'+ experience_level only':<40} {r2_exp:>10.4f}")
print(f"  {'+ age_experience_ratio only':<40} {r2_age:>10.4f}")
print(f"  {'+ Both engineered features':<40} {r2_e:>10.4f}")

print(f"\n  R² Improvement (both features): {r2_e - r2_b:.4f}")
print(f"  MAE Improvement (both features): ${mae_b - mae_e:,.2f}")
print(f"  RMSE Improvement (both features): ${rmse_b - rmse_e:,.2f}")

# Identify the best single feature
if r2_exp - r2_b > r2_age - r2_b:
    best_feature = "experience_level (Entry/Mid/Senior bucket)"
    best_improvement = r2_exp - r2_b
else:
    best_feature = "age_experience_ratio"
    best_improvement = r2_age - r2_b

print(f"\n  >>> Best single engineered feature: {best_feature}")
print(f"      (R² improvement: +{best_improvement:.4f})")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "=" * 70)
print("  PIPELINE COMPLETE — PROJECT SUMMARY")
print("=" * 70)
print(f"""
  Dataset:        Salary_Data.csv (Kaggle - rkiattisak)
  Original rows:  6,704
  Cleaned rows:   {df_clean.shape[0]:,} (removed duplicates + missing values)

  ENGINEERED FEATURES:
  1. experience_level  — Bucket into Entry/Mid/Senior based on Years of Experience
  2. age_experience_ratio — Ratio of Years of Experience to Age

  MODEL: Linear Regression
  ┌─────────────┬──────────────┬──────────────┬──────────────┐
  │ Metric      │ Baseline     │ Engineered   │ Difference   │
  ├─────────────┼──────────────┼──────────────┼──────────────┤
  │ R²          │ {r2_b:>12.4f} │ {r2_e:>12.4f} │ {r2_e-r2_b:>+12.4f} │
  │ MAE ($)     │ {mae_b:>12,.2f} │ {mae_e:>12,.2f} │ {mae_b-mae_e:>+12,.2f} │
  │ RMSE ($)    │ {rmse_b:>12,.2f} │ {rmse_e:>12,.2f} │ {rmse_b-rmse_e:>+12,.2f} │
  └─────────────┴──────────────┴──────────────┴──────────────┘

  VISUALIZATIONS: 10 plots saved to Images/
  CLEANED DATA:   Dataset/Salary_Data_Cleaned.csv
""")

print("  All files generated successfully!")
