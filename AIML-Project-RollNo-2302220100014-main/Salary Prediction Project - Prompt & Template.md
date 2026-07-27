# Salary Prediction Project - Prompt & Template

## Project Overview
This document provides the prompt template and full implementation guide for the "Project 4: Salary Prediction" machine learning assignment. The project focuses on using Linear Regression to predict salaries based on demographic and professional features, with a specific emphasis on feature engineering to improve model performance.

## The "Prompt" for AI Generation
If you are using this project to guide an AI coding assistant (like me, or other LLMs), here is the master prompt you can use to generate the entire project from scratch:

```text
Act as an expert Data Scientist. I need you to build an end-to-end Salary Prediction System in Python based on the following strict requirements.

Dataset: 
Use the "Salary Prediction Dataset" from Kaggle (rkiattisak). It contains columns: Age, Gender, Education Level, Job Title, Years of Experience, and Salary. (URL: https://www.kaggle.com/datasets/rkiattisak/salaly-prediction-for-beginer)

Task 1: Data Cleaning
- Drop rows with missing Salary or Years of Experience.
- Impute missing values for Age, Gender, Education Level, and Job Title.
- Remove duplicate rows.
- Standardize Education Level text (e.g., "Bachelor's" vs "Bachelor's Degree").
- Group rare job titles (appearing fewer than 10 times) into an 'Other' category to reduce cardinality.

Task 2: Exploratory Data Analysis (EDA)
- Create at least 4 visualizations:
  1. Distribution of Salary (Histogram)
  2. Average Salary by Education Level (Bar Chart)
  3. Average Salary by Gender (Bar Chart)
  4. Scatter-plot of Years of Experience vs Salary
  5. (Optional) Top 10 highest-paying job titles

Task 3: Feature Engineering (Crucial Step)
- Create an 'experience_level' bucket (Entry / Mid / Senior) based on Years of Experience.
- Create an 'age_experience_ratio' feature (Years of Experience / Age).
- One-hot encode Gender, Education Level, experience_level, and the cleaned Job Title.

Task 4: Model Building & Evaluation
- Split data into 80% training and 20% testing sets. Use random_state=42 for fair comparison.
- Train a Baseline Linear Regression model using only the original features.
- Train a second Linear Regression model including the two engineered features.
- Evaluate both models using R2, MAE, and RMSE.
- Clearly state which engineered feature(s) improved performance and by how much.

Task 5: Output Generation
- Save the cleaned dataset as a CSV.
- Save all EDA and evaluation plots to an 'Images' folder.
- Generate a comparison table of the metrics.
- Write a comprehensive README.md explaining the problem statement, business objective, and the impact of feature engineering.

Ensure the code is clean, modular, well-commented, and follows PEP 8 standards. Provide the complete Python code in a single script.
```

## Implementation Guide & Architecture

### 1. Data Cleaning Strategy
Raw data is rarely ready for machine learning models. We must:
- **Handle Missing Values:** Impute numerical values (e.g., median) and categorical values (e.g., mode).
- **Remove Duplicates:** Ensure data integrity.
- **Standardize Categories:** Ensure consistent labeling for education levels.
- **Group Rare Categories:** High-cardinality features like "Job Title" (which has 193 unique values) can cause overfitting. Grouping rare titles into an 'Other' category is a best practice.

### 2. Feature Engineering
Feature engineering is the process of creating new features from existing ones to improve model performance. For salary prediction, we implemented:
- **Experience Level Bucketing:** Converts continuous experience into meaningful categorical buckets (Entry, Mid, Senior).
- **Age-Experience Ratio:** A ratio that captures the speed of career progression relative to age.

### 3. Model Selection
We use **Linear Regression** as the baseline model. It is highly interpretable and serves as a strong foundation before moving to more complex models.

### 4. Evaluation Metrics
- **Mean Absolute Error (MAE):** The average absolute difference between predicted and actual salaries.
- **Root Mean Squared Error (RMSE):** Penalizes larger errors more heavily than MAE.
- **R-squared (R²):** Explains the proportion of variance in the target variable that is predictable from the independent variables.

## Requirements
To run this project, you will need the following Python libraries:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
