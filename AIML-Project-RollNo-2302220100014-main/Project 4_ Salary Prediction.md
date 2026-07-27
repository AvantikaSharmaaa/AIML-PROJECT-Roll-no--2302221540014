# Project 4: Salary Prediction

**Difficulty Level:** Intermediate  
**Model:** Linear Regression  
**Dataset:** Salary Prediction Dataset (Kaggle)  

## Problem Statement
An HR analytics team wants to estimate a fair salary for a candidate based on age, education level, job title, and years of experience.

## Business Objective
Predict salary from candidate attributes to support consistent, bias-aware compensation decisions during hiring.

## Why This Project Matters
Salary prediction combines numeric features (age, experience) with high-cardinality categorical features (job title), making feature engineering essential — exactly the kind of practical challenge you will face in real HR and workforce-analytics projects.

## Project Workflow
1. Data Collection & Loading
2. Data Cleaning
3. EDA (Exploratory Data Analysis)
4. Feature Engineering
5. Model Building
6. Evaluation

## Step-by-Step Execution

### 1. Data Collection
The dataset (`Salary_Data.csv`) was downloaded from Kaggle (Author: rkiattisak). It contains 6,704 rows and 6 columns: Age, Gender, Education Level, Job Title, Years of Experience, and Salary.

### 2. Data Cleaning
- **Missing Values:** Dropped rows with missing `Salary` or `Years of Experience`. Imputed missing `Age`, `Gender`, `Education Level`, and `Job Title` using median/mode.
- **Duplicates:** Removed 4,911 duplicate rows.
- **Standardization:** Standardized `Education Level` text (e.g., mapped "Bachelor's Degree" and "Bachelors" to "Bachelor's").
- **Rare Categories:** Grouped job titles appearing fewer than 10 times into an 'Other' category to reduce cardinality from 193 to 41.

### 3. EDA (Exploratory Data Analysis)
Six visualizations were created to understand the data:
1. Distribution of Salary
2. Average Salary by Education Level
3. Average Salary by Gender
4. Scatter plot of Years of Experience vs Salary (colored by Education)
5. Top 10 Highest-Paying Job Titles
6. Boxplot of Salary by Education Level

*(See the `Images/` folder for all visualizations)*

### 4. Feature Engineering
Two new features were engineered to improve model performance:
1. **`experience_level`**: Bucketed `Years of Experience` into three categories: 'Entry' (0-3 years), 'Mid' (3-7 years), and 'Senior' (7+ years).
2. **`age_experience_ratio`**: Calculated the ratio of `Years of Experience` to `Age`. This captures the nuance of a candidate's career progression speed relative to their age.

### 5. Model Building
The data was split into training and testing sets (80/20 split) with `random_state=42` to ensure fair comparison. Categorical features (`Gender`, `Education Level`, `Job Title`, `experience_level`) were one-hot encoded. 

Two models were trained:
1. **Baseline Model:** Linear Regression using only the original features (Age, Gender, Education, Experience, Job Title).
2. **Engineered Model:** Linear Regression including the original features plus the two engineered features (`experience_level` and `age_experience_ratio`).

### 6. Evaluation & Results

The evaluation metrics show a clear improvement when using the engineered features:

| Metric | Baseline Model | Engineered Model | Improvement |
|--------|----------------|------------------|-------------|
| **R² Score** | 0.8341 | 0.8529 | **+0.0188** |
| **MAE ($)** | $15,696.73 | $15,189.38 | **-$507.35** |
| **RMSE ($)** | $21,302.19 | $20,058.45 | **-$1,243.75** |

**Which feature helped the most?**
Isolating the impact of each feature revealed that **`age_experience_ratio`** was the most impactful single engineered feature, improving the R² score from 0.8341 to 0.8529. The `experience_level` bucket also provided a marginal improvement (R² = 0.8472).

## Visualizations

### R² Score Comparison
![R2 Comparison](https://private-us-east-1.manuscdn.com/sessionFile/SlXAlvra2b855M1Sqe3Q3F/sandbox/0nK0wQ0BPk3kSLLMfFR338-images_1784955188902_na1fn_L2hvbWUvdWJ1bnR1L3NhbGFyeV9wcmVkaWN0aW9uX3Byb2plY3QvSW1hZ2VzLzA3X3IyX2NvbXBhcmlzb24.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvU2xYQWx2cmEyYjg1NU0xU3FlM1EzRi9zYW5kYm94LzBuSzB3UTBCUGsza1NMTE1mRlIzMzgtaW1hZ2VzXzE3ODQ5NTUxODg5MDJfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzTmhiR0Z5ZVY5d2NtVmthV04wYVc5dVgzQnliMnBsWTNRdlNXMWhaMlZ6THpBM1gzSXlYMk52YlhCaGNtbHpiMjQucG5nIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzg2NzUyMDAwfX19XX0_&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEUCIQCH2QWLdP2~w7I4sbZK-aVcBLJQApFxPkqeRwRS~kESkgIgPg57jRGHeu0Jkx-VTcPoQbQtWAwi9~Xiz3hHtdrrDwg_)

### Predicted vs Actual Salary (Engineered Model)
![Predicted vs Actual](https://private-us-east-1.manuscdn.com/sessionFile/SlXAlvra2b855M1Sqe3Q3F/sandbox/0nK0wQ0BPk3kSLLMfFR338-images_1784955188902_na1fn_L2hvbWUvdWJ1bnR1L3NhbGFyeV9wcmVkaWN0aW9uX3Byb2plY3QvSW1hZ2VzLzA4X3ByZWRpY3RlZF92c19hY3R1YWw.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvU2xYQWx2cmEyYjg1NU0xU3FlM1EzRi9zYW5kYm94LzBuSzB3UTBCUGsza1NMTE1mRlIzMzgtaW1hZ2VzXzE3ODQ5NTUxODg5MDJfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzTmhiR0Z5ZVY5d2NtVmthV04wYVc5dVgzQnliMnBsWTNRdlNXMWhaMlZ6THpBNFgzQnlaV1JwWTNSbFpGOTJjMTloWTNSMVlXdy5wbmciLCJDb25kaXRpb24iOnsiRGF0ZUxlc3NUaGFuIjp7IkFXUzpFcG9jaFRpbWUiOjE3ODY3NTIwMDB9fX1dfQ__&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEYCIQDzYe69OnfEpx3OuaZTfLgv1~U3XvXRsjXB~SNTL9N9TAIhALd4uTvnW~hhx-miZxkeDbfGBWC4dEwZqW8M0b4grfj5)

### Salary Distribution
![Salary Distribution](https://private-us-east-1.manuscdn.com/sessionFile/SlXAlvra2b855M1Sqe3Q3F/sandbox/0nK0wQ0BPk3kSLLMfFR338-images_1784955188902_na1fn_L2hvbWUvdWJ1bnR1L3NhbGFyeV9wcmVkaWN0aW9uX3Byb2plY3QvSW1hZ2VzLzAxX3NhbGFyeV9kaXN0cmlidXRpb24.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvU2xYQWx2cmEyYjg1NU0xU3FlM1EzRi9zYW5kYm94LzBuSzB3UTBCUGsza1NMTE1mRlIzMzgtaW1hZ2VzXzE3ODQ5NTUxODg5MDJfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzTmhiR0Z5ZVY5d2NtVmthV04wYVc5dVgzQnliMnBsWTNRdlNXMWhaMlZ6THpBeFgzTmhiR0Z5ZVY5a2FYTjBjbWxpZFhScGIyNC5wbmciLCJDb25kaXRpb24iOnsiRGF0ZUxlc3NUaGFuIjp7IkFXUzpFcG9jaFRpbWUiOjE3ODY3NTIwMDB9fX1dfQ__&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEYCIQDAzD1~4Alc9RXQpXDqTWZBWt8c6LywKIDlYZkjsZ-sRgIhAL3sit2RkuLl1uffIlv29jHdOJWjOyq~KgJbE7i42eGS)

### Average Salary by Education Level
![Salary by Education](https://private-us-east-1.manuscdn.com/sessionFile/SlXAlvra2b855M1Sqe3Q3F/sandbox/0nK0wQ0BPk3kSLLMfFR338-images_1784955188902_na1fn_L2hvbWUvdWJ1bnR1L3NhbGFyeV9wcmVkaWN0aW9uX3Byb2plY3QvSW1hZ2VzLzAyX3NhbGFyeV9ieV9lZHVjYXRpb24.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvU2xYQWx2cmEyYjg1NU0xU3FlM1EzRi9zYW5kYm94LzBuSzB3UTBCUGsza1NMTE1mRlIzMzgtaW1hZ2VzXzE3ODQ5NTUxODg5MDJfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzTmhiR0Z5ZVY5d2NtVmthV04wYVc5dVgzQnliMnBsWTNRdlNXMWhaMlZ6THpBeVgzTmhiR0Z5ZVY5aWVWOWxaSFZqWVhScGIyNC5wbmciLCJDb25kaXRpb24iOnsiRGF0ZUxlc3NUaGFuIjp7IkFXUzpFcG9jaFRpbWUiOjE3ODY3NTIwMDB9fX1dfQ__&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEUCIQCUvkExoQKwYBnDY6jTWDPqcrtYxQFGYoB14kB7zlwGWwIgOxVd0GHXewosLvYtO2cf2e~eyxbz4GW9uw-~D81PzWQ_)

## Folder Structure
```text
AIML-Project-RollNo-XXXXX/
├── Dataset/
│   └── Salary_Data_Cleaned.csv
├── Images/
│   ├── 01_salary_distribution.png
│   ├── 02_salary_by_education.png
│   ├── 07_r2_comparison.png
│   └── ... (other plots)
├── project_salary_prediction.py
└── README.md
```

## Submission Checklist
- [x] Dataset downloaded and loaded successfully
- [x] All Data Cleaning Tasks completed
- [x] 6 EDA visualizations created
- [x] Feature engineering steps applied (experience_level, age_experience_ratio)
- [x] Linear Regression model trained successfully
- [x] Evaluation metrics calculated and compared
- [x] Additional requirement completed: Engineered features improved performance (R² increased by 0.0188)
- [x] README completed with required sections and screenshots
