import pandas as pd
import numpy as np

df = pd.read_csv('Salary_Data.csv', encoding='utf-8-sig')
print('Shape:', df.shape)
print('\nColumns:', list(df.columns))
print('\nDtypes:')
print(df.dtypes)
print('\nMissing values:')
print(df.isnull().sum())
print('\nDuplicates:', df.duplicated().sum())
print('\nUnique Education Levels:', sorted(df['Education Level'].dropna().unique()))
print('\nUnique Job Titles:', sorted(df['Job Title'].dropna().unique()))
print('\nJob Title counts:')
print(df['Job Title'].value_counts())
print('\nSalary stats:')
print(df['Salary'].describe())
print('\nGender counts:')
print(df['Gender'].value_counts())
