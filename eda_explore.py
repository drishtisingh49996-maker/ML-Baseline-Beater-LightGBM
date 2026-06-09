import pandas as pd
import numpy as np

df = pd.read_csv('marketing_campaign.csv', sep='\t')

print('=== CLASS DISTRIBUTION ===')
vc = df['Response'].value_counts()
print(vc)
ratio = vc[0]/vc[1]
print(f'Class imbalance ratio: {ratio:.2f}:1')

print('\n=== CATEGORICAL COLUMNS ===')
print('Education unique:', df['Education'].unique())
print('Marital_Status unique:', df['Marital_Status'].unique())

print('\n=== NUMERIC STATS ===')
print(df.describe().to_string())

print('\n=== INCOME OUTLIERS ===')
print('Income max:', df['Income'].max())
print('Income 99th pctile:', df['Income'].quantile(0.99))
print('Year_Birth min:', df['Year_Birth'].min())
print('Year_Birth max:', df['Year_Birth'].max())

print('\n=== SPENDING COLUMNS ===')
spend_cols = ['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
print(df[spend_cols].sum())
print(df[spend_cols].describe().to_string())

print('\n=== CAMPAIGN ACCEPTANCE ===')
camp_cols = ['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3','AcceptedCmp4','AcceptedCmp5']
print(df[camp_cols].sum())

print('\n=== DT_CUSTOMER SAMPLE ===')
print(df['Dt_Customer'].head(5))
