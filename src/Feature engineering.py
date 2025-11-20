import pandas as pd 
import numpy as np 
import xgboost as xgb
import matplotlib.pyplot as plt 

df1 = pd.read_csv('data/E0.csv')

df2 = pd.read_csv('data/E0 (1).csv')
print(df2.head())

for col in df1.columns:
    if col not in df2.columns:
        df2[col] = pd.NA

for col in df2.columns:
    if col not in df1.columns:
        df1[col] = pd.NA

df2 = df2[df1.columns]


combined_df = pd.concat([df1,df2], ignore_index=True)
combined_df['Date'] = pd.to_datetime(combined_df['Date'],dayfirst=True)
combined_df = combined_df.sort_values('Date').reset_index(drop=True)
#print('df1',df1)
#print('df2',df2)
df_columns = pd.Series(combined_df.columns) 
#print(df_columns.values.head(40))

cols_to_use = ['Date','Time','HomeTeam','AwayTeam','FTHG',
               'FTAG','FTR','HTHG','HTAG','HTR','HS','AS','HST','AST','HF',
               'AF','HC','AC','HY','AY','HR','AR'
]

data = combined_df[cols_to_use]
#print(data.info())

data['hour'] = data['Time'].str.replace(':.+','',regex=True).astype(int)
data['day'] = data['Date'].dt.dayofweek
data['month'] = data['Date'].dt.month
data['year'] = data['Date'].dt.year
data['weekdays']= data['Date'].dt.weekday
data['season'] = data['Date'].dt.year.astype(str) + '/' + (data['Date'].dt.year + 1).astype(str)
print(data.head(10))


