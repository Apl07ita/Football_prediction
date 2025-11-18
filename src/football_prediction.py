import pandas as pd 
import numpy as np 
import xgboost as xgb
import matplotlib.pyplot as plt 

data = pd.read_csv('data/E0.csv', parse_dates=['Date'])
print(data.head())
print('Data shape', data.shape, 'Data_info',data.info(), 'Feature',data.columns)