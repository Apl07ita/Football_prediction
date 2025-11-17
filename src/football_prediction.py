import pandas as pd 
import numpy as np 
import xgboost as xgb
import matplotlib.pyplot as plt 
import requests

league_id = 47
url = f'https://www.footmob.com/api/leagues?/id={league_id}'
data = requests.get(url).json
print(data)
