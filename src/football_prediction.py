import pandas as pd 
import numpy as np 
import xgboost as xgb
import matplotlib.pyplot as plt 
import requests

league_id = 47
url = f'https://www.fotmob.com/api/leagues?/id={league_id}'
data = requests.get(url).json
print(data)

match_ids = []

for round_data in data['matches']['rounds']:
    for match in round_data['matches']:
        match_ids.append(match['id'])

len(match_ids),match_ids[:10]