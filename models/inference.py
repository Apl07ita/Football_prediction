import pandas as pd 
import numpy as np 
from utils.features import add_rolling_features , add_static_features, encoder
from utils.preprocessing import clean_matches , prepare_dataset
import joblib

def make_features(df,feature_columns=None):
    if feature_columns is not None:
        df = df[[ col for col in feature_columns if col in df.columns]]
    else:
        feature_cols = [col for col in df.columns if col not in ['Date']]
        df = df[feature_cols]

    df = add_rolling_features(df)
    df = df.dropna()
    
    leak_cols = ['AwayTeam','HomeTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR','Referee','Date','Time']
    df = df.drop(columns=[c for c in leak_cols if c in df.columns])
    return df  
    

def load_artifacts():
    model = joblib.load('models/model.pkl')
    le_home = joblib.load('models/le_home.pkl')
    le_away = joblib.load('models/le_away.pkl')
    return  model , le_home , le_away


def encode_teams(home_team,away_team,le_home,le_away):
    if home_team not in le_home.classes_:
        raise ValueError(f'Unknown home team: {home_team}.' f'Valid teams:{list(le_home.classes_)}')
    if away_team not in le_away.classes_:
        raise ValueError(f'Unknown home team: {away_team}.' f'Valid teams:{list(le_away.classes_)}')
    
    home_enc = le_home.transform([home_team])[0]
    away_enc = le_away.transform([away_team])[0]

    return  home_enc , away_enc

def prepare_inference_row(home_team,away_team,df_history, le_home, le_away):
    feature_columns = ['Date','Time','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR'
                       ,'Referee','HS','AS','HST','AST','HF','AF','HC','AC','HY','AY','HR','AR']
    df_history['Date'] = pd.to_datetime(df_history['Date'])
    df_history = df_history.sort_values('Date')
    
    home_enc , away_enc = encode_teams(home_team,away_team,le_home,le_away)
    new_row = pd.DataFrame({
        'date': [df_history['Date'].max() + pd.Timedelta(days=1)],
        'home_team': [home_team],
        'away_team': [away_team], 
        'home_goals': [None],
        'away_goals':[None],
        'results':[None]
    })

    df = pd.concat([df_history,new_row],ignore_index=True)
    df = make_features(df,feature_columns=feature_columns)
    print(df.head())
    
    return df

def predict_match(HomeTeam,AwayTeam):
    df_history = pd.read_csv('data/E0.csv')

    model , le_home , le_away =load_artifacts()

    x_inf = prepare_inference_row(HomeTeam,AwayTeam,df_history,le_home,le_away)

    proba = model.predict_proba(x_inf)[0]

    class_names = model.classes_
    proba_map = {class_names[i]:
                 float(proba[i]) for i in range(len(class_names))}
    pred_class = model.predict(x_inf)[0]

    
    return {
        'Predicted_result': pred_class,
        'Probabilities': proba_map
    }

if __name__ == '__main__':
    print(predict_match('Arsenal', 'Liverpool'))