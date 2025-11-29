import pandas as pd 
import sys
import joblib

model_path = 'models/model.pkl'
home_encoder_path = 'models/le_home.pkl'
away_encoder_path = 'models/le_away.pkl'
features_path = 'data/match_features.csv'


try:
    model = joblib.load(model_path)
    home_enc = joblib.load(home_encoder_path)
    away_enc = joblib.load(away_encoder_path)
    df = pd.read_csv(features_path)
except  Exception as e:
    print('Failed to load model or data', e)
    sys.exit(1)

def predict_match(home_team: str, away_team: str):

    row = df[(df['HomeTeam']== home_team) & (df['AwayTeam']== away_team)]

    if row.empty:
        raise ValueError(f'Match {home_team} vs {away_team} not found in matches_features.csv')
    print('>>>>>PASSED')
    
    row = row.copy()

    try:
        row['HomeTeam'] = home_enc.transform(row['HomeTeam'])
        row['AwayTeam'] = away_enc.transform(row['AwayTeam'])
    except Exception:
        raise ValueError('Team name not recognized by encoders . Check spelling')
    print('>>>>>>PASSED')


    
    if 'results'  in row.columns:
        row = row.drop(columns=['results'])

    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]

    return pred , proba 


if __name__ == '__main__':
    pred, probs = predict_match('Man United', 'Arsenal')
print(pred , probs)
   



   