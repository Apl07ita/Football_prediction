from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pandas as pd
import joblib
import uvicorn

app = FastAPI()

templates = Jinja2Templates(directory='Templates')

model = joblib.load('models/model.pkl')
home_encoder = joblib.load('models/le_home.pkl')
away_encoder = joblib.load('models/le_away.pkl')
df = pd.read_csv('data/match_features.csv')




@app.get('/', response_class=HTMLResponse)
def home(request:Request):
    teams = sorted(df['HomeTeam'].unique())
    return templates.TemplateResponse('Home.html',{'request': request, 'teams': teams})




@app.get('/predict')
def predict(request:Request,home_team:str, away_team:str):
    row = df[(df['HomeTeam'] == home_team) & (df['AwayTeam']== away_team)]

    if row.empty:
        return  HTMLResponse(f'<h1> No match found {home_team} vs {away_team}<h1>')
    
    row = row.copy()

    row['HomeTeam'] = home_encoder.transform(row['HomeTeam'])
    row['AwayTeam'] = away_encoder.transform(row['AwayTeam'])
    
    if 'results' in row.columns:
        row = row.drop(columns=['results'])

    pred = int(model.predict(row)[0])
    prob = model.predict_proba(row)[0]

    home_prob = round(prob[1] * 100 , 2)
    away_prob = round(prob[2] * 100 , 2)
    draw_prob = round(prob[0] * 100 , 2)

    mapping = {0:'Draw',1: 'Home Win', 2:'Away win'}

    

    return templates.TemplateResponse('results.html',
                                    {
            'request':request,
            'home': home_team,
            'away': away_team,
            'home_prob': home_prob,
            'draw_prob': draw_prob,
            'away_prob': away_prob,
            'prediction': mapping[pred]
        } ) 


