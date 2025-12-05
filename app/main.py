from flask import Flask , request , jsonify, render_template_string
import joblib
import numpy as np 
import pandas as pd 


df = pd.read_csv('data/match_features.csv')

home_enc = joblib.load('models/le_home.pkl')
away_enc = joblib.load('models/le_away.pkl')
model = joblib.load('models/model.pkl')
HTML_form = """
<!DOCTYPE html>
<html>
    <body>
        <h2>Football match prediction</h2>
        <form action="/predict" method="POST">
            Home team Enc: <input type="number" name="home"><br><br>
            Away team Enc: <input type="number" name="away"><br><br>
            <input type="submit" value="Predict">
        </form>
    </body>
</html><!DOCTYPE html>
<html>
    <body>
        <h2>Football match prediction</h2>
        <form action="/predict" method="POST">
            <label>Home team:</label> <input type="text" name=" home_team" required><br><br>
           <label> Away team:</label> <input type="text" name="away_team" required><br><br>
            <button type="submit"> Predict</button>
        </form>

        {% if prediction %}
            <h2>Results</h2>
            <p><strong>Prediction</strong>{{ prediction }}</p>
            <h3>Probabilties</h3>
            <ul>
                <li>Home  win: {{ prob[1]}}</li>
                <li>Away win: {{prob[2]}}</li>
                <li>Draw: {{prob[0]}}</li>
            </ul>
            <a href="/"> Predict Another Match</a>

    </body>
</html>

"""

app = Flask(__name__)

app.route('/', methods = ['GET'])
def home():
    return render_template_string(HTML_form)

app.route('/predict', method=['POST'])
def predict():
    home_team = request.form.get('home_team')
    away_team = request.form.get('away_team')
    row = df[(df['HomeTeam']==home_team) & (df['AwayTeam']== away_team)]

    if row.empty:
        return 'No data available for this match'
    
    row =  row.iloc[0:1]

    row['HomeTeam'] = home_enc.transform([home_team])[0]
    row['AwayTeam'] = away_enc.transform([away_team])[0]

    pred = int(model.predict(row)[0])
    prob = model.predict_proba(row)[0]

    mapping = {1: 'Home Win', 2:'Away win', 0:'Draw'}

    pred_text = mapping[pred]


    return render_template_string(
        HTML_form,
        prediction = pred_text,
        probs=[round(float(p),3) for p in prob]
    )

