import pandas as pd 
from sklearn.preprocessing import LabelEncoder
import joblib

def add_static_features(df:pd.DataFrame) -> pd.DataFrame:
     df['daysofweek'] = df['Date'].dt.weekday
     df['month'] = df['Date'].dt.month
     df['year'] = df['Date'].dt.year
     df['hour']  = df['Time'].str.replace(':.+','',regex=True).astype(int)
     df['home_last_played'] = df.groupby('HomeTeam')['Date'].diff().dt.days
     df['away_last_played'] = df.groupby('AwayTeam')['Date'].diff().dt.days
     
     df['home_last_played'] = df['home_last_played'].fillna(7)
     df['away_last_played'] = df['away_last_played'].fillna(7)

     return df

def add_rolling_features(df:pd.DataFrame,window=5) -> pd.DataFrame:
      df = df.copy()

      df['home_goals_scored'] = df['FTHG']
      df['home_goals_conceded'] = df['FTAG']
      df['home_points'] = df.apply(lambda r: 3 if r['FTHG']> r['FTAG']
                            else 1 if r['FTHG']==r['FTAG'] else 0, axis=1)
      home_roll = df.groupby('HomeTeam').rolling(5,on='Date').agg({
                  'home_goals_scored':'mean',
                  'home_goals_conceded':'mean',
                  'home_points':'mean'

      }).shift(1).reset_index()
      
      home_roll = home_roll.rename(columns={
            'home_goals_scored':'home_avg_goals_scored',
                  'home_goals_conceded':'home_avg_goals_conceded',
                  'home_points':'home_form_points'
      })

      df = df.merge(home_roll,on=['HomeTeam','Date'], how='left')



      df['away_goals_scored'] = df['FTAG']
      df['away_goals_conceded'] = df['FTHG']
      df['away_points'] = df.apply(lambda r: 3 if r['FTAG']> r['FTHG']
                            else 1 if r['FTAG']==r['FTHG'] else 0, axis=1)
      away_roll = df.groupby('AwayTeam').rolling(5,on='Date').agg({
                  'away_goals_scored':'mean',
                  'away_goals_conceded':'mean',
                  'away_points':'mean'

      }).shift(1).reset_index()

      away_roll = away_roll.rename(columns={
            'away_goals_scored':'away_avg_goals_scored',
                  'away_goals_conceded':'away_avg_goals_conceded',
                  'away_points':'away_form_points'
      })

      df = df.merge(away_roll,on=['AwayTeam','Date'],how='left')
      df= df.fillna(0)
      df = df.drop(columns=['home_goals_scored','home_goals_conceded','home_points','away_goals_scored',
                            'away_goals_conceded','away_points'])
      return df 
      
def encoder(df:pd.DataFrame)-> pd.DataFrame:
            le_home = LabelEncoder()
            le_away = LabelEncoder()
            df['HomeTeam_enc'] = le_home.fit_transform(df['HomeTeam'])
            df['AwayTeam_enc'] = le_away.fit_transform(df['AwayTeam'])
            
            joblib.dump(le_home, 'le_home.pkl')
            joblib.dump(le_away, 'le_away.pkl')
            return df



      
      
      
