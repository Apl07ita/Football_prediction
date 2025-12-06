import pandas as pd 
from utils.preprocessing import prepare_dataset
print('>>>> STARTING')
def compute_features(df, feature_columns=None):
    df['Date'] = pd.to_datetime(df['Date'],errors='coerce')
    df['daysofweek'] = df['Date'].dt.weekday 
    df['month'] = df['Date'].dt.month
    df['year'] = df['Date'].dt.year
    df['hour']  = df['Time'].str.replace(':.+','',regex=True).astype(int)
    df['home_last_played'] = df.groupby('HomeTeam')['Date'].diff().dt.days
    df['away_last_played'] = df.groupby('AwayTeam')['Date'].diff().dt.days
     
    df['home_last_played'] = df['home_last_played'].fillna(7)
    df['away_last_played'] = df['away_last_played'].fillna(7)
    print('>>>> PASSED')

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
    print('>>>>>> PASSED')
    feature_column = [
        'HomeTeam','AwayTeam','HS','AS','HST','AST','HF','AF','HC','AC','HY','AY','HR','AR',
        'daysofweek','month','year','hour','home_last_played',
        'away_last_played','home_avg_goals_scored','home_avg_goals_conceded',
        'home_form_points','away_avg_goals_scored', 'away_avg_goals_conceded',
        'away_form_points'
    ]
    
    df = df[feature_column].fillna(0)
    return df 


raw_data_path = ['data/E0.csv', 'data/E0 (1).csv','data/E0 (2).csv']
feature_columns = ['Date','Time','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR'
                       ,'Referee','HS','AS','HST','AST','HF','AF','HC','AC','HY','AY','HR','AR']
def generate_feature_dataset(raw_data_path,output_path='data/match_features.csv'):
   
    df = pd.concat([pd.read_csv(p) for p in  raw_data_path],ignore_index=True)
    df = compute_features(df)
    print('>>>>>. PASSED')
    df.to_csv(output_path,index=False)
    print(f'Feature dataset saved to {output_path}')


if __name__ == '__main__':
    generate_feature_dataset(raw_data_path)
