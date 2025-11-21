import pandas as pd 
import numpy as np 
from xgboost import XGBClassifier
import matplotlib.pyplot as plt 
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV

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


from sklearn.preprocessing import LabelEncoder 

le =  LabelEncoder()
data['Hometeam_enc'] = le.fit_transform(data['HomeTeam'])
data['Awayteam_enc'] = le.fit_transform(data['AwayTeam']) 

data['GoalDiff'] = data['FTHG'] - data['FTAG']
data['isHomeWin'] = (data['GoalDiff'] > 0).astype(int)
data['isAwayWin'] = (data['GoalDiff']< 0).astype(int)
data['isDraw'] = (data['GoalDiff'] == 0).astype(int)
print(data['HomeTeam'].unique())

data['Target3'] = data['FTR'].map({'H': 0,'D': 1, 'A': 2})
data['TotalShots'] = data['HS'] +  data['AS']
data['TotalShotsonTarget']  = data['HST'] +  data['AST']
data['ShotDiff'] = data['HS'] - data['AS']
print(data['GoalDiff'])

df = data.copy()

home_df = pd.DataFrame({'team': df['HomeTeam'],
    'opponent': df['AwayTeam'],
    'date': df['Date'],
    'goals_for': df['FTHG'],
    'goals_against' : df['FTAG'],
    'is_home': 1}   
)

away_df = pd.DataFrame({'team': df['AwayTeam'],
     'opponent': df['HomeTeam'],
     'date': df['Date'],
     'goals_for': df['FTAG'],
     'goals_against': df['FTHG'],
     'is_home': 0
})

team_df = pd.concat([home_df, away_df], ignore_index=True)
team_df = team_df.sort_values('date')
print(team_df)

def match_result(row):
    if row['goals_for'] > row['goals_against']:
        return 2
    elif row['goals_for'] == row['goals_against']:
        return 1 
    else:
        return 0
    #Rolling features like form 
team_df['results'] = team_df.apply(match_result,axis=1)

team_df['rolling_win_rate_5'] = (team_df.groupby('team')['results']
                                 .transform(lambda x:(x==2).shift(1).rolling(5,closed='left').mean()))

team_df['rolling_draw_rate_5'] = (team_df.groupby('team')['results']
                                 .transform(lambda x:(x==1).shift(1).rolling(5,closed='left').mean()))

team_df['rolling_loss_rate_5'] = (team_df.groupby('team')['results']
                                 .transform(lambda x:(x==0).shift(1).rolling(5,closed='left').mean()))

team_df['rolling_goals_for_5'] =  (
    team_df.groupby('team')['goals_for'].shift(1).transform(lambda x:  x.rolling(5,closed='left').mean())
)

team_df['rolling_goals_against_5'] =  (
    team_df.groupby('team')['goals_against'].shift(1).transform(lambda x:  x.rolling(5,closed='left').mean())
)

final = df.merge(team_df.add_prefix('home_'),left_on=['HomeTeam','Date'],right_on=['home_team','home_date']).merge(
    team_df.add_prefix('away_'),left_on=['AwayTeam','Date'],
    right_on=['away_team','away_date']
)

final = final.sort_values('Date')
final.drop(columns=['Date','Time','FTR','isHomeWin','isAwayWin','isDraw','HomeTeam','AwayTeam',
                    'home_results','away_results','home_team','away_opponent','home_opponent','away_team'],inplace=True)
print(final.head(20))
final.drop(columns=['home_date','away_date'],inplace=True)
final.dropna(inplace=True)

#final['season'] = pd.get_dummies(final['season'],drop_first=True)

# Train_test_split
train_size = int(0.8 * len(final))
train_df = final.iloc[:train_size]
test_df = final.iloc[train_size:]

x_train = train_df.drop('Target3',axis=1)
y_train = train_df['Target3']


x_test = test_df.drop('Target3',axis=1)
y_test = test_df['Target3']

xgb_clf = XGBClassifier(
    objective='multi:softprob',
    num_class = 3,
    eval_metrics = 'mlogloss',
    tree_method = 'hist',
    use_label_encoder=False
)


param_dist = {
    'n_estimators':[100,200,300],
    'learning_rate':[0.01,0.05,0.1],
    'max_depth': [3,4,5,6],
    'min_child_weight' : [1,3,5,7],
    'subsamples' : [0.6,0.7,0.8],
    'colsample_bytree':[0.6,0.7,0.8],
    'gamma': [0,0.1,0.2,0.3],
    'reg_lambda':[1,1.5,2,3],
    'reg_alpha':[0,0.1,0.2,0.3]
}

random_search = RandomizedSearchCV(
    estimator= xgb_clf,
    param_distributions=param_dist,
    n_iter=50,
    scoring='neg_log_loss',
    cv =3,
    verbose=1,
    random_state=42
)
random_search.fit(x_train,y_train)


best_model = random_search.best_estimator_
best_model.fit(x_train,y_train)

y_pred = best_model.predict(x_test)
y_pred_proba = best_model.predict_proba(x_test)

print(classification_report(y_test,y_pred))
print(random_search.best_params_)

cols = pd.Series(final.columns)
print(cols.head(60))
print(final.iloc[:,46:])







