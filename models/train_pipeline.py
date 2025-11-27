print('>>> train.py has loaded ')

import pandas as pd 
import joblib
from utils.preprocessing import prepare_dataset
#from utils.features import add_rolling_features, add_static_features
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier 
import os 

train_season_paths = ['data/E0 (1).csv','data/E0 (2).csv']
test_season_path = 'data/E0.csv'

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR,'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

def train(train_season_paths=train_season_paths,test_season_path=test_season_path,save_path= MODEL_PATH):

    df_train = pd.concat([pd.read_csv(p) for p in  train_season_paths],ignore_index=True)
    df_test = pd.read_csv(test_season_path)

    feature_columns = ['Date','Time','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR'
                       ,'Referee','HS','AS','HST','AST','HF','AF','HC','AC','HY','AY','HR','AR']

    df_train = prepare_dataset(df_train,feature_columns=feature_columns)
    df_test = prepare_dataset(df_test,feature_columns=feature_columns)

    target_col = 'results'

    x_train = df_train.drop(columns=target_col)
    y_train =  df_train[target_col]

    x_test = df_test.drop(columns=target_col)
    y_test = df_test[target_col]

    model = XGBClassifier(
        n_estimators=400,
        max_depth = 4,
        learning_rate = 0.05,
        subsamples= 0.8,
        colsample_bytree =0.8,
        objective = 'multi:softprob',
        num_class = 3,
        eval_metric =  'mlogloss'
    )

    model.fit(x_train,y_train)
    
    joblib.dump(model,save_path)
    print(f'model saved to {save_path}')
    
    return model, x_test , y_test

if __name__  == '__main__':
        train()

print('>>> END REACHED ')
