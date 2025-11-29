print('>>> train.py has loaded ')

import pandas as pd 
import joblib
from utils.preprocessing import clean_matches
from utils.features import add_rolling_features, add_static_features, encoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier 
from sklearn.metrics import classification_report
import os 

train_season_paths = ['data/E0 (1).csv','data/E0 (2).csv']
test_season_path = 'data/E0.csv'

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR,'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

def train(train_season_paths=train_season_paths,test_season_path=test_season_path,save_path= MODEL_PATH):

    df_train = pd.concat([pd.read_csv(p) for p in  train_season_paths],ignore_index=True)
    df_test = pd.read_csv(test_season_path)

    df_train = clean_matches(df_train)
    print(df_train.head())

    df_train = add_static_features(df_train)
    print(df_train.head())

    df_train = add_rolling_features(df_train)
    print(df_train.head())

    df_train =  encoder(df_train)
    print(df_train.columns)
    
    df_test = clean_matches(df_train)
    df_test = add_static_features(df_test)
    df_test = add_rolling_features(df_test)
    df_test= encoder(df_test)

    leak_cols = ['FTHG','FTAG','FTR','HTHG','HTAG','HTR','Referee','Date','Time']
    df_train = df_train.drop(columns=[c for c in leak_cols if c in df_test.columns])
    df_test = df_test.drop(columns=[c for c in leak_cols if c in df_test.columns])

    print(df_test.shape)

    N = len(df_train)
    train_size = int(0.8 * N)
    

    target_col = 'results'

    x = df_train.drop(columns=target_col)
    y =  df_train[target_col]

    print(x)

    x_train, x_val = x[:train_size], x[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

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
        eval_metric =  'mlogloss',
        scale_weight_pos = {0: 3.0, 1: 1.0, 2: 1.5},
        enable_categorical = True
    )

    model.fit(x_train,y_train)
    
    joblib.dump(model,save_path)
    print(f'model saved to {save_path}')
    
    return model, x_test , y_test , x_val , y_val


def evaluate_model(model,x_val, y_val):
      y_pred_val = model.predict(x_val)
      val_metrics = classification_report(y_val,y_pred_val) 
      return val_metrics 
      
def test(model,x_test,y_test):
      y_pred_test = model.predict(x_test)
      test_metrics = classification_report(y_test,y_pred_test)
      return test_metrics

model, x_test, y_test , x_val, y_val = train()
metrics = evaluate_model(model, x_val, y_val)
metrics_2 = test(model,x_test,y_test)


print('Validation_merics',metrics)
print('Test Metrics',metrics_2)

if __name__  == '__main__':
        train()

print('>>> END REACHED ')


