import pandas as pd 


def clean_matches(df:pd.DataFrame) -> pd.DataFrame:

    cols_to_use =  ['Date','Time','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR'
                       ,'Referee','HS','AS','HST','AST','HF','AF','HC','AC','HY','AY','HR','AR']
    
    df = df[cols_to_use]
    df.columns = df.columns.str.strip().str.replace(" ","_")
    if 'Date' in df.columns:
        df['Date'] =  pd.to_datetime(df['Date'],errors='coerce')
    essentials =  ['HomeTeam','AwayTeam']
    for col in essentials:
        if col not in df.columns:
            raise ValueError(f'Missing required columns "{col}')
    df = df.dropna(subset=['HomeTeam','AwayTeam'])
    if 'Date' in df.columns:
        df = df.sort_values('Date')
    
    if {'FTHG','FTAG'} <= set(df.columns):
        df['results'] = df.apply(lambda row: 1 if row['FTHG'] > row['FTAG']
                                  else 2 if row['FTAG'] > row['FTHG'] else 0, axis=1)

    return df 

def prepare_dataset(df:pd.DataFrame,rolling_window=5,feature_columns=None)-> pd.DataFrame:
    """ Full preprocessing pipeline with  feature selection
        Args: 
             df: Raw dataframe
             rolling windows for rolling features
             feature columns: list of columns to keep as features if none automatically selects safe features
        returns:
               df: Preprocessed dataframe ready for training/inference 
    """
    from utils.features import add_static_features, add_rolling_features , encoder 
    from sklearn.preprocessing import LabelEncoder

    df = clean_matches(df)
    df = add_static_features(df)
    df = add_rolling_features(df,rolling_window)
    df = encoder(df)

    
        
    

    if feature_columns is not None:
        df = df[[ col for col in feature_columns if col in df.columns] + ['results']]
    else:
        feature_cols = [col for col in df.columns if col not in ['results','Date']]
        df = df[feature_cols + ['results']]
    return df  
