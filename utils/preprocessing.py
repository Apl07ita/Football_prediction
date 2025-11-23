import pandas as pd 
from features import add_static_features, add_rolling_features


def clean_matches(df:pd.DataFrame) -> pd.DataFrame:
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