# preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    drop_cols = [
        'Accident_Index', 'Location_Easting_OSGR', 'Location_Northing_OSGR',
        'LSOA_of_Accident_Location', 'Date', 'Junction_Detail',
        'Local_Authority_(District)', 'Local_Authority_(Highway)'
    ]
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=col, inplace=True)
    df.fillna(df.mode().iloc[0], inplace=True)
    return df

def feature_engineering(df):
    df['Time'] = df['Time'].astype(str)
    df['Hour'] = df['Time'].apply(lambda t: int(t.split(':')[0]) if ':' in t else 0)
    df.drop(columns=['Time'], inplace=True)
    df['Is_Weekend'] = df['Day_of_Week'].apply(lambda x: 1 if x in [6,7] else 0)
    df['Is_Day'] = df['Light_Conditions'].apply(lambda x: 1 if 'Daylight' in str(x) else 0)
    return df

def encode_data(df):
    cols_to_encode = ['Road_Type', 'Weather_Conditions', 'Light_Conditions',
                      'Urban_or_Rural_Area', 'Day_of_Week', 'Speed_limit']
    for col in cols_to_encode:
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col])
    return df

def save_processed(df, path="../data/processed/accident_processed.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved processed dataset to: {path}")
