import pandas as pd
import numpy as np

def removes_empty(df):
    """This function removes empty rows from the DataFrame"""
    df = df.dropna(subset = ['Price'])
    return df

def removes_currency(df, col):
    """Strip currency symbols/commas and convert to numeric."""
    if col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.replace(r'[\$,]', '', regex=True)
            .str.strip()
            .replace({'': np.nan, 'nan': np.nan})
        )
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def currency_to_int(df, Price):
    df = removes_currency(df, Price)
    df[Price] = df[Price].dropna().astype(float).astype(int)
    return df

def lowering_str(df):
    """This function makes all string values in the DataFrame lowercase"""
    df = df.apply(lambda x:x.str.lower() if x.dtype == 'object' else x)
    return df

def removes_duplicate(df):
    """This function removes duplicate rows from the DataFrame"""
    return df.drop_duplicates()
