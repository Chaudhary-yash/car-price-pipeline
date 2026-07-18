import pandas as pd
import numpy as np
import joblib
import os
import sys

# This is used for importing the cleaning_function.py file
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cleaning_function import removes_empty, currency_to_int, lowering_str, removes_duplicate

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def main():
    print("Loading Raw Data...")
    # loading data into df (Make sure this path points to your raw CSV!)
    df = pd.read_csv('../data/cars.csv')
    print("...")
    print("Raw Data Loaded...")

    # ==========================================
    # STAGE 2: CLEANING (Calling your functions)
    # ==========================================
    print("Cleaning Data...")
    df = removes_empty(df)
    df = removes_duplicate(df)
    df = currency_to_int(df, 'Price')
    df = lowering_str(df)
    print("...")
    print("Data Cleaning Completed...")

    # ==========================================
    # STAGE 3: SPLITTING & ENCODING
    # ==========================================
    # Separate X and y
    Y = df['Price']
    X = df.drop(['Price', 'Dealer'], axis=1)

    # --- DETERMINISTIC MAPPING (Gemini's Method) ---
    print("Encoding text columns...")
    encoding_maps = {}

    for col in X.select_dtypes(include='str').columns:
        # 1. Get unique categories
        unique_vals = X[col].astype(str).unique()
        # 2. Create a cheat sheet dictionary { 'Toyota': 0, 'Ford': 1 }
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        # 3. Save the cheat sheet to our master dictionary
        encoding_maps[col] = mapping
        # 4. Replace the text in the column with the numbers from the cheat sheet
        X[col] = X[col].astype(str).map(mapping)

    # ==========================================
    # STAGE 4: MODELING & EVALUATION
    # ==========================================
    print("Creating Model...")
    # 80/20 Split
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    # Train Random Forest
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, Y_train)

    # Model Evaluation
    print("Evaluating Model...")
    predections = model.predict(X_test)
    MAE = mean_absolute_error(Y_test, predections)
    RMSE = root_mean_squared_error(Y_test, predections)
    R2 = r2_score(Y_test, predections)

    # printing the models output
    print(f"\nModel Metrics:")
    print(f"MAE: {MAE:.2f}")
    print(f"RMSE: {RMSE:.2f}")
    print(f"R2 Score: {R2:.4f}")

    # ==========================================
    # SAVING EVERYTHING
    # ==========================================
    print("Saving Model and Data...")

    # 1. Save cleaned CSV
    os.makedirs('../data/cleaned', exist_ok=True)
    df.to_csv('../data/cleaned/cleaned_cars.csv', index=False)

    # 2. Save the model weights
    os.makedirs('../models', exist_ok=True)
    joblib.dump(model, '../models/car_price_model.pkl')

    # 3. Save the encoding cheat sheets (The new way!)
    joblib.dump(encoding_maps, '../models/encoder_meta.pkl')

    print("Pipeline finished successfully...")


if __name__ == "__main__":
    main()
