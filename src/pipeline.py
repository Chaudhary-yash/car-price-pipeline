import pandas as pd
import numpy as np
import joblib
import os
import sys

# Get the project root (parent of src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#This is used for importing the cleaning_function.py file
sys.path.append(PROJECT_ROOT)
from src.cleaning_function import removes_empty, currency_to_int, lowering_str, removes_duplicate

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def main():
    print("Loading Raw Data...")
    #loading data into df
    df = pd.read_csv(os.path.join(PROJECT_ROOT, 'data', 'cars.csv'))
    print("...")
    print("Raw Data Loaded...")

    #Cleaning the data
    print("Cleaning Data...")
    df = removes_empty(df)
    df = removes_duplicate(df)
    df = currency_to_int(df, 'Price')
    df = lowering_str(df)
    print("...")
    print("Data Cleaning Completed...")

    #Droping columns
    Y = df['Price']
    X = df.drop(['Price', 'Dealer'], axis=1)

    # Deterministic dictionary mapping for categorical encoding
    # (avoids LabelEncoder instability by sorting classes explicitly)
    encoding_maps = {}
    for col in X.select_dtypes(include=['object', 'string']).columns:
        classes = sorted(X[col].astype(str).unique())
        encoding_maps[col] = {label: idx for idx, label in enumerate(classes)}
        X[col] = X[col].astype(str).map(encoding_maps[col])

    #Model Making
    print("Creating Model...")
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, Y_train)

    #Model Evaluation
    predections = model.predict(X_test)
    MAE = mean_absolute_error(Y_test, predections)
    RMSE = root_mean_squared_error(Y_test, predections)
    R2 = r2_score(Y_test, predections)

    #printing the models output
    print(f"\nModel Metrics:")
    print(f"MAE: {MAE:.2f}")
    print(f"RMSE: {RMSE:.2f}")
    print(f"R2 Score: {R2:.4f}")

    #saving the model into folders
    print("Saving Model...")
    #Save cleaned CSV
    os.makedirs(os.path.join(PROJECT_ROOT, 'data', 'cleaned'), exist_ok=True)
    df.to_csv(os.path.join(PROJECT_ROOT, 'data', 'cleaned', 'cleaned_cars.csv'), index=False)
    #Save model
    os.makedirs(os.path.join(PROJECT_ROOT, 'models'), exist_ok=True)
    joblib.dump(model, os.path.join(PROJECT_ROOT, 'models', 'car_price_model.pkl'))
    print("Model Saved...")
    # Save encoding maps (text -> number) so predict.py can transform user input
    joblib.dump(encoding_maps, os.path.join(PROJECT_ROOT, 'models', 'encoder_meta.pkl'))
    print("Pipeline finished successfully...")


if __name__ == "__main__":
    main()
