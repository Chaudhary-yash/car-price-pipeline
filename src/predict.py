import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import numpy as np
import os

def predict_car_price():
    # 1. Load the trained model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'car_price_model.pkl')
    model = joblib.load(model_path)

    # 2. Creates a list of expected features based on the model's training data
    expected_features = model.feature_names_in_

    # 3. Ask the user for a new car's details
    print("\n--- Enter Car Details for Price Prediction ---")
    brand = input("Brand (e.g., toyota): ").strip().lower()
    model_name = input("Model (e.g., camry): ").strip().lower()
    year = int(input("Year (e.g., 2020): "))
    status = input("Status (e.g., used): ").strip().lower()
    mileage = float(input("Mileage: "))

    # 4. Put the inputs into a  DataFrame
    new_car_dict = {
        'Brand': [brand],
        'Model': [model_name],
        'Year': [year],
        'Status': [status],
        'Mileage': [mileage]
    }
    new_car_df = pd.DataFrame(new_car_dict)

    # 5. Encode the text data
    le = LabelEncoder()
    for col in new_car_df.select_dtypes(include='str').columns:
        new_car_df[col] = le.fit_transform(new_car_df[col])

    # 6. Make sure the columns satisfies the model exactly
    new_car_df = new_car_df.reindex(columns=expected_features, fill_value=0)

    # 7. Predict
    predicted_price = model.predict(new_car_df)

    # 8. Print the result
    print("\n--------------------------------------------------")
    print(f"Estimated Price for {year} {brand} {model_name}: ${predicted_price[0]:,.2f}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    predict_car_price()
