import pandas as pd
import joblib
import os

def predict_car_price():
    # 1. Load the trained model and the encoding maps from your folders
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(PROJECT_ROOT, 'models', 'car_price_model.pkl')
    meta_path = os.path.join(PROJECT_ROOT, 'models', 'encoder_meta.pkl')

    model = joblib.load(model_path)
    encoding_maps = joblib.load(meta_path)

    # 2. Get the exact features your model expects
    expected_features = model.feature_names_in_

    # 3. Get user inputs
    print("\n--- Enter Car Details for Price Prediction ---")
    brand = input("Brand (e.g., toyota): ").strip().lower()
    model_name = input("Model (e.g., camry): ").strip().lower()
    year = int(input("Year (e.g., 2020): "))
    status = input("Status (e.g., used): ").strip().lower()
    mileage = float(input("Mileage: "))

    # 4. Create the raw DataFrame
    new_car_dict = {
        'Brand': [brand],
        'Model': [model_name],
        'Year': [year],
        'Status': [status],
        'Mileage': [mileage]
    }
    new_car_df = pd.DataFrame(new_car_dict)

    # 5. TRANSFORM the text columns using the saved encoding maps
    for col in new_car_df.columns:
        if col in encoding_maps:
            user_input_val = str(new_car_df[col].iloc[0])
            # Map text to number using the saved dictionary. If not found, default to -1
            new_car_df[col] = encoding_maps[col].get(user_input_val, -1)

    # 6. Reindex to align shapes perfectly
    new_car_df = new_car_df.reindex(columns=expected_features, fill_value=0)

    # 7. Run inference
    predicted_price = model.predict(new_car_df)

    print("\n--------------------------------------------------")
    print(f"Estimated Price for {year} {brand} {model_name}: ${predicted_price[0]:,.2f}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    predict_car_price()
