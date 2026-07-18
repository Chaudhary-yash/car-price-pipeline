# Car Price Prediction Pipeline

A production-style machine learning pipeline that cleans messy car sales data and predicts vehicle prices using a `RandomForestRegressor`.

## Project Architecture

- **`data/`**: Contains raw and cleaned CSVs.
- **`src/cleaning_function.py`**: Modular functions for handling blanks, duplicates, currency, and text casing.
- **`src/pipeline.py`**: The main execution script that cleans, encodes, trains, and trains the model.
- **`predict.py`**: A script to test the model on new user inputs.
- **`models/`**: Contains the saved `.pkl` model.

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt
# Run the full cleaning & training pipeline
python -m src.pipeline
# Test the model with your own data
python predict.py
```
