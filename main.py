
import pickle
import pandas as pd

def load_model(path="models/stacking_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def sample_input():
    return pd.DataFrame([{
        "age": 35,
        "income": 75000.0,
        "num_rooms": 3,
        "city": "Beta",
        "has_pool": 0,
        "year_built": 2005,
        "dist_center_km": 5.2
    }])

if __name__ == "__main__":
    model = load_model()
    df = sample_input()
    pred = model.predict(df)
    print(f"Predicted price: {pred[0]:.2f}")
