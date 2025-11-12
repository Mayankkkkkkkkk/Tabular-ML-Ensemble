
import streamlit as st
import pickle
import pandas as pd

@st.cache_resource
def load_model(path="models/stacking_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def user_input_ui():
    age = st.number_input("Age of owner", 18, 100, 35)
    income = st.number_input("Annual income", 1000, 500000, 75000)
    num_rooms = st.selectbox("Number of rooms", [1,2,3,4,5], index=2)
    city = st.selectbox("City area", ["Alpha","Beta","Gamma","Delta"], index=1)
    has_pool = st.selectbox("Has pool", [0,1], index=0)
    year_built = st.number_input("Year built", 1900, 2025, 2005)
    dist_center_km = st.number_input("Distance to city center (km)", 0.0, 200.0, 5.0)
    return pd.DataFrame([{
        "age": age,
        "income": float(income),
        "num_rooms": int(num_rooms),
        "city": city,
        "has_pool": int(has_pool),
        "year_built": int(year_built),
        "dist_center_km": float(dist_center_km)
    }])

def main():
    st.title("House Price Prediction — Demo")
    st.write("Enter property details to get a predicted price.")
    model = load_model()
    input_df = user_input_ui()
    if st.button("Predict"):
        pred = model.predict(input_df)[0]
        st.metric("Predicted price", f"{pred:,.0f}")

if __name__ == "__main__":
    main()
