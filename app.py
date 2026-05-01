from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import DATA_PATH, FEATURE_COLUMNS, MODEL_PATH, build_model


st.set_page_config(page_title="Crop Recommendation System", page_icon=":seedling:")


@st.cache_data
def load_crop_data() -> pd.DataFrame:
    """Load dataset once and reuse it while the app is running."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_or_train_model():
    """Load the saved model, or train it if this is the first app run."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    data = load_crop_data()
    features = data[FEATURE_COLUMNS]
    target = data["label"]

    model = build_model()
    model.fit(features, target)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def get_feature_limits(data: pd.DataFrame, feature: str) -> tuple[float, float, float]:
    """Return clean min, max, and average values for one feature."""
    minimum = float(data[feature].min())
    maximum = float(data[feature].max())
    average = float(data[feature].mean())
    return minimum, maximum, average


def build_input_form(data: pd.DataFrame) -> pd.DataFrame:
    """Collect crop condition values from the user."""
    soil_column, weather_column = st.columns(2)

    with soil_column:
        st.subheader("Soil nutrients")
        nitrogen = st.number_input("Nitrogen (N)", 0, 150, 50)
        phosphorus = st.number_input("Phosphorous (P)", 0, 150, 50)
        potassium = st.number_input("Potassium (K)", 0, 210, 50)
        ph_min, ph_max, ph_average = get_feature_limits(data, "ph")
        ph = st.slider("pH", ph_min, ph_max, ph_average)

    with weather_column:
        st.subheader("Weather")
        temp_min, temp_max, temp_average = get_feature_limits(data, "temperature")
        humidity_min, humidity_max, humidity_average = get_feature_limits(data, "humidity")
        rainfall_min, rainfall_max, rainfall_average = get_feature_limits(data, "rainfall")

        temperature = st.slider("Temperature", temp_min, temp_max, temp_average)
        humidity = st.slider("Humidity", humidity_min, humidity_max, humidity_average)
        rainfall = st.slider("Rainfall", rainfall_min, rainfall_max, rainfall_average)

    return pd.DataFrame(
        [
            {
                "N": nitrogen,
                "P": phosphorus,
                "K": potassium,
                "temperature": temperature,
                "humidity": humidity,
                "ph": ph,
                "rainfall": rainfall,
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def show_recommendation(model, input_data: pd.DataFrame) -> None:
    """Display the recommended crop and the model's top confidence scores."""
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    crop_names = model.classes_

    confidence_table = (
        pd.DataFrame({"Crop": crop_names, "Confidence": probabilities})
        .sort_values("Confidence", ascending=False)
        .head(5)
    )
    confidence_table["Confidence"] = confidence_table["Confidence"].map("{:.1%}".format)

    st.metric("Recommended crop", prediction.title())
    st.dataframe(confidence_table, hide_index=True, use_container_width=True)


def main() -> None:
    st.title("Crop Recommendation System")

    data = load_crop_data()
    model = load_or_train_model()
    input_data = build_input_form(data)

    show_recommendation(model, input_data)

    with st.expander("Dataset summary"):
        st.write(f"Rows: {data.shape[0]}")
        st.write(f"Crops: {data['label'].nunique()}")
        st.dataframe(data.describe(), use_container_width=True)


if __name__ == "__main__":
    main()
