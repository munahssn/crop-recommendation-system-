# Crop Recommendation System
This project trains a machine learning model that recommends a crop from soil and weather values:

- Nitrogen (N)
- Phosphorous (P)
- Potassium (K)
- Temperature
- Humidity
- pH
- Rainfall

The model predicts the target column, `label`, which contains crop names such as `rice`, `maize`, and `coffee`.

## Setup
Install the required packages: pip install -r requirements.txt

Explore the Data: python explore_data.py

Train and Evaluate the Model: python train_model.py

Run the Dashboard: streamlit run app.py
