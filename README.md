# Crop Recommendation System

**Live demo:** https://munahssn.github.io/crop-recommendation-system-/
(runs fully in the browser with [stlite](https://github.com/whitphx/stlite), so the first load takes a little while)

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

The web version is `index.html`, which loads `app.py` with stlite. To try it locally, run `python -m http.server` and open http://localhost:8000.
