# Car Price, Gear Type & Options Prediction API

This project deploys three machine learning models using a Flask REST API to predict a car's **Price**, **Gear Type**, and **Options** from vehicle features.

## Project Structure
- `app.py`: Flask API server loading the trained `.joblib` models and serving predictions via `/predict`.
- `04_Deployment_and_Testing.ipynb`: Notebook demonstrating API requests and comparing predicted vs. actual results.
- `01_EDA_and_Split.ipynb`, `02_Regression_Lab.ipynb`, `03_Classification (1).ipynb`: Data exploration, preprocessing, and model training notebooks.
- `best_regression_model.joblib`: Trained `MLPRegressor` model for price prediction.
- `best_classification_gear_type.joblib`: Trained `RandomForestClassifier` for gear type prediction.
- `best_classification_options.joblib`: Trained `RandomForestClassifier` for options prediction.
- `cleaned_cars.csv`, `train_cars.csv`, `test_cars.csv`: Datasets used across the pipeline.

## How to Run
1. Install dependencies:
   ```bash
   pip install flask pandas scikit-learn joblib requests
