import warnings
import joblib
import pandas as pd
from flask import Flask, jsonify, request

warnings.filterwarnings("ignore")

app = Flask(__name__)

# 1. Load trained models and metadata
reg_model = joblib.load("best_regression_model.joblib")
clf_gear = joblib.load("best_classification_gear_type.joblib")
clf_options = joblib.load("best_classification_options.joblib")


def predict_gear_type(df_input):
  """Predict Gear_Type using the trained classification pipeline."""
  data = df_input.copy()
  if clf_gear.get("price_zero_is_missing", False) and "Price" in data.columns:
    data.loc[data["Price"] == 0, "Price"] = pd.NA
  return str(clf_gear["model"].predict(data[clf_gear["features"]])[0])


def predict_options(df_input):
  """Predict Options using the trained classification pipeline."""
  data = df_input.copy()
  if (
      clf_options.get("price_zero_is_missing", False)
      and "Price" in data.columns
  ):
    data.loc[data["Price"] == 0, "Price"] = pd.NA
  return str(clf_options["model"].predict(data[clf_options["features"]])[0])


def predict_price(df_input):
  """Predict Price using manual preprocessing, scaler, and MLPRegressor."""
  num_cols = reg_model["numeric_columns"]
  cat_cols = reg_model["categorical_columns"]
  enc_cols = reg_model["encoded_columns"]

  # Scale numeric columns
  num_scaled = reg_model["scaler"].transform(df_input[num_cols])
  df_num = pd.DataFrame(num_scaled, columns=num_cols, index=df_input.index)

  # One-hot encode categorical columns and match training columns
  df_cat = pd.get_dummies(df_input[cat_cols], columns=cat_cols)
  df_cat = df_cat.reindex(columns=enc_cols, fill_value=0)

  # Combine features and remove duplicate column names if any
  X_reg = pd.concat([df_num, df_cat], axis=1)
  X_reg = X_reg.loc[:, ~X_reg.columns.duplicated()]

  # Match exact column order expected by MLPRegressor
  if hasattr(reg_model["model"], "feature_names_in_"):
    X_reg = X_reg.reindex(
        columns=reg_model["model"].feature_names_in_, fill_value=0
    )

  pred_price = (
      float(reg_model["model"].predict(X_reg)[0]) * reg_model["target_scale"]
  )
  return round(pred_price, 2)


@app.route("/health", methods=["GET"])
def health():
  """Simple health check endpoint."""
  return jsonify({"status": "ok", "models_loaded": True})


@app.route("/predict", methods=["POST"])
def predict():
  """Receive car data as JSON and return predictions from all three models."""
  payload = request.get_json()

  if not payload:
    return jsonify({"error": "JSON body is required"}), 400

  # Convert JSON dictionary into a 1-row DataFrame
  df_input = pd.DataFrame([payload])

  try:
    result = {
        "predicted_price": predict_price(df_input),
        "predicted_gear_type": predict_gear_type(df_input),
        "predicted_options": predict_options(df_input),
    }
    return jsonify(result)
  except Exception as e:
    return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
  app.run(host="0.0.0.0", port=5000, debug=False)