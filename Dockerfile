FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY best_regression_model.joblib .
COPY best_classification_gear_type.joblib .
COPY best_classification_options.joblib .

EXPOSE 5000

CMD ["python", "app.py"]
