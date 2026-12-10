import joblib

model = joblib.load("artifacts/model.pkl")
scaler = joblib.load("artifacts/scaler.pkl")

new_data = [[5.1, 3.5, 1.4, 0.2]]
scaled_data = scaler.transform(new_data)
prediction = model.predict(scaled_data)

print("Predicted Flower Class:", prediction[0])