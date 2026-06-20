import pandas as pd
import joblib

# Load model
model = joblib.load("models/credit_scoring_model.pkl")

# Sample customer
customer = pd.DataFrame({
    "Age": [35],
    "Sex": [1],
    "Job": [2],
    "Housing": [1],
    "Saving accounts": [1],
    "Checking account": [1],
    "Credit amount": [5000],
    "Duration": [24],
    "Purpose": [2]
})

prediction = model.predict(customer)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("High Credit Risk")
else:
    print("Low Credit Risk")