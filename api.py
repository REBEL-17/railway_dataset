
from flask import Flask, request, jsonify
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

app = Flask(__name__)

# Load dataset
data = pd.read_csv("train_delays.csv")

# Prepare training data
X = data[["Previous Delay", "Weather", "Time", "Day"]]
y = data["Next Delay"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("categorical",
     OneHotEncoder(handle_unknown="ignore"),
     ["Weather", "Time", "Day"])
], remainder="passthrough")

# Train model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regression", LinearRegression())
])

model.fit(X, y)

# Home route
@app.route("/")
def home():
    return "Railway Delay Prediction API is Running!"

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    try:
        details = request.get_json()

        # Prepare input data
        new_data = pd.DataFrame({
            "Previous Delay": [float(details["previous_delay"])],
            "Weather": [details["weather"]],
            "Time": [details["time"]],
            "Day": [details["day"]]
        })

        # Predict delay
        prediction = model.predict(new_data)[0]
        prediction = max(0, prediction)

        # Intelligent scheduling logic
        if prediction <= 5:
            priority = "NORMAL"
            suggestion = "Maintain normal train schedule."

        elif prediction <= 15:
            priority = "MEDIUM"
            suggestion = "Monitor train movement."

        else:
            priority = "HIGH"
            suggestion = (
                "Review train scheduling and "
                "platform availability."
            )

        # Return prediction and scheduling result
        return jsonify({
            "predicted_delay": round(float(prediction), 2),
            "priority": priority,
            "suggestion": suggestion,
            "status": "success"
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "failed"
        }), 400


# Run server
if __name__ == "__main__":
    app.run(debug=True)
