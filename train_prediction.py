
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("train_delays.csv")

X = data[["Previous Delay", "Weather", "Time", "Day"]]
y = data["Next Delay"]

preprocessor = ColumnTransformer([
    ("categorical",
     OneHotEncoder(handle_unknown="ignore"),
     ["Weather", "Time", "Day"])
], remainder="passthrough")

model = Pipeline([
    ("preprocessing", preprocessor),
    ("regression", LinearRegression())
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Evaluate model
print("MODEL EVALUATION")
print("----------------")
print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Train final model on all available data
model.fit(X, y)

# New prediction
new_data = pd.DataFrame({
    "Previous Delay": [15],
    "Weather": ["Fog"],
    "Time": ["Morning"],
    "Day": ["Wednesday"]
})

result = model.predict(new_data)

print("\nPREDICTION")
print("Predicted Next Delay:", round(result[0], 2), "minutes")
