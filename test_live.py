
import os
import requests
import pandas as pd
from dotenv import load_dotenv
from datetime import datetime

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# AUTOMATIC WEATHER DETECTION FUNCTION
def get_live_weather(station_name):

    if not station_name:
        raise ValueError("Station name is unavailable")

    # Find station coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": station_name,
            "count": 1,
            "language": "en",
            "format": "json"
        },
        timeout=20
    )

    geo_response.raise_for_status()

    locations = geo_response.json().get("results", [])

    if not locations:
        raise ValueError("Weather location not found")

    latitude = locations[0]["latitude"]
    longitude = locations[0]["longitude"]

    # Fetch current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "weather_code"
        },
        timeout=20
    )

    weather_response.raise_for_status()

    code = weather_response.json()["current"]["weather_code"]

    # Convert weather code
    if code in [45, 48]:
        return "Fog"

    elif code in list(range(51, 68)) + list(range(80, 83)) + [95, 96, 99]:
        return "Rain"

    else:
        return "Clear"


# LOAD API KEY
load_dotenv()

API_KEY = os.getenv("RAILRADAR_API_KEY")

if not API_KEY:
    print("API key not found in .env")
    raise SystemExit


# GET TRAIN NUMBER
train_number = input("Enter train number: ")

# RAILRADAR LIVE API
url = f"https://api.railradar.in/v1/trains/{train_number}/live"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}


try:

    # FETCH LIVE TRAIN DATA
    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("success") or "data" not in result:
        print("Unable to get live train data:", result)
        raise SystemExit

    live_data = result["data"]

    # EXTRACT LIVE DELAY
    live_delay = live_data.get("delayMinutes")

    if live_delay is None:
        print("Live delay information is unavailable.")
        raise SystemExit

    print("\nLIVE TRAIN INFORMATION")
    print("----------------------")

    print("Train:", live_data.get("trainName", train_number))
    print("Status:", live_data.get("status"))
    print("Current Delay:", live_delay, "minutes")

    next_halt = live_data.get("nextHalt", {})

    print(
        "Next Station:",
        next_halt.get("stationName", "Unavailable")
    )

    # AUTOMATIC WEATHER DETECTION
    current_location = live_data.get("currentLocation", {})

    station_name = current_location.get("stationName")

    if not station_name:
        station_name = next_halt.get("stationName")

    weather = get_live_weather(station_name)

    print("Weather Location:", station_name)
    print("Automatically Detected Weather:", weather)

    # GET CURRENT DAY AND TIME
    now = datetime.now()

    day = now.strftime("%A")

    hour = now.hour

    if 5 <= hour < 12:
        time = "Morning"

    elif 12 <= hour < 17:
        time = "Afternoon"

    elif 17 <= hour < 21:
        time = "Evening"

    else:
        time = "Night"

    # LOAD DATASET
    data = pd.read_csv("train_delays.csv")

    X = data[
        ["Previous Delay", "Weather", "Time", "Day"]
    ]

    y = data["Next Delay"]

    # BUILD MACHINE LEARNING MODEL
    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["Weather", "Time", "Day"]
        )
    ], remainder="passthrough")

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("regression", LinearRegression())
    ])

    model.fit(X, y)

    # SEND LIVE DATA TO ML MODEL
    new_data = pd.DataFrame({
        "Previous Delay": [float(live_delay)],
        "Weather": [weather],
        "Time": [time],
        "Day": [day]
    })

    prediction = model.predict(new_data)[0]

    prediction = max(0, prediction)

    # DISPLAY PREDICTION
    print("\nML PREDICTION")
    print("----------------------")

    print("Live Previous Delay:", live_delay, "minutes")
    print("Weather:", weather)
    print("Time:", time)
    print("Day:", day)

    print(
        "Predicted Next Delay:",
        round(prediction, 2),
        "minutes"
    )

    # SCHEDULING PRIORITY
    if prediction <= 5:
        print("Priority: NORMAL")

    elif prediction <= 15:
        print("Priority: MEDIUM")

    else:
        print("Priority: HIGH")


except requests.RequestException as error:

    print("Connection error:", error)

except (ValueError, KeyError) as error:

    print("Data processing error:", error)

except Exception as error:

    print("Unexpected error:", error)
