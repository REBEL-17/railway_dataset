
import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "previous_delay": 15,
    "weather": "Fog",
    "time": "Morning",
    "day": "Wednesday"
}

response = requests.post(url, json=data)

print("API Response:")
print(response.json())
