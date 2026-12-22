
import os
import requests
import pandas as pd
import streamlit as st
import pydeck as pdk

from dotenv import load_dotenv
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Railway System",
    page_icon="🚆",
    layout="wide"
)


# ==========================================
# MULTILINGUAL LANGUAGE SETTINGS
# ==========================================

LANGUAGES = {

    "English": {
        "title": "🚆 Intelligent Railway Scheduling System",
        "description": "Live Train Tracking | Moving Train Map | Automatic Weather Detection | ML Delay Prediction",
        "search": "🔍 Train Search",
        "train_number": "Enter Train Number",
        "predict": "Get Live Train Prediction",
        "auto_refresh": "Automatic map refresh (30 seconds)",
        "refresh_info": "Automatic refresh is enabled. New train data will be requested every 30 seconds.",
        "spinner": "Updating live train position and prediction...",
        "api_key_error": "RailRadar API key not found in .env file.",
        "invalid_train": "Please enter a valid train number.",
        "live_info": "🚆 Live Train Information",
        "live_delay": "Live Delay",
        "predicted_delay": "Predicted Next Delay",
        "train_status": "Train Status",
        "current_station": "Current Station",
        "next_station": "Next Station",
        "weather": "Automatic Weather",
        "map": "🗺️ Live Train Tracking Map",
        "map_missing": "Train coordinates are unavailable. Please check the RailRadar API response.",
        "map_legend": "Blue marker: Train | Red marker: Next station | Blue line: Available route",
        "location_source": "Train marker source",
        "gps_warning": "This is not an exact moving GPS position. The marker uses an approximate station location or route-progress estimate.",
        "ml_analysis": "🤖 Machine Learning Analysis",
        "high": "HIGH PRIORITY",
        "medium": "MEDIUM PRIORITY",
        "normal": "NORMAL PRIORITY",
        "suggestion": "Scheduling Suggestion:",
        "normal_suggestion": "Monitor normal train schedule.",
        "medium_suggestion": "Monitor train movement.",
        "high_suggestion": "Review train scheduling and platform availability.",
        "educational_note": "Educational scheduling suggestion only. Not an actual railway control instruction.",
        "history": "📊 Prediction History",
        "comparison": "📈 Delay Comparison",
        "clear_history": "Clear Prediction History",
        "no_predictions": "No predictions available yet.",
        "api_error": "API connection error",
        "error": "Error",
        "last_update": "Last API update",
        "footer": "IGNITE 2026 | Intelligent Railway Scheduling and Delay Prediction System",
        "prototype": "Prototype using RailRadar, Open-Meteo, OpenStreetMap and synthetic training data."
    },

    "తెలుగు": {
        "title": "🚆  ఇంటెలిజెంట్ రైల్వే షెడ్యూలింగ్ వ్యవస్థ",
        "description": "లైవ్ రైలు ట్రాకింగ్ | రైలు మ్యాప్ | వాతావరణ గుర్తింపు | ఆలస్య అంచనా",
        "search": "🔍 రైలు శోధన",
        "train_number": "రైలు నంబర్ నమోదు చేయండి",
        "predict": "లైవ్ రైలు అంచనాను పొందండి",
        "auto_refresh": "ఆటోమేటిక్ మ్యాప్ రిఫ్రెష్ (30 సెకన్లు)",
        "refresh_info": "ఆటోమేటిక్ రిఫ్రెష్ ప్రారంభించబడింది. ప్రతి 30 సెకన్లకు కొత్త రైలు సమాచారం పొందబడుతుంది.",
        "spinner": "రైలు స్థానం మరియు ఆలస్య అంచనాను నవీకరిస్తోంది...",
        "api_key_error": ".env ఫైల్‌లో RailRadar API కీ కనుగొనబడలేదు.",
        "invalid_train": "దయచేసి సరైన రైలు నంబర్ నమోదు చేయండి.",
        "live_info": "🚆 ప్రస్తుత రైలు సమాచారం",
        "live_delay": "ప్రస్తుత ఆలస్యం",
        "predicted_delay": "తదుపరి ఆలస్య అంచనా",
        "train_status": "రైలు స్థితి",
        "current_station": "ప్రస్తుత స్టేషన్",
        "next_station": "తదుపరి స్టేషన్",
        "weather": "ప్రస్తుత వాతావరణం",
        "map": "🗺️ లైవ్ రైలు ట్రాకింగ్ మ్యాప్",
        "map_missing": "రైలు కోఆర్డినేట్లు అందుబాటులో లేవు. RailRadar API సమాచారాన్ని తనిఖీ చేయండి.",
        "map_legend": "నీలం గుర్తు: రైలు | ఎరుపు గుర్తు: తదుపరి స్టేషన్ | నీలం గీత: రైలు మార్గం",
        "location_source": "రైలు గుర్తు స్థానం ఆధారం",
        "gps_warning": "ఇది ఖచ్చితమైన లైవ్ GPS స్థానం కాదు. ఈ గుర్తు సుమారు స్టేషన్ స్థానం లేదా మార్గం ఆధారంగా అంచనా వేయబడింది.",
        "ml_analysis": "🤖 మెషిన్ లెర్నింగ్ విశ్లేషణ",
        "high": "అధిక ప్రాధాన్యత",
        "medium": "మధ్యస్థ ప్రాధాన్యత",
        "normal": "సాధారణ ప్రాధాన్యత",
        "suggestion": "షెడ్యూలింగ్ సూచన:",
        "normal_suggestion": "సాధారణ రైలు షెడ్యూల్‌ను పర్యవేక్షించండి.",
        "medium_suggestion": "రైలు కదలికను పర్యవేక్షించండి.",
        "high_suggestion": "రైలు షెడ్యూల్ మరియు ప్లాట్‌ఫారమ్ లభ్యతను సమీక్షించండి.",
        "educational_note": "ఇది విద్యాపరమైన సూచన మాత్రమే. నిజమైన రైల్వే నియంత్రణ ఆదేశం కాదు.",
        "history": "📊 అంచనాల చరిత్ర",
        "comparison": "📈 ఆలస్యాల పోలిక",
        "clear_history": "అంచనాల చరిత్రను తొలగించండి",
        "no_predictions": "ఇంకా ఎలాంటి అంచనాలు అందుబాటులో లేవు.",
        "api_error": "API కనెక్షన్ లోపం",
        "error": "లోపం",
        "last_update": "చివరి API నవీకరణ",
        "footer": "IGNITE 2026 | తెలివైన రైల్వే షెడ్యూలింగ్ మరియు ఆలస్య అంచనా వ్యవస్థ",
        "prototype": "RailRadar, Open-Meteo, OpenStreetMap మరియు నమూనా డేటాతో రూపొందించిన ప్రోటోటైప్."
    },

    "हिंदी": {
        "title": "🚆 बुद्धिमान रेलवे शेड्यूलिंग प्रणाली",
        "description": "लाइव ट्रेन ट्रैकिंग | ट्रेन मैप | मौसम की पहचान | देरी का अनुमान",
        "search": "🔍 ट्रेन खोजें",
        "train_number": "ट्रेन नंबर दर्ज करें",
        "predict": "लाइव ट्रेन का अनुमान प्राप्त करें",
        "auto_refresh": "स्वचालित मैप रिफ्रेश (30 सेकंड)",
        "refresh_info": "स्वचालित रिफ्रेश चालू है। हर 30 सेकंड में नई ट्रेन जानकारी प्राप्त होगी।",
        "spinner": "ट्रेन की स्थिति और देरी का अनुमान अपडेट हो रहा है...",
        "api_key_error": ".env फ़ाइल में RailRadar API key नहीं मिली।",
        "invalid_train": "कृपया सही ट्रेन नंबर दर्ज करें।",
        "live_info": "🚆 लाइव ट्रेन की जानकारी",
        "live_delay": "वर्तमान देरी",
        "predicted_delay": "अगली देरी का अनुमान",
        "train_status": "ट्रेन की स्थिति",
        "current_station": "वर्तमान स्टेशन",
        "next_station": "अगला स्टेशन",
        "weather": "वर्तमान मौसम",
        "map": "🗺️ लाइव ट्रेन ट्रैकिंग मैप",
        "map_missing": "ट्रेन के निर्देशांक उपलब्ध नहीं हैं। RailRadar API की जानकारी जाँचें।",
        "map_legend": "नीला निशान: ट्रेन | लाल निशान: अगला स्टेशन | नीली रेखा: उपलब्ध मार्ग",
        "location_source": "ट्रेन के निशान का स्रोत",
        "gps_warning": "यह सटीक लाइव GPS स्थान नहीं है। निशान अनुमानित स्टेशन स्थान या मार्ग की प्रगति पर आधारित है।",
        "ml_analysis": "🤖 मशीन लर्निंग विश्लेषण",
        "high": "उच्च प्राथमिकता",
        "medium": "मध्यम प्राथमिकता",
        "normal": "सामान्य प्राथमिकता",
        "suggestion": "शेड्यूलिंग सुझाव:",
        "normal_suggestion": "सामान्य ट्रेन शेड्यूल पर नज़र रखें।",
        "medium_suggestion": "ट्रेन की आवाजाही पर नज़र रखें।",
        "high_suggestion": "ट्रेन शेड्यूल और प्लेटफ़ॉर्म की उपलब्धता की समीक्षा करें।",
        "educational_note": "यह केवल शैक्षिक सुझाव है। यह वास्तविक रेलवे नियंत्रण निर्देश नहीं है।",
        "history": "📊 अनुमान का इतिहास",
        "comparison": "📈 देरी की तुलना",
        "clear_history": "अनुमान का इतिहास साफ़ करें",
        "no_predictions": "अभी कोई अनुमान उपलब्ध नहीं है।",
        "api_error": "API कनेक्शन त्रुटि",
        "error": "त्रुटि",
        "last_update": "अंतिम API अपडेट",
        "footer": "IGNITE 2026 | बुद्धिमान रेलवे शेड्यूलिंग और देरी अनुमान प्रणाली",
        "prototype": "RailRadar, Open-Meteo, OpenStreetMap और कृत्रिम प्रशिक्षण डेटा का उपयोग करके बनाया गया प्रोटोटाइप।"
    }
}


language = st.sidebar.selectbox(
    "🌐 Select Language / భాష / भाषा",
    ["English", "తెలుగు", "हिंदी"],
    key="selected_language"
)


def t(key):
    return LANGUAGES[language].get(key, key)


st.title(t("title"))
st.write(t("description"))
st.divider()


# ==========================================
# LOAD API KEY
# ==========================================

load_dotenv()
API_KEY = os.getenv("RAILRADAR_API_KEY")


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("train_delays.csv")


data = load_data()


# ==========================================
# TRAIN MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_model():

    X = data[
        ["Previous Delay", "Weather", "Time", "Day"]
    ]

    y = data["Next Delay"]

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

    return model


model = train_model()


# ==========================================
# COORDINATE EXTRACTION
# ==========================================

def extract_coordinates(item):

    if not isinstance(item, dict):
        return None

    for key in ["location", "position", "station"]:

        nested = item.get(key)

        if isinstance(nested, dict):

            coordinates = extract_coordinates(nested)

            if coordinates:
                return coordinates

    latitude = item.get(
        "lat",
        item.get("latitude")
    )

    longitude = item.get(
        "lng",
        item.get("lon", item.get("longitude"))
    )

    if latitude is None or longitude is None:

        raw_coordinates = item.get("coordinates")

        if (
            isinstance(raw_coordinates, list)
            and len(raw_coordinates) >= 2
        ):
            longitude = raw_coordinates[0]
            latitude = raw_coordinates[1]

    try:

        if latitude is None or longitude is None:
            return None

        latitude = float(latitude)
        longitude = float(longitude)

        if not (-90 <= latitude <= 90):
            return None

        if not (-180 <= longitude <= 180):
            return None

        return {
            "lat": latitude,
            "lng": longitude
        }

    except (ValueError, TypeError):
        return None


# ==========================================
# STATION GEOCODING
# ==========================================

@st.cache_data(ttl=3600)
def get_station_coordinates(station_name):

    if not station_name or station_name == "Unavailable":
        return None

    try:

        response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": station_name,
                "count": 5,
                "language": "en",
                "format": "json",
                "countryCode": "IN"
            },
            timeout=15
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        if results:

            location = results[0]

            return {
                "lat": float(location["latitude"]),
                "lng": float(location["longitude"]),
                "source": "Approximate station location"
            }

    except requests.RequestException:
        pass

    try:

        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": f"{station_name} railway station, India",
                "format": "json",
                "limit": 1
            },
            headers={
                "User-Agent": "RailwayTrackingProject/1.0"
            },
            timeout=15
        )

        response.raise_for_status()

        results = response.json()

        if results:

            location = results[0]

            return {
                "lat": float(location["lat"]),
                "lng": float(location["lon"]),
                "source": "Approximate station location"
            }

    except requests.RequestException:
        pass

    return None


# ==========================================
# GET LIVE TRAIN INFORMATION
# ==========================================

def get_train_data(train_number):

    url = (
        f"https://api.railradar.in/v1/"
        f"trains/{train_number}/live"
    )

    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }

    params = {
        "authoritative": "true",
        "includeCoordinates": "true",
        "geometry": "true",
        "format": "coordinates"
    }

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("success") or "data" not in result:
        raise ValueError("Unable to retrieve live train information.")

    return result["data"]


# ==========================================
# BUILD ROUTE COORDINATES
# ==========================================

def get_route_coordinates(live_data):

    route_points = []
    route_stations = []

    route = live_data.get("route", [])

    if isinstance(route, list):

        for station in route:

            coordinates = extract_coordinates(station)

            if coordinates:

                route_points.append([
                    coordinates["lng"],
                    coordinates["lat"]
                ])

                route_stations.append({
                    "sequence": station.get("sequence"),
                    "lat": coordinates["lat"],
                    "lng": coordinates["lng"],
                    "name": station.get(
                        "stationName",
                        station.get("stationNameEnglish", "Station")
                    )
                })

    if not route_points:

        geometry = live_data.get("geometry")

        if isinstance(geometry, dict):
            geometry = geometry.get("coordinates")

        if isinstance(geometry, list):

            for point in geometry:

                if isinstance(point, list) and len(point) >= 2:

                    try:

                        longitude = float(point[0])
                        latitude = float(point[1])

                        if (
                            -180 <= longitude <= 180
                            and -90 <= latitude <= 90
                        ):

                            route_points.append([
                                longitude,
                                latitude
                            ])

                    except (ValueError, TypeError):
                        continue

    return route_points, route_stations


# ==========================================
# GET TRAIN POSITION
# ==========================================

def get_train_position(live_data, route_stations):

    current = live_data.get("currentLocation", {})

    current_name = current.get(
        "stationName",
        "Current Location"
    )

    coordinates = extract_coordinates(current)

    if coordinates:

        return {
            "lat": coordinates["lat"],
            "lng": coordinates["lng"],
            "source": "Live GPS coordinates"
        }

    current_sequence = current.get("sequence")
    progress = current.get("segmentProgress")

    if current_sequence is not None and progress is not None:

        try:

            progress = float(progress)

            if 0 <= progress <= 1:

                for index, station in enumerate(route_stations):

                    if station["sequence"] == current_sequence:

                        if index + 1 < len(route_stations):

                            next_station = route_stations[index + 1]

                            latitude = (
                                station["lat"]
                                + (
                                    next_station["lat"]
                                    - station["lat"]
                                ) * progress
                            )

                            longitude = (
                                station["lng"]
                                + (
                                    next_station["lng"]
                                    - station["lng"]
                                ) * progress
                            )

                            return {
                                "lat": latitude,
                                "lng": longitude,
                                "source": "Estimated from route progress"
                            }

        except (ValueError, TypeError):
            pass

    coordinates = get_station_coordinates(current_name)

    if coordinates:

        return {
            "lat": coordinates["lat"],
            "lng": coordinates["lng"],
            "source": "Approximate station location"
        }

    return None


# ==========================================
# GET MAP DATA
# ==========================================

def get_train_map_data(live_data):

    current = live_data.get("currentLocation", {})
    next_halt = live_data.get("nextHalt", {})

    current_name = current.get(
        "stationName",
        "Current Location"
    )

    next_name = next_halt.get(
        "stationName",
        "Next Station"
    )

    route_points, route_stations = get_route_coordinates(
        live_data
    )

    train_position = get_train_position(
        live_data,
        route_stations
    )

    map_points = []

    if train_position:

        map_points.append({
            "name": "Train - " + current_name,
            "lat": train_position["lat"],
            "lng": train_position["lng"],
            "type": "Current Train",
            "source": train_position["source"]
        })

    next_coordinates = extract_coordinates(next_halt)

    if next_coordinates is None:

        next_coordinates = get_station_coordinates(next_name)

    if next_coordinates:

        map_points.append({
            "name": next_name,
            "lat": next_coordinates["lat"],
            "lng": next_coordinates["lng"],
            "type": "Next Station",
            "source": next_coordinates.get(
                "source",
                "RailRadar coordinates"
            )
        })

    return map_points, route_points


# ==========================================
# AUTOMATIC WEATHER DETECTION
# ==========================================

def get_live_weather(live_data):

    current = live_data.get("currentLocation", {})

    coordinates = extract_coordinates(current)

    if coordinates is None:

        coordinates = get_station_coordinates(
            current.get("stationName")
        )

    if coordinates is None:

        next_halt = live_data.get("nextHalt", {})

        coordinates = extract_coordinates(next_halt)

        if coordinates is None:

            coordinates = get_station_coordinates(
                next_halt.get("stationName")
            )

    if coordinates is None:

        train = live_data.get("train", {})

        coordinates = extract_coordinates(
            train.get("source", {})
        )

    if coordinates is None:
        raise ValueError("Weather coordinates unavailable.")

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": coordinates["lat"],
            "longitude": coordinates["lng"],
            "current": "weather_code"
        },
        timeout=20
    )

    response.raise_for_status()

    code = response.json()["current"]["weather_code"]

    if code in [45, 48]:
        return "Fog"

    elif (
        code in list(range(51, 68))
        + list(range(80, 83))
        + [95, 96, 99]
    ):
        return "Rain"

    return "Clear"


# ==========================================
# DISPLAY TRAIN MAP
# ==========================================

def display_train_map(map_points, route_points):

    st.subheader(t("map"))

    if not map_points:

        st.warning(t("map_missing"))
        return

    map_df = pd.DataFrame(map_points)

    layers = []

    if len(route_points) >= 2:

        route_df = pd.DataFrame({
            "path": [route_points]
        })

        layers.append(
            pdk.Layer(
                "PathLayer",
                data=route_df,
                get_path="path",
                get_width=5,
                width_min_pixels=3,
                get_color=[0, 120, 255],
                pickable=True
            )
        )

    current_df = map_df[
        map_df["type"] == "Current Train"
    ]

    if not current_df.empty:

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=current_df,
                get_position="[lng, lat]",
                get_radius=1000,
                radius_min_pixels=9,
                radius_max_pixels=18,
                get_fill_color=[0, 100, 255],
                get_line_color=[255, 255, 255],
                line_width_min_pixels=3,
                pickable=True
            )
        )

        layers.append(
            pdk.Layer(
                "TextLayer",
                data=current_df,
                get_position="[lng, lat]",
                get_text="name",
                get_size=16,
                get_color=[0, 0, 0],
                get_alignment_baseline="'bottom'",
                get_pixel_offset=[0, -15],
                pickable=True
            )
        )

    next_df = map_df[
        map_df["type"] == "Next Station"
    ]

    if not next_df.empty:

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=next_df,
                get_position="[lng, lat]",
                get_radius=800,
                radius_min_pixels=8,
                get_fill_color=[255, 50, 50],
                get_line_color=[255, 255, 255],
                line_width_min_pixels=2,
                pickable=True
            )
        )

    train_df = map_df[
        map_df["type"] == "Current Train"
    ]

    if not train_df.empty:

        center_lat = float(train_df.iloc[0]["lat"])
        center_lng = float(train_df.iloc[0]["lng"])

    else:

        center_lat = float(map_df.iloc[0]["lat"])
        center_lng = float(map_df.iloc[0]["lng"])

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lng,
        zoom=7,
        pitch=0
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip={
            "text": "{name}\n{type}\n{source}"
        },
        map_style=None
    )

    st.pydeck_chart(
        deck,
        use_container_width=True
    )

    st.caption(t("map_legend"))

    st.dataframe(
        map_df,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# CURRENT TIME AND DAY
# ==========================================

def get_current_time():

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

    return time, day


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest" not in st.session_state:
    st.session_state.latest = None

if "map_points" not in st.session_state:
    st.session_state.map_points = []

if "route_points" not in st.session_state:
    st.session_state.route_points = []

if "last_updated" not in st.session_state:
    st.session_state.last_updated = None


# ==========================================
# TRAIN SEARCH
# ==========================================

st.subheader(t("search"))

train_number = st.text_input(
    t("train_number"),
    value="12728",
    max_chars=10
)

col1, col2 = st.columns(2)

with col1:

    predict_button = st.button(
        t("predict"),
        type="primary",
        use_container_width=True
    )

with col2:

    auto_refresh = st.checkbox(
        t("auto_refresh"),
        value=False
    )


# ==========================================
# AUTOMATIC REFRESH
# ==========================================

if auto_refresh:

    st_autorefresh(
        interval=30000,
        key="train_map_refresh"
    )

    st.info(t("refresh_info"))


# ==========================================
# FETCH LIVE DATA
# ==========================================

should_fetch = predict_button or auto_refresh

if should_fetch:

    if not API_KEY:

        st.error(t("api_key_error"))

    elif not train_number.strip().isdigit():

        st.error(t("invalid_train"))

    else:

        try:

            with st.spinner(t("spinner")):

                live_data = get_train_data(
                    train_number.strip()
                )

                live_delay = live_data.get("delayMinutes")

                if live_delay is None:
                    raise ValueError("Live train delay unavailable.")

                current = live_data.get(
                    "currentLocation", {}
                )

                next_halt = live_data.get(
                    "nextHalt", {}
                )

                current_station = current.get(
                    "stationName",
                    "Unavailable"
                )

                next_station = next_halt.get(
                    "stationName",
                    "Unavailable"
                )

                weather = get_live_weather(live_data)

                map_points, route_points = get_train_map_data(
                    live_data
                )

                st.session_state.map_points = map_points
                st.session_state.route_points = route_points

                time, day = get_current_time()

                new_data = pd.DataFrame({
                    "Previous Delay": [float(live_delay)],
                    "Weather": [weather],
                    "Time": [time],
                    "Day": [day]
                })

                prediction = model.predict(new_data)[0]

                prediction = max(0, prediction)
                prediction = round(float(prediction), 2)

                if prediction <= 5:

                    priority = "NORMAL"

                elif prediction <= 15:

                    priority = "MEDIUM"

                else:

                    priority = "HIGH"

                result = {

                    "Train Number": train_number,

                    "Train Name": live_data.get(
                        "trainName",
                        "Unknown"
                    ),

                    "Status": live_data.get(
                        "status",
                        "Unknown"
                    ),

                    "Current Station": current_station,

                    "Next Station": next_station,

                    "Live Delay": live_delay,

                    "Weather": weather,

                    "Predicted Delay": prediction,

                    "Priority": priority

                }

                st.session_state.latest = result

                st.session_state.last_updated = datetime.now()

                if predict_button:

                    st.session_state.history.append(result)

        except requests.RequestException as error:

            st.error(f"{t('api_error')}: {error}")

        except Exception as error:

            st.error(f"{t('error')}: {error}")


# ==========================================
# DISPLAY LIVE RESULTS
# ==========================================

if st.session_state.latest:

    result = st.session_state.latest

    st.divider()

    st.subheader(t("live_info"))

    st.markdown(
        f"### {result['Train Name']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        t("live_delay"),
        f"{result['Live Delay']} min"
    )

    col2.metric(
        t("predicted_delay"),
        f"{result['Predicted Delay']} min"
    )

    col3.metric(
        t("train_status"),
        result["Status"].title()
    )

    col4, col5, col6 = st.columns(3)

    col4.info(
        f"{t('current_station')}\n\n{result['Current Station']}"
    )

    col5.info(
        f"{t('next_station')}\n\n{result['Next Station']}"
    )

    col6.info(
        f"{t('weather')}\n\n{result['Weather']}"
    )

    if st.session_state.last_updated:

        st.caption(
            t("last_update") + ": "
            + st.session_state.last_updated.strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        )

    # Map
    st.divider()

    display_train_map(
        st.session_state.map_points,
        st.session_state.route_points
    )

    # Location source
    if st.session_state.map_points:

        train_marker = next(
            (
                point
                for point in st.session_state.map_points
                if point["type"] == "Current Train"
            ),
            None
        )

        if train_marker:

            st.caption(
                t("location_source") + ": "
                + train_marker["source"]
            )

            if train_marker["source"] != "Live GPS coordinates":

                st.warning(t("gps_warning"))

    # Machine Learning Analysis
    st.divider()

    st.subheader(t("ml_analysis"))

    if result["Priority"] == "HIGH":

        st.error(t("high"))
        suggestion = t("high_suggestion")

    elif result["Priority"] == "MEDIUM":

        st.warning(t("medium"))
        suggestion = t("medium_suggestion")

    else:

        st.success(t("normal"))
        suggestion = t("normal_suggestion")

    st.write("**" + t("suggestion") + "**")
    st.write(suggestion)

    st.caption(t("educational_note"))


# ==========================================
# PREDICTION HISTORY
# ==========================================

st.divider()

st.subheader(t("history"))

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.subheader(t("comparison"))

    chart_data = history_df[
        ["Live Delay", "Predicted Delay"]
    ].copy()

    chart_data.index = [
        f"Prediction {i+1}"
        for i in range(len(chart_data))
    ]

    st.line_chart(chart_data)

    st.bar_chart(chart_data)

    if st.button(t("clear_history")):

        st.session_state.history = []

        st.session_state.latest = None

        st.session_state.map_points = []

        st.session_state.route_points = []

        st.rerun()

else:

    st.info(t("no_predictions"))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(t("footer"))

st.caption(t("prototype"))
