import sys
import os
import re

# Add project root to Python path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)
MODEL_DIR = os.path.join(BASE_DIR, "model")

from flask import Flask, request, jsonify, render_template
STATIC_DIR = os.path.join(BASE_DIR, "backend", "static")
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from datetime import datetime
from expert_system.rules import get_action

app = Flask(__name__)
import json
from shared.feature_enrichment import augment_feature_vector

# Load trained AI model
model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "severity_model.h5"))

# Load scaler
with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

# Severity label mapping
severity_map = {0: "Low", 1: "Medium", 2: "High"}
WEATHER_DATA = {}
weather_file = os.path.join(STATIC_DIR, "weather_samples.json")
if os.path.exists(weather_file):
    with open(weather_file, "r", encoding="utf-8") as f:
        try:
            WEATHER_DATA = json.load(f)
        except json.JSONDecodeError:
            WEATHER_DATA = {}

# Floods inventory (cleaned)
FLOODS_DF = None
floods_file = os.path.join(BASE_DIR, "dataset", "India_Floods_Inventory_cleaned.csv")
if os.path.exists(floods_file):
    try:
        FLOODS_DF = pd.read_csv(floods_file)
    except Exception as exc:
        print(f"Warning: could not load floods inventory: {exc}")

# Regional emergency contacts
CONTACTS_DF = None
contacts_file = os.path.join(BASE_DIR, "dataset", "regional_contacts.csv")
if os.path.exists(contacts_file):
    try:
        CONTACTS_DF = pd.read_csv(contacts_file)
        print(f"Loaded {len(CONTACTS_DF)} regional emergency contacts")
    except Exception as exc:
        print(f"Warning: could not load regional contacts: {exc}")

# Telegram Bot Configuration (100% FREE!)
TELEGRAM_ENABLED = True  # Set to True after creating your bot with @BotFather
TELEGRAM_BOT_TOKEN = "8572347657:AAEP_eKOWk4KEb0WTxt9OFPC-Bc_bCkYgPA"  # Get from @BotFather on Telegram

# Telegram Chat IDs for each contact (users must message bot first to get their chat_id)
TELEGRAM_CHAT_IDS = {
    "Gagan": 6283966838,      # Replace with Gagan's Telegram chat_id
    "Sameer": 7109637379,     # Replace with Sameer's Telegram chat_id
    "Veena": 8245093956       # Replace with Veena's Telegram chat_id
}

if TELEGRAM_ENABLED:
    import requests
    print("Telegram bot alerts enabled")


def _normalize_state(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).upper()


def _to_int(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _extract_damage_value(text: str):
    if not text:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", str(text).replace(",", ""))
    return float(match.group(1)) if match else None


def _estimate_time_to_impact(disaster_type: str, intensity: str) -> str:
    """Estimate time before disaster impacts based on type and intensity"""
    time_estimates = {
        "Flood": {
            "emerging": "12-24 hours",
            "escalating": "6-12 hours",
            "severe": "2-6 hours"
        },
        "Storm": {
            "emerging": "8-12 hours",
            "escalating": "4-8 hours",
            "severe": "1-4 hours"
        },
        "Earthquake": {
            "emerging": "IMMEDIATE (aftershocks possible)",
            "escalating": "IMMEDIATE (ongoing)",
            "severe": "IMMEDIATE (active seismic event)"
        },
        "Drought": {
            "emerging": "several weeks",
            "escalating": "1-2 weeks",
            "severe": "3-7 days"
        },
        "Extreme temperature": {
            "emerging": "24-48 hours",
            "escalating": "12-24 hours",
            "severe": "6-12 hours"
        },
        "Wildfire": {
            "emerging": "6-12 hours",
            "escalating": "2-6 hours",
            "severe": "30 minutes - 2 hours"
        },
        "Epidemic": {
            "emerging": "several days",
            "escalating": "1-3 days",
            "severe": "IMMEDIATE (outbreak active)"
        },
        "Mass movement (wet)":{"emerging": "4-8 hours", "escalating": "1-4 hours", "severe": "30min-2hrs"},
        "Mass movement (dry)": {"emerging": "6-12 hours", "escalating": "2-6 hours", "severe": "1-3 hours"},
        "Infestation": {"emerging": "several days", "escalating": "2-5 days", "severe": "1-2 days"},
        "Glacial lake outburst flood": {"emerging": "4-8 hours", "escalating": "1-4 hours", "severe": "30min-2hrs"}
    }
    
    return time_estimates.get(disaster_type, {}).get(intensity, "unknown timeframe")


def send_sms_alert(region: str, disaster_type: str, severity: str, intensity: str, guidance: dict, features: dict):
    """Send Telegram alert to regional emergency coordinator"""
    if not TELEGRAM_ENABLED or CONTACTS_DF is None:
        print(f"Telegram alerts disabled. Would send alert for {region}")
        return False
    
    # Find contact for region
    contact_row = CONTACTS_DF[CONTACTS_DF['Region'].str.strip().str.lower() == region.lower()]
    
    if contact_row.empty:
        print(f"No contact found for region: {region}")
        return False
    
    contact = contact_row.iloc[0]
    contact_name = contact['Contact_Name']
    
    # Get Telegram chat_id for this contact
    chat_id = TELEGRAM_CHAT_IDS.get(contact_name)
    if not chat_id or (isinstance(chat_id, str) and chat_id.startswith("YOUR_CHAT_ID")):
        print(f"No Telegram chat_id configured for {contact_name}")
        return False
    
    # Estimate time to impact
    time_estimate = _estimate_time_to_impact(disaster_type, intensity)
    
    # Build Telegram message
    deaths_est = int(features.get('deaths', 0))
    injured_est = int(features.get('injured', 0))
    affected_est = int(features.get('affected', 0))
    
    # Telegram supports emoji and formatting
    message_text = (
        f"🚨 *DISASTER ALERT - {region.upper()}*\n\n"
        f"📍 *TYPE:* {disaster_type}\n"
        f"⚠️ *SEVERITY:* {severity} ({intensity.upper()})\n"
        f"⏰ *ETA:* {time_estimate}\n\n"
        f"📊 *ESTIMATED IMPACT:*\n"
        f"• Deaths: {deaths_est:,}\n"
        f"• Injured: {injured_est:,}\n"
        f"• Affected: {affected_est:,}\n\n"
        f"🎯 *ACTION:* {guidance.get('action', 'Follow emergency protocols')}\n\n"
        f"⚡ *RELAY THIS TO YOUR NETWORK IMMEDIATELY!*\n\n"
        f"🤖 _Disaster Impact Prediction System_"
    )
    
    # Send via Telegram Bot API
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message_text,
        "parse_mode": "Markdown"  # Enables bold, italic formatting
    }
    
    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        
        if result.get("ok"):
            print(f"✓ Telegram alert sent to {contact_name} ({region})")
            return True
        else:
            print(f"✗ Telegram API error: {result.get('description')}")
            return False
    except Exception as e:
        print(f"✗ Failed to send Telegram alert to {contact_name}: {e}")
        return False

# Disaster type encoding (matches model training order)
DISASTER_TYPE_CODES = {
    "Drought": 0,
    "Earthquake": 1,
    "Epidemic": 2,
    "Storm": 3,
    "Flood": 4,
    "Mass movement (wet)": 5,
    "Extreme temperature": 6,
    "Wildfire": 7,
    "Mass movement (dry)": 8,
    "Infestation": 9,
    "Glacial lake outburst flood": 10
}

# Regional profiles (latitude, longitude, vulnerability multiplier)
REGION_PROFILES = {
    "Delhi NCR": {"latitude": 28.6139, "longitude": 77.2090, "vulnerability": 1.15},
    "Mumbai": {"latitude": 19.0760, "longitude": 72.8777, "vulnerability": 1.25},
    "Chennai": {"latitude": 13.0827, "longitude": 80.2707, "vulnerability": 1.20},
    "Kolkata": {"latitude": 22.5726, "longitude": 88.3639, "vulnerability": 1.30},
    "Hyderabad": {"latitude": 17.3850, "longitude": 78.4867, "vulnerability": 1.05},
    "Ahmedabad": {"latitude": 23.0225, "longitude": 72.5714, "vulnerability": 0.95},
    "Bengaluru": {"latitude": 12.9716, "longitude": 77.5946, "vulnerability": 0.90},
    "Guwahati": {"latitude": 26.1445, "longitude": 91.7362, "vulnerability": 1.40},
    "Bhopal": {"latitude": 23.2599, "longitude": 77.4126, "vulnerability": 1.00},
    "Thiruvananthapuram": {"latitude": 8.5241, "longitude": 76.9366, "vulnerability": 1.10}
}

# Baseline impact estimates per disaster type (approximate historical averages)
DISASTER_BASELINES = {
    "Flood": {"deaths": 80, "injured": 350, "affected": 95000, "damage": 48000},
    "Storm": {"deaths": 40, "injured": 220, "affected": 60000, "damage": 75000},
    "Earthquake": {"deaths": 120, "injured": 800, "affected": 120000, "damage": 150000},
    "Drought": {"deaths": 25, "injured": 10, "affected": 250000, "damage": 52000},
    "Extreme temperature": {"deaths": 60, "injured": 140, "affected": 40000, "damage": 18000},
    "Mass movement (wet)": {"deaths": 45, "injured": 160, "affected": 22000, "damage": 26000},
    "Wildfire": {"deaths": 15, "injured": 60, "affected": 18000, "damage": 40000},
    "Epidemic": {"deaths": 90, "injured": 500, "affected": 180000, "damage": 30000},
    "Mass movement (dry)": {"deaths": 20, "injured": 70, "affected": 15000, "damage": 22000},
    "Infestation": {"deaths": 5, "injured": 0, "affected": 110000, "damage": 35000},
    "Glacial lake outburst flood": {"deaths": 65, "injured": 210, "affected": 32000, "damage": 68000}
}

# Seasonal peak month defaults per disaster type
DISASTER_PEAK_MONTH = {
    "Flood": 8,
    "Storm": 10,
    "Earthquake": datetime.utcnow().month,
    "Drought": 5,
    "Extreme temperature": 6,
    "Mass movement (wet)": 7,
    "Wildfire": 3,
    "Epidemic": 9,
    "Mass movement (dry)": 2,
    "Infestation": 4,
    "Glacial lake outburst flood": 6
}

# Intensity factors influence overall impact
INTENSITY_FACTORS = {
    "emerging": 0.65,
    "escalating": 1.0,
    "severe": 1.75
}

# Proximity configuration
PROXIMITY_CONFIG = {
    "in_zone": {"label": "Within impact zone", "distance_km": 3},
    "nearby": {"label": "Nearby area", "distance_km": 25},
    "monitoring": {"label": "Monitoring remotely", "distance_km": 80}
}


def _validate_disaster_type(disaster_type: str) -> str:
    if disaster_type not in DISASTER_TYPE_CODES:
        raise ValueError(f"Unsupported disaster type: {disaster_type}")
    return disaster_type


def _validate_region(region: str) -> str:
    if region not in REGION_PROFILES:
        raise ValueError(f"Unsupported region: {region}")
    return region


def _validate_intensity(intensity: str) -> str:
    if intensity not in INTENSITY_FACTORS:
        raise ValueError(f"Unsupported intensity: {intensity}")
    return intensity


def _validate_proximity(proximity: str) -> str:
    if proximity not in PROXIMITY_CONFIG:
        raise ValueError(f"Unsupported proximity: {proximity}")
    return proximity


def _deterministic_variation(region: str, disaster_type: str) -> float:
    """Generate small deterministic variation (±8%) to keep simulations lively."""
    key = (len(region) * 7) + DISASTER_TYPE_CODES[disaster_type] * 11
    return 1 + ((key % 5) - 2) * 0.04  # between ~0.92 and 1.08


def build_simulation_features(region: str, disaster_type: str, intensity: str):
    region = _validate_region(region)
    disaster_type = _validate_disaster_type(disaster_type)
    intensity = _validate_intensity(intensity)

    profile = REGION_PROFILES[region]
    baseline = DISASTER_BASELINES[disaster_type]

    intensity_factor = INTENSITY_FACTORS[intensity]
    variation = _deterministic_variation(region, disaster_type)
    vulnerability = profile["vulnerability"]
    multiplier = intensity_factor * vulnerability * variation

    def scale_value(value: float, scale_multiplier: float) -> float:
        return max(0.0, value * scale_multiplier)

    simulated = {
        "deaths": float(int(scale_value(baseline["deaths"], multiplier))),
        "injured": float(int(scale_value(baseline["injured"], multiplier))),
        "affected": float(int(scale_value(baseline["affected"], multiplier * 1.1))),
        "damage": float(int(scale_value(baseline["damage"], multiplier * 1.2))),
        "latitude": profile["latitude"],
        "longitude": profile["longitude"],
        "month": DISASTER_PEAK_MONTH.get(disaster_type, datetime.utcnow().month),
        "disaster_type_code": DISASTER_TYPE_CODES[disaster_type]
    }

    return simulated


# Feature order expected by the model
BASE_FEATURES = [
    "deaths",
    "injured",
    "affected",
    "damage",
    "latitude",
    "longitude",
    "month",
    "disaster_type_code"
]

FEATURE_ORDER = BASE_FEATURES + [
    "region_density",
    "weather_temperature",
    "weather_humidity",
    "weather_rain_mm",
    "weather_wind_kmph"
]


SCALER_COLUMNS = [
    "Total Deaths",
    "No. Injured",
    "No. Affected",
    "Total Damage ('000 US$)",
    "Latitude",
    "Longitude",
    "Start Month",
    "Disaster_Type_Code",
    "Region Density",
    "Weather Temperature",
    "Weather Humidity",
    "Weather Rain_mm",
    "Weather Wind_kmph"
]

FEATURE_TO_SCALER = dict(zip(FEATURE_ORDER, SCALER_COLUMNS))


def run_model_inference(features: dict):
    """Run model prediction and return severity plus probability vector."""
    enriched = augment_feature_vector(features, base_dir=BASE_DIR)
    feature_frame = pd.DataFrame([{
        FEATURE_TO_SCALER[key]: float(enriched[key]) for key in FEATURE_ORDER
    }], columns=SCALER_COLUMNS)
    scaled_features = scaler.transform(feature_frame)
    prediction = model.predict(scaled_features, verbose=0)
    probabilities = prediction[0]
    severity_index = int(np.argmax(probabilities))
    severity = severity_map[severity_index]
    probability_map = {
        severity_map[idx]: round(float(prob), 4)
        for idx, prob in enumerate(probabilities)
    }
    return severity, probability_map, enriched


# -----------------------------
# Home Route (Fixes 404 issue)
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index_floods.html")
    # return jsonify({
    #     "message": "Disaster Impact Prediction Backend is Running",
        # "available_endpoint": "/predict (POST)"
    # })


# -----------------------------
# Prediction API
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.get_json(force=True)

        # Validate input - only the base features must be supplied
        required_fields = BASE_FEATURES
        for field in required_fields:
            if field not in input_data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        severity, probabilities, enriched = run_model_inference(input_data)

        # Expert system guidance (assume request is from impact zone by default)
        guidance = get_action(severity, proximity="in_zone")

        response_payload = {
            "severity": severity,
            "probabilities": probabilities,
            "guidance": guidance,
            "derived": {
                "region": enriched.get("region_key"),
                "season": enriched.get("season_key"),
                "region_density": enriched.get("region_density"),
                "weather": {
                    "temperature": enriched.get("weather_temperature"),
                    "humidity": enriched.get("weather_humidity"),
                    "rain_mm": enriched.get("weather_rain_mm"),
                    "wind_kmph": enriched.get("weather_wind_kmph")
                }
            }
        }

        # SEND TELEGRAM ALERT if severity is High or Medium
        region = input_data.get("region")
        disaster_type = input_data.get("disaster_type")
        
        if severity in ["High", "Medium"] and region and disaster_type:
            # Map severity to intensity for alert message
            intensity_map = {"High": "severe", "Medium": "escalating", "Low": "emerging"}
            intensity = intensity_map.get(severity, "emerging")
            
            alert_sent = send_sms_alert(
                region=region,
                disaster_type=disaster_type,
                severity=severity,
                intensity=intensity,
                guidance=guidance,
                features=input_data
            )
            response_payload["alert_sent"] = alert_sent
            if alert_sent:
                response_payload["alert_message"] = f"✓ Emergency coordinator for {region} has been notified via Telegram"
            else:
                response_payload["alert_message"] = "⚠ Alert could not be sent (check server logs)"

        return jsonify(response_payload)

    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "error": "Internal server error",
            "details": str(e)
        }), 500


# -----------------------------
# Simulation API
# -----------------------------
@app.route("/simulate", methods=["POST"])
def simulate():
    try:
        payload = request.get_json(force=True)

        required_fields = ["region", "disaster_type", "intensity", "proximity"]
        for field in required_fields:
            if field not in payload:
                return jsonify({"error": f"Missing field: {field}"}), 400

        region = _validate_region(payload["region"])
        disaster_type = _validate_disaster_type(payload["disaster_type"])
        intensity = _validate_intensity(payload["intensity"])
        proximity = _validate_proximity(payload["proximity"])

        simulated_features = build_simulation_features(region, disaster_type, intensity)
        severity, probabilities, enriched = run_model_inference(simulated_features)

        proximity_meta = PROXIMITY_CONFIG[proximity]
        guidance = get_action(severity, proximity=proximity)

        response_payload = {
            "severity": severity,
            "probabilities": probabilities,
            "guidance": guidance,
            "derived": {
                "region": enriched.get("region_key"),
                "season": enriched.get("season_key"),
                "region_density": enriched.get("region_density"),
                "weather": {
                    "temperature": enriched.get("weather_temperature"),
                    "humidity": enriched.get("weather_humidity"),
                    "rain_mm": enriched.get("weather_rain_mm"),
                    "wind_kmph": enriched.get("weather_wind_kmph")
                }
            },
            "simulation": {
                "region": region,
                "disaster_type": disaster_type,
                "intensity": intensity,
                "proximity": proximity_meta,
                "features": simulated_features
            }
        }

        # AUTO-SEND TELEGRAM ALERT if severity is High or Medium
        if severity in ["High", "Medium"]:
            alert_sent = send_sms_alert(
                region=region,
                disaster_type=disaster_type,
                severity=severity,
                intensity=intensity,
                guidance=guidance,
                features=simulated_features
            )
            response_payload["alert_sent"] = alert_sent
            if alert_sent:
                response_payload["alert_message"] = f"Emergency coordinator for {region} has been notified via Telegram"
            else:
                response_payload["alert_message"] = "Telegram alerts are currently disabled (follow setup guide to enable)"

        return jsonify(response_payload)

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "error": "Internal server error",
            "details": str(e)
        }), 500


@app.route("/weather", methods=["GET"])
def weather():
    region = request.args.get("region")
    season = request.args.get("season")

    if not region or not season:
        return jsonify({"error": "region and season query params required"}), 400

    region_data = WEATHER_DATA.get(region)
    if not region_data:
        return jsonify({"error": "No weather data for region"}), 404

    season_data = region_data.get(season)
    if not season_data:
        return jsonify({"error": "No weather data for season"}), 404

    return jsonify({
        "region": region,
        "season": season,
        "metrics": season_data
    })


@app.route("/floods/estimate", methods=["GET"])
def floods_estimate():
    if FLOODS_DF is None:
        return jsonify({"error": "Floods data not available"}), 500

    state = request.args.get("state", "")
    state_norm = _normalize_state(state)
    if not state_norm:
        return jsonify({"error": "state query param required"}), 400

    df = FLOODS_DF.copy()
    if "State" not in df.columns:
        return jsonify({"error": "State column missing"}), 500

    df["State"] = df["State"].apply(_normalize_state)
    aliases = {
        "CHHATTISGARH": {"CHHATTISGARH", "CHATTISGARH"},
    }
    match_set = aliases.get(state_norm, {state_norm})
    matches = df[df["State"].isin(match_set)]
    if matches.empty:
        matches = df[df["State"].str.contains(state_norm, na=False)]

    if matches.empty:
        return jsonify({"found": False, "state": state_norm})

    matches = matches.assign(
        Start_Date_Parsed=pd.to_datetime(matches.get("Start Date"), errors="coerce")
    ).sort_values("Start_Date_Parsed", ascending=False)

    row = matches.iloc[0]
    damage_text = str(row.get("Extent of damage ", "") or "").strip()
    damage_value = _extract_damage_value(damage_text)

    response = {
        "found": True,
        "state": row.get("State", state_norm),
        "start_date": str(row.get("Start Date", "")),
        "end_date": str(row.get("End Date", "")),
        "deaths": _to_int(row.get("Human fatality")),
        "injured": _to_int(row.get("Human injured")),
        "displaced": _to_int(row.get("Human Displaced")),
        "affected": _to_int(row.get("Human Displaced")),
        "damage_text": damage_text,
        "damage_value": damage_value
    }

    return jsonify(response)


# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
