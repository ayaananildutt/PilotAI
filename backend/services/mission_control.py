import pandas as pd
import joblib
import requests
import os
from datetime import datetime, timezone
from typing import Optional, Dict, Any

# Adjust paths relative to this file
# current file: backend/services/mission_control.py
# data dir: backend/data/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(DATA_DIR, "JWST.pkl")

# Load model if it exists
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        print(f"Warning: Model not found at {MODEL_PATH}")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

LOCAL_BACKUP_DATA = {
    "K00752.01": {
        "name": "Kepler-227 b",
        "period": 10.33,
        "transit_time": 2454833.0,
        "duration": 4.5
    },
    "K00010.01": {
        "name": "Kepler-8 b",
        "period": 3.52,
        "transit_time": 2454833.5,
        "duration": 3.2
    }
}

#__________________________________________WEATHER________________________________________________
def get_global_observatory_status():
    fleet = {
        # --- ASIA & OCEANIA ---
        "Hanle": {"name": "Hanle, India (IAO)", "lat": 32.7, "lon": 78.9, "UT_offset": 5.5},
        "Siding_Spring": {"name": "Coonabarabran, Australia", "lat": -31.2, "lon": 149.0, "UT_offset": 10},
        "Okayama": {"name": "Okayama, Japan", "lat": 34.5, "lon": 133.5, "UT_offset": 9},
        "Xinglong": {"name": "Xinglong, China", "lat": 40.4, "lon": 117.5, "UT_offset": 8},

        # --- AFRICA & EUROPE ---
        "SALT": {"name": "Sutherland, South Africa", "lat": -32.3, "lon": 20.8, "UT_offset": 2},
        "La_Palma": {"name": "Canary Islands, Spain", "lat": 28.7, "lon": -17.8, "UT_offset": 0},
        "Pic_du_Midi": {"name": "Pyrenees, France", "lat": 42.9, "lon": 0.1, "UT_offset": 1},

        # --- THE AMERICAS ---
        "VLT": {"name": "Atacama, Chile (Paranal)", "lat": -24.6, "lon": -70.4, "UT_offset": -4},
        "Palomar": {"name": "California, USA", "lat": 33.3, "lon": -116.8, "UT_offset": -8},
        "Keck": {"name": "Mauna Kea, Hawaii (USA)", "lat": 19.8, "lon": -155.4, "UT_offset": -10},
        "McDonald": {"name": "Texas, USA", "lat": 30.6, "lon": -104.0, "UT_offset": -6}
    }

    utc_now = datetime.now(timezone.utc)

    for site_id, info in fleet.items():
        local_hour = (utc_now.hour + info["UT_offset"]) % 24
        is_night = local_hour >= 19 or local_hour <= 5

        if is_night:
            return site_id, info["name"], f"ACTIVE (Local Time: {int(local_hour)}:00)"

    return "None", "Global Network", "Awaiting Earth Rotation (All sites in daylight)"

#__________________________________________P.E________________________________________________
def get_current_bjd():

    UNIX_EPOCH_JD = 2440587.5
    KEPLER_OFFSET = 2454833.0

    now_ts = datetime.now(timezone.utc).timestamp()

    current_jd = (now_ts / 86400.0) + UNIX_EPOCH_JD
    kepler_bjd = current_jd - KEPLER_OFFSET
    return kepler_bjd


# --- 2. THE DATA FETCHING ENGINE (NASA API) ---
def get_live_nasa_data(kepoi_name):
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    query = f"SELECT koi_period, koi_time0bk, ra, dec, koi_duration FROM cumulative WHERE kepoi_name = '{kepoi_name}'"
    params = {"query": query, "format": "json"}

    try:
        response = requests.get(base_url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return data[0] if data else None
        return None
    except Exception as e:
        print(f"NASA API Connection Error: {e}")
        return None


# --- 3. THE PLANNING ENGINE (Orbital Physics) ---
def calculate_mission_plan(nasa_data, current_time_bjd, target_id):
    period = nasa_data['koi_period']
    t0 = nasa_data['koi_time0bk']
    duration_hrs = nasa_data['koi_duration']

    laps_passed = (current_time_bjd - t0) // period
    next_midpoint = t0 + ((laps_passed + 1) * period)

    dur_days = duration_hrs / 24.0
    ingress = next_midpoint - (dur_days / 2)
    egress = next_midpoint + (dur_days / 2)
    obs_start = ingress - (1 / 24)
    obs_end = egress + (1 / 24)
    slew_time = obs_start - (2 / 24)

    return {
        "Target_ID": target_id,
        "Current_Time_BJD": round(current_time_bjd, 4),
        "Timestamps": {
            "Telescope_Slew_Command": round(slew_time, 4),
            "Science_Baseline_Start": round(obs_start, 4),
            "Transit_Ingress": round(ingress, 4),
            "Transit_Midpoint": round(next_midpoint, 4),
            "Transit_Egress": round(egress, 4),
            "Science_Baseline_End": round(obs_end, 4)
        },
        "Mission_Metrics": {
            "Orbit_Count_Since_Discovery": int(laps_passed + 1),
            "Days_Until_Window": round(next_midpoint - current_time_bjd, 2),
            "Total_Observation_Time_Hrs": round((obs_end - obs_start) * 24, 2)
        }
    }


# --- 4. THE LIVE TELEMETRY ENGINE (Operational Logic) ---
def get_mission_telemetry(plan, current_time):
    t = plan["Timestamps"]
    if current_time < t["Telescope_Slew_Command"]:
        return "IDLE: Waiting for scheduled observation window."
    elif t["Telescope_Slew_Command"] <= current_time < t["Science_Baseline_Start"]:
        return "SLEWING: Telescope motors moving to target RA/Dec coordinates."
    elif t["Science_Baseline_Start"] <= current_time < t["Transit_Ingress"]:
        return "CALIBRATING: Recording reference star-flux (Baseline)."
    elif t["Transit_Ingress"] <= current_time < t["Transit_Egress"]:
        return "ACTIVE: Transit in progress. Atmospheric spectroscopic data collection is CRITICAL."
    elif t["Transit_Egress"] <= current_time < t["Science_Baseline_End"]:
        return "POST-TRANSIT: Recording final baseline and dark frames."
    else:
        return "COMPLETE: Science mission successful. Data buffered for Earth downlink."


# --- 5. THE INTEGRATED WORKFLOW ---
def run_mission_control(target_id, simulate_active=True):
    live_info = get_live_nasa_data(target_id)

    if not live_info:
        print(f"--- NASA API OFFLINE: Accessing Local Cache for {target_id} ---")
        live_info = LOCAL_BACKUP_DATA.get(target_id)  

    if not live_info:
        return {"error": f"Target {target_id} not found in API or Local Backup"}

    initial_plan = calculate_mission_plan(live_info, get_current_bjd(), target_id)

    if simulate_active:
        current_time = initial_plan["Timestamps"]["Transit_Midpoint"]
        print(f"DEBUG: SIMULATING ACTIVE STATE AT BJD {current_time}")
    else:
        current_time = get_current_bjd()

    telemetry = get_mission_telemetry(initial_plan, current_time)

    return {
        "Telemetry_Status": telemetry,
        "Current_Time_Used": round(current_time, 4),
        "Full_Schedule": initial_plan,
        "Data_Source": "Live NASA" if get_live_nasa_data(target_id) else "Local Backup"
    }

#_______________________________________PREPROCESSING______________________________________________
def preprocessing(data):
    df = pd.DataFrame([data])

    required_cols = [
        'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec',
        'koi_period', 'koi_impact', 'koi_duration', 'koi_depth', 'koi_prad',
        'koi_teq', 'koi_insol', 'koi_model_snr', 'koi_steff', 'koi_slogg',
        'koi_srad', 'koi_kepmag'
    ]

    for col in required_cols:
        if col not in df.columns:
            df[col] = 0

    return df

features = [
    'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec',
    'koi_period', 'koi_impact', 'koi_duration', 'koi_depth', 'koi_prad',
    'koi_teq', 'koi_insol', 'koi_model_snr', 'koi_steff', 'koi_slogg',
    'koi_srad', 'koi_kepmag'
]

#___________________________________________AGENT_____________________________________________
def predict_target(data: dict):
    if model is None:
        return {"error": "Model not loaded"}

    X = preprocessing(data)
    for f in features:
        if f not in X.columns:
            X[f] = 0
    X = X[features]

    prediction = int(model.predict(X)[0])
    probability = model.predict_proba(X)[0]
    confidence = float(probability[prediction])

    result = {
        "Category": prediction,
        "Confidence": round(confidence, 4),
        "Action": "",
        "Reasoning": "",
        "Instrument": "None",
        "Asset": ""
    }

    radius = float(data.get("koi_prad", 1.0))
    target_id = data.get("kepoi_name", "Unknown")
    simulate = data.get("simulate", False)

    is_scientifically_viable = (prediction in [1, 2]) and (confidence > 0.3)

    if is_scientifically_viable:

        if radius < 4.0:
            result["Action"] = "MISSION START: PRIORITY ALPHA"
            result["Asset"] = "JWST (James Webb Space Telescope)"
            result["Reasoning"] = f"Atmospheric potential confirmed for rocky world."

            try:
                brightness = float(data.get("koi_kepmag", 15.0))
                result["Instrument"] = "NIRSpec" if brightness < 12.5 else "MIRI"
            except:
                result["Instrument"] = "MIRI (Default)"

            mission_report = run_mission_control(target_id, simulate_active=simulate)
            if mission_report:
                result["Mission_Control"] = mission_report

        elif radius > 4.0:
            site_id, site_name, weather_status = get_global_observatory_status()

            if site_id != "None":
                result["Action"] = "DELEGATED: GROUND-BASED"
                result["Asset"] = f"{site_id} Observatory"

                result["Reasoning"] = (
                    f"Gas Giant detected (Radius: {radius}R⊕). {site_name} selected "
                    f"due to {weather_status} skies. Preserving flagship space assets."
                )

                mission_report = run_mission_control(target_id, simulate_active=simulate)
                if mission_report:
                    mission_report["Telemetry_Status"] = f"DOME OPEN: Observing from {site_name}."
                    mission_report["Site_Altitude_Clarity"] = "Optimal (>2000m)"
                    result["Mission_Control"] = mission_report
            else:
                result["Action"] = "STANDBY: GROUND-BASED"
                result["Asset"] = "Global Ground Network"
                result[
                    "Reasoning"] = "Gas Giant detected, but all primary ground sites are currently in daylight or adverse weather."
                result["Mission_Control"] = {"Status": "QUEUED: Awaiting next dark-sky window."}

    else:
        result["Action"] = "RE-SURVEY REQUIRED"
        result["Asset"] = "TESS (Transiting Exoplanet Survey Satellite)"
        result["Instrument"] = "Full-Frame Image (Photometry)"
        result["Reasoning"] = "Signal confidence or category below operational threshold for flagship deployment."

        mission_report = run_mission_control(target_id, simulate_active=simulate)

        if mission_report:
            mission_report["Telemetry_Status"] = "RE-SURVEY ACTIVE: Refining orbital period for future JWST handoff."
            result["Mission_Control"] = mission_report

    return result
