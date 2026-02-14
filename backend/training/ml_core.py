"""
ML CORE
-------
Simulates JWST atmospheric data, trains a classifier,
and produces immutable scientific outputs.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ======================
# LABELS
# ======================

CLASS_TO_ID = {
    "airless": 0,
    "terrestrial": 1,
    "gas_giant": 2,
    "ice_giant": 3,
    "lava_world": 4,
}

ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


# ======================
# DATA SIMULATION
# ======================

def simulate_planet(class_name, n=1, noise_scale=1.0, rng=None):
    rng = np.random.RandomState(42) if rng is None else rng

    base = {
        "airless":       dict(radius=0.5, mass=0.3, temp=500, atm_signal=0.01, h2_frac=0.0, h2o_signal=0.0),
        "terrestrial":   dict(radius=1.0, mass=1.0, temp=280, atm_signal=0.3,  h2_frac=0.05, h2o_signal=0.4),
        "gas_giant":     dict(radius=10.0, mass=300, temp=120, atm_signal=0.9,  h2_frac=0.85, h2o_signal=0.2),
        "ice_giant":     dict(radius=4.0, mass=15,  temp=90,  atm_signal=0.6,  h2_frac=0.7,  h2o_signal=0.1),
        "lava_world":    dict(radius=1.3, mass=2.5, temp=1500,atm_signal=0.2,  h2_frac=0.01, h2o_signal=0.0),
    }

    template = base[class_name]
    rows = []

    for _ in range(n):
        row = {
            k: max(0, rng.normal(v, abs(v) * 0.1 * noise_scale))
            for k, v in template.items()
        }
        row["label"] = CLASS_TO_ID[class_name]
        rows.append(row)

    return pd.DataFrame(rows)


def simulate_dataset(samples_per_class=500, noise_scale=1.0):
    frames = []
    for cls in CLASS_TO_ID:
        frames.append(
            simulate_planet(cls, samples_per_class, noise_scale)
        )
    return (
        pd.concat(frames)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )


# ======================
# FEATURE ENGINEERING
# ======================

FEATURE_COLUMNS = [
    "radius",
    "mass",
    "temp",
    "atm_signal",
    "h2_frac",
    "h2o_signal",
]


def extract_features(df):
    return df[FEATURE_COLUMNS]


# ======================
# MODEL
# ======================

def train_model():
    df = simulate_dataset()
    X = extract_features(df)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train, y_train)

    print(classification_report(y_test, model.predict(X_test)))
    return model


_MODEL = train_model()


# ======================
# PREDICTION
# ======================

def predict_planet(features: dict):
    X = pd.DataFrame([features])[FEATURE_COLUMNS]

    proba = _MODEL.predict_proba(X)[0]
    pred_id = int(np.argmax(proba))

    return {
        "predicted_class": ID_TO_CLASS[pred_id],
        "predicted_id": pred_id,
        "confidence": float(np.max(proba)),
        "probabilities": proba.tolist(),
    }
