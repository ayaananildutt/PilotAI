from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
import os
import sys

# Add backend directory to sys.path to resolve imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.agent_service import PlanetInput, analyze_planet_logic
from services.mission_control import predict_target

app = FastAPI(title="PILOT AI Backend", version="2.0")

# Allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PlanetPayload(BaseModel):
    radius: float
    mass: float
    temp: float
    atm_signal: float
    h2_frac: float
    h2o_signal: float

@app.get("/")
def read_root():
    return {"message": "Pilot AI Backend is running"}

@app.get("/scan_candidate")
async def scan_candidate():
    """
    ENDPOINT 1: Triggers Friend's Logic (Mission Control)
    Returns: A dictionary with the planet data found by Kepler/JWST logic
    """
    # Simulate a candidate scan
    # In a real scenario, we might pick a random KOI from the CSV or cache
    
    # We will return simulated data as before, but the structure is prepared to use real logic if inputs were provided
    return {
        "id": f"KOI-{random.randint(100,999)}",
        "observatory": "JWST" if random.random() > 0.5 else "Keck",
        "data": {
            "radius": round(random.uniform(0.8, 2.5), 2),
            "temp": round(random.uniform(200, 400), 0),
            "atm_signal": round(random.uniform(0.1, 0.9), 2),
            "h2o_signal": round(random.uniform(0.0, 0.8), 2),
            "h2_frac": round(random.uniform(0.0, 0.5), 2),
            "mass": round(random.uniform(0.5, 5.0), 2)
        }
    }

@app.post("/analyze")
async def analyze_planet(payload: PlanetPayload):
    """
    ENDPOINT 2: Triggers Your Logic (Agent Service)
    Returns: The final decision from ExoAgent
    """
    # Convert payload to Agent Service input schema
    agent_input = PlanetInput(
        radius=payload.radius,
        mass=payload.mass,
        temp=payload.temp,
        atm_signal=payload.atm_signal,
        h2_frac=payload.h2_frac,
        h2o_signal=payload.h2o_signal
    )
    
    # Call the logic from the service module
    result = analyze_planet_logic(agent_input)
    
    return result

@app.post("/predict_mission")
async def predict_mission(data: dict):
    """
    ENDPOINT 3: Advanced Mission Prediction (uses Mission Control Logic)
    """
    return predict_target(data)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
