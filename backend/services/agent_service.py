"""
AGENTIC EXOPLANET DECISION API
-----------------------------
Autonomous AI agent that:
- infers confidence from multiple signals
- makes observation decisions
- reasons over uncertainty
- generates a full scientific report per planet
"""

from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from datetime import datetime

# ---------------- Agent Memory ----------------
AGENT_MEMORY: List[Dict[str, Any]] = []

# ---------------- Input Schema ----------------
class PlanetInput(BaseModel):
    radius: float
    mass: float
    temp: float
    atm_signal: float
    h2_frac: float
    h2o_signal: float
    constraints: Optional[Dict[str, Any]] = None


# ---------------- CONFIDENCE MODEL ----------------
def run_ml_model(features: Dict[str, float]) -> Dict[str, Any]:
    atm = features["atm_signal"]
    h2o = features["h2o_signal"]
    h2 = features["h2_frac"]
    temp = features["temp"]

    # Baseline confidence (not pessimistic)
    confidence = 0.45
    confidence += atm * 0.30
    confidence += h2o * 0.25
    confidence += h2 * 0.10

    # Agreement score
    agreement = 0
    if atm > 0.45: agreement += 1
    if h2o > 0.35: agreement += 1
    if h2 > 0.10: agreement += 1
    if 220 <= temp <= 350: agreement += 1

    # Agreement boost
    confidence += agreement * 0.06

    # Extreme environment penalty
    if temp > 800 or temp < 180:
        confidence -= 0.10

    confidence = max(0.10, min(confidence, 0.95))

    return {
        "predicted_class": "terrestrial",
        "confidence": round(confidence, 2),
        "signal_agreement": agreement
    }


# ---------------- Confidence Label ----------------
def assess_uncertainty(confidence: float) -> str:
    if confidence >= 0.75:
        return "CONFIDENT"
    elif confidence >= 0.55:
        return "UNCERTAIN"
    return "LOW_CONFIDENCE"


# ---------------- Observation Value ----------------
def compute_observation_value(ml_output, signals):
    score = 0.0
    if signals["atm_signal"] > 0.4: score += 0.3
    if signals["h2o_signal"] > 0.3: score += 0.3
    if ml_output["confidence"] > 0.7: score += 0.2
    return round(min(score, 1.0), 2)


# ---------------- Decision Engine ----------------
def make_decision(ml_output, signals):
    confidence = ml_output["confidence"]
    confidence_level = assess_uncertainty(confidence)
    ovs = compute_observation_value(ml_output, signals)

    reasoning = []

    if ovs >= 0.7 and confidence_level != "LOW_CONFIDENCE":
        decision = "OBSERVE"
        reasoning.append("Strong multi-signal atmospheric agreement")
    elif ovs >= 0.4:
        decision = "DEFER"
        reasoning.append("Partial atmospheric evidence detected")
    else:
        decision = "REJECT"
        reasoning.append("Low expected scientific return")

    if confidence_level == "LOW_CONFIDENCE":
        decision = "DEFER"
        reasoning.append("Low confidence triggered caution")

    return {
        "decision": decision,
        "confidence": confidence,
        "confidence_level": confidence_level,
        "observation_value_score": ovs,
        "signal_agreement": ml_output["signal_agreement"],
        "reasoning": reasoning
    }


# ---------------- Agent Reasoning ----------------
def agent_reasoning(decision_report):
    chain = []

    if decision_report["signal_agreement"] >= 3:
        chain.append("Multiple atmospheric indicators agree strongly")

    if decision_report["confidence_level"] == "LOW_CONFIDENCE":
        chain.append("High uncertainty limits immediate action")

    return {
        "agent_final_decision": decision_report["decision"],
        "agent_reasoning_chain": chain,
        "decision_overridden": False
    }


# ---------------- Scientific Report Generator ----------------
def generate_scientific_report(classification, decision_report):
    confidence = classification["confidence"]
    agreement = classification["signal_agreement"]
    decision = decision_report["decision"]

    summary = (
        f"The exoplanet was analyzed with an overall confidence of "
        f"{int(confidence * 100)}% based on atmospheric signal evaluation."
    )

    if agreement >= 3:
        interpretation = (
            "Multiple atmospheric indicators align, suggesting a stable "
            "and information-rich atmosphere."
        )
    elif agreement == 2:
        interpretation = (
            "Partial agreement among atmospheric indicators suggests "
            "moderate scientific potential."
        )
    else:
        interpretation = (
            "Atmospheric indicators show weak agreement, limiting interpretability."
        )

    risk = (
        "Uncertainty remains elevated due to incomplete signal alignment."
        if confidence < 0.6 else
        "Uncertainty is within acceptable bounds for preliminary study."
    )

    justification = (
        f"The decision to {decision.lower()} this planet is based on "
        f"its observation value score and inferred confidence."
    )

    if decision == "OBSERVE":
        recommendation = (
            "Proceed with high-resolution spectroscopic observation using JWST "
            "to validate atmospheric composition."
        )
    elif decision == "DEFER":
        recommendation = (
            "Defer observation pending improved signal quality or follow-up analysis."
        )
    else:
        recommendation = (
            "Remove from priority list unless new atmospheric signals are detected."
        )

    return {
        "executive_summary": summary,
        "scientific_interpretation": interpretation,
        "risk_assessment": risk,
        "decision_justification": justification,
        "recommended_next_action": recommendation
    }


# ---------------- Memory ----------------
def store_memory(report):
    AGENT_MEMORY.append({
        "timestamp": datetime.utcnow().isoformat(),
        "confidence": report["confidence"],
        "signal_agreement": report["signal_agreement"]
    })


# ---------------- Main Logic ----------------
def analyze_planet_logic(data: PlanetInput):
    features = data.dict(exclude={"constraints"})
    ml_output = run_ml_model(features)
    decision_report = make_decision(ml_output, features)
    store_memory(decision_report)

    agent_thoughts = agent_reasoning(decision_report)
    scientific_report = generate_scientific_report(ml_output, decision_report)

    return {
        "classification": ml_output,
        "decision_report": decision_report,
        "agent_reasoning": agent_thoughts,
        "scientific_report": scientific_report,
        "agent_state": {
            "memory_size": len(AGENT_MEMORY)
        }
    }
