"""
DECISION ENGINE
---------------
Interprets ML outputs and produces decisions and explanations.
"""

def assess_uncertainty(confidence):
    if confidence >= 0.75:
        return "CONFIDENT"
    elif confidence >= 0.5:
        return "UNCERTAIN"
    else:
        return "LOW_CONFIDENCE"


def compute_observation_value(ml_output, signals):
    score = 0.0

    if signals.get("h2o_signal", 0) > 0.3:
        score += 0.3
    if signals.get("atm_signal", 0) > 0.4:
        score += 0.3
    if ml_output["confidence"] > 0.7:
        score += 0.2

    return round(min(score, 1.0), 2)


def make_decision(ml_output, signals, constraints=None):
    constraints = constraints or {}
    ovs = compute_observation_value(ml_output, signals)
    uncertainty = assess_uncertainty(ml_output["confidence"])

    reasoning = []

    if ovs >= 0.7:
        decision = "OBSERVE"
        reasoning.append("Strong atmospheric indicators and high model confidence")
    elif ovs >= 0.4:
        decision = "DEFER"
        reasoning.append("Moderate signals suggest potential but uncertain value")
    else:
        decision = "REJECT"
        reasoning.append("Low atmospheric value and weak indicators")

    if constraints.get("jwst_time_hours", 0) > 6:
        reasoning.append("High JWST time cost increases opportunity cost")

    return {
        "decision": decision,
        "observation_value_score": ovs,
        "confidence_level": uncertainty,
        "reasoning": reasoning,
        "recommended_next_action": (
            "Observe with JWST" if decision == "OBSERVE"
            else "Re-evaluate later" if decision == "DEFER"
            else "Remove from priority list"
        )
    }
