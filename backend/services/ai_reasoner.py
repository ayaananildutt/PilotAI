import json
import os
import google.generativeai as genai

# =========================================================
# CONFIG
# =========================================================

USE_REAL_AI = True  # set False to force fallback
MODEL_NAME = "gemini-1.5-flash"  # fast + free-tier friendly

# =========================================================
# SETUP GEMINI
# =========================================================

if os.getenv("GEMINI_API_KEY"):
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# =========================================================
# REAL GEMINI REASONING
# =========================================================

def _real_ai_reasoning(ml_output, signals, constraints):
    model = genai.GenerativeModel(MODEL_NAME)

    system_prompt = """
You are a scientific decision-making agent for exoplanet observation.

STRICT RULES:
- Do NOT perform classification
- Do NOT modify model outputs
- Do NOT invent data

You ONLY reason using the provided JSON.

TASKS:
1. Decide: OBSERVE, DEFER, or REJECT
2. Compute Observation Value Score (0–1)
3. Assess confidence level
4. Explain reasoning in clear scientific language
5. Recommend next action

OUTPUT MUST be valid JSON with keys:
decision, observation_value_score, confidence_level,
reasoning (array of strings), recommended_next_action
"""

    payload = {
        "ml_output": ml_output,
        "signals": signals,
        "constraints": constraints
    }

    print("🧠 Gemini AI reasoning STARTED")

    response = model.generate_content(
        [
            system_prompt,
            json.dumps(payload)
        ],
        generation_config={
            "temperature": 0.2
        }
    )

    print("🧠 Gemini AI reasoning FINISHED")

    # Gemini sometimes wraps output in text → extract JSON safely
    text = response.text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: extract JSON block
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(text[start:end])


# =========================================================
# DETERMINISTIC FALLBACK
# =========================================================

def _fallback_reasoning(ml_output, signals, constraints):
    print("🧠 Fallback reasoning ACTIVE")

    confidence = ml_output["confidence"]
    ovs = 0.0

    if signals.get("h2o_signal", 0) > 0.3:
        ovs += 0.4
    if signals.get("atm_signal", 0) > 0.4:
        ovs += 0.3
    if confidence > 0.7:
        ovs += 0.2

    ovs = round(min(ovs, 1.0), 2)

    if ovs >= 0.7:
        decision = "OBSERVE"
        confidence_level = "CONFIDENT"
    elif ovs >= 0.4:
        decision = "DEFER"
        confidence_level = "UNCERTAIN"
    else:
        decision = "REJECT"
        confidence_level = "LOW_CONFIDENCE"

    reasoning = [
        f"ML model predicts {ml_output['predicted_class']} with confidence {confidence:.2f}"
    ]

    if signals.get("h2o_signal", 0) > 0.3:
        reasoning.append("Water vapor signal suggests atmospheric retention")
    else:
        reasoning.append("Lack of water vapor reduces atmospheric interest")

    if constraints.get("jwst_time_hours", 0) > 6:
        reasoning.append("High observation time increases opportunity cost")

    return {
        "decision": decision,
        "observation_value_score": ovs,
        "confidence_level": confidence_level,
        "reasoning": reasoning,
        "recommended_next_action": (
            "Proceed with observation" if decision == "OBSERVE"
            else "Re-evaluate later" if decision == "DEFER"
            else "Remove from observation queue"
        )
    }


# =========================================================
# PUBLIC ENTRY POINT
# =========================================================

def reason_about_planet(ml_output, signals, constraints):
    if USE_REAL_AI and os.getenv("GEMINI_API_KEY"):
        try:
            return _real_ai_reasoning(ml_output, signals, constraints)
        except Exception as e:
            print("⚠️ Gemini AI failed — falling back:", str(e))
            return _fallback_reasoning(ml_output, signals, constraints)
    else:
        return _fallback_reasoning(ml_output, signals, constraints)
