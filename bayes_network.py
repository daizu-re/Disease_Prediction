"""A small, transparent Bayesian-network-style inference model for education.

Structure:
    Risk factors -> Disease variables -> Symptom variables

For each disease, the model calculates:
    P(Disease | observed symptoms, risk factors)
using Bayes' rule and a naive conditional-independence assumption for symptoms.

All probabilities are illustrative and must not be used for clinical decisions.
"""

from math import prod

DISEASES = {
    "Dengue": {
        "prior": 0.12,
        "risks": {"mosquito_exposure": 2.8, "travel_tropical": 1.25},
        "symptoms": {
            "fever": 0.92, "headache": 0.82, "body_pain": 0.88,
            "fatigue": 0.75, "rash": 0.48, "nausea": 0.45,
            "cough": 0.08, "sore_throat": 0.10, "chills": 0.40,
            "diarrhea": 0.12
        }
    },
    "Malaria": {
        "prior": 0.10,
        "risks": {"mosquito_exposure": 2.6, "travel_tropical": 1.5},
        "symptoms": {
            "fever": 0.94, "headache": 0.72, "body_pain": 0.65,
            "fatigue": 0.82, "rash": 0.05, "nausea": 0.48,
            "cough": 0.08, "sore_throat": 0.06, "chills": 0.88,
            "diarrhea": 0.18
        }
    },
    "Influenza": {
        "prior": 0.25,
        "risks": {"sick_contact": 2.0, "seasonal_exposure": 1.5},
        "symptoms": {
            "fever": 0.82, "headache": 0.70, "body_pain": 0.78,
            "fatigue": 0.88, "rash": 0.03, "nausea": 0.20,
            "cough": 0.86, "sore_throat": 0.78, "chills": 0.65,
            "diarrhea": 0.10
        }
    },
    "Typhoid": {
        "prior": 0.08,
        "risks": {"unsafe_water": 2.8, "contaminated_food": 2.0, "travel_tropical": 1.2},
        "symptoms": {
            "fever": 0.90, "headache": 0.62, "body_pain": 0.48,
            "fatigue": 0.80, "rash": 0.12, "nausea": 0.52,
            "cough": 0.20, "sore_throat": 0.12, "chills": 0.42,
            "diarrhea": 0.58
        }
    }
}

SYMPTOMS = {
    "fever": "Fever",
    "headache": "Headache",
    "body_pain": "Body pain",
    "fatigue": "Fatigue",
    "rash": "Skin rash",
    "nausea": "Nausea",
    "cough": "Cough",
    "sore_throat": "Sore throat",
    "chills": "Chills",
    "diarrhea": "Diarrhea"
}

RISK_FACTORS = {
    "mosquito_exposure": "Recent mosquito exposure",
    "travel_tropical": "Recent travel to a tropical/high-risk area",
    "sick_contact": "Close contact with someone who is sick",
    "seasonal_exposure": "Seasonal flu exposure",
    "unsafe_water": "Possible unsafe drinking water",
    "contaminated_food": "Possible contaminated food"
}

# Illustrative background probabilities that a symptom appears without the
# particular disease. These make absent selected symptoms neutral; only
# symptoms marked present contribute evidence in this simple demo.
BACKGROUND_SYMPTOM_PROB = {
    "fever": 0.08, "headache": 0.15, "body_pain": 0.12,
    "fatigue": 0.20, "rash": 0.04, "nausea": 0.10,
    "cough": 0.18, "sore_throat": 0.12, "chills": 0.08,
    "diarrhea": 0.08
}


def _adjusted_prior(disease_data, risks):
    """Apply illustrative risk multipliers to prior odds."""
    p = disease_data["prior"]
    odds = p / (1 - p)
    for risk_key, multiplier in disease_data["risks"].items():
        if risks.get(risk_key, False):
            odds *= multiplier
    return odds / (1 + odds)


def predict_diseases(symptoms, risks):
    """Return normalized posterior probabilities sorted highest first."""
    unnormalized = {}
    for disease, data in DISEASES.items():
        prior = _adjusted_prior(data, risks)
        likelihood = 1.0
        for symptom_key, is_present in symptoms.items():
            if is_present:
                p_symptom_given_disease = data["symptoms"][symptom_key]
                p_symptom_background = BACKGROUND_SYMPTOM_PROB[symptom_key]
                likelihood *= p_symptom_given_disease / p_symptom_background
        unnormalized[disease] = prior * likelihood

    total = sum(unnormalized.values())
    if total == 0:
        total = 1.0
    results = [
        {"disease": name, "probability": value / total * 100}
        for name, value in unnormalized.items()
    ]
    return sorted(results, key=lambda item: item["probability"], reverse=True)


def explain_model(symptoms, risks, results=None):
    selected_symptoms = [SYMPTOMS[k] for k, v in symptoms.items() if v]
    selected_risks = [RISK_FACTORS[k] for k, v in risks.items() if v]
    lines = [
        "1. Risk factors adjust each disease's prior odds using illustrative multipliers.",
        "2. Each selected symptom contributes a likelihood ratio:",
        "   P(symptom | disease) / P(symptom | background).",
        "3. The prior and likelihood ratios are multiplied for each disease.",
        "4. Scores are normalized across the four diseases to sum to 100%."
    ]
    lines.append("Selected symptoms: " + (", ".join(selected_symptoms) if selected_symptoms else "None"))
    lines.append("Selected risk factors: " + (", ".join(selected_risks) if selected_risks else "None"))
    if results:
        lines.append("Highest model score: " + results[0]["disease"] + ".")
    lines.append("Assumption: symptoms are conditionally independent given a disease.")
    lines.append("Limitation: probabilities and priors are illustrative, not clinically validated.")
    return "\n".join(lines)
