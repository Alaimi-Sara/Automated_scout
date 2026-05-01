def generate_recommendation(churn_prob: float, segment: str, n_saisons: int) -> dict:
    if churn_prob >= 0.70:
        return {"priority": "CRITIQUE", "action": "Entretien individuel urgent + plan de raccrochage",
                "responsible": "Chef d'unité", "deadline_days": 7}
    elif churn_prob >= 0.40:
        return {"priority": "HAUTE", "action": "Programme de mentorat + activité ré-engagement",
                "responsible": "Animateur principal", "deadline_days": 14}
    elif churn_prob >= 0.20:
        return {"priority": "MOYENNE", "action": "Challenge mensuel + suivi mensuel",
                "responsible": "Équipe animation", "deadline_days": 30}
    else:
        action = "Programme Ambassadeur — mentor nouveaux scouts" if n_saisons >= 3 \
                 else "Reconnaissance publique + nouvelles responsabilités"
        return {"priority": "BASSE", "action": action,
                "responsible": "Animateur", "deadline_days": 60}