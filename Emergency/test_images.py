"""
test_images.py
Tests rapides pour valider le pipeline de détection d'images.
Lance: python test_images.py
"""

import cv2
import numpy as np
from pathlib import Path


def make_test_frame(label: str = "TEST", color=(80, 80, 80)) -> np.ndarray:
    """Génère un frame synthétique pour tester sans caméra."""
    frame = np.full((480, 640, 3), color, dtype=np.uint8)
    cv2.putText(frame, label, (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    return frame


def test_models_load():
    """Vérifie que les modèles YOLO se chargent sans erreur."""
    detector_path   = Path("models/detector.pt")
    classifier_path = Path("models/classifier.pt")

    if not detector_path.exists():
        print(f"⚠️  SKIP: {detector_path} introuvable")
        return False
    if not classifier_path.exists():
        print(f"⚠️  SKIP: {classifier_path} introuvable")
        return False

    from ultralytics import YOLO
    print("📦 Chargement detector...")
    detector = YOLO(str(detector_path))
    print("📦 Chargement classifier...")
    classifier = YOLO(str(classifier_path))

    # Warmup sur frame vide
    dummy = make_test_frame("WARMUP")
    detector(dummy, imgsz=320, verbose=False)
    classifier(dummy, verbose=False)

    print("✅ Les deux modèles se chargent et tournent correctement")
    return True


def test_db_connection():
    """Vérifie la connexion SQL Server."""
    from database import test_connection
    return test_connection()


def test_fusion_engine():
    """Envoie un event factice à process_camera_event et vérifie qu'il ne plante pas."""
    from fusion_engine import process_camera_event
    try:
        process_camera_event({
            "camera_id":      "cam_1",
            "detection_type": "smoke",
            "confidence":     0.70,
            "person_count":   1,
        })
        print("✅ fusion_engine.process_camera_event OK")
        return True
    except Exception as e:
        print(f"❌ fusion_engine error: {e}")
        return False


def test_chatbot_health():
    """Vérifie l'endpoint /health du chatbot (doit tourner)."""
    try:
        import urllib.request
        import json
        with urllib.request.urlopen("http://localhost:8000/health", timeout=3) as r:
            data = json.loads(r.read())
        status = data.get("status", "?")
        xgb    = data.get("xgboost_loaded", False)
        nlp    = data.get("nlp_local_loaded", False)
        print(f"✅ Chatbot /health → status={status} | XGBoost={xgb} | NLP={nlp}")
        return True
    except Exception as e:
        print(f"⚠️  Chatbot non joignable (normal si pas lancé): {e}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("🧪 SCOUT SAFETY — TESTS")
    print("=" * 50)

    results = {
        "DB connection":    test_db_connection(),
        "YOLO models load": test_models_load(),
        "Fusion engine":    test_fusion_engine(),
        "Chatbot health":   test_chatbot_health(),
    }

    print("\n" + "=" * 50)
    print("RÉSULTATS:")
    for name, ok in results.items():
        icon = "✅" if ok else "❌"
        print(f"  {icon} {name}")
    print("=" * 50)