"""
main.py
Lance tout le système Scout Safety.

Usage:
  python main.py              → simulateur + fusion + export + chatbot
  python main.py --webcam     → + webcam (nécessite models/detector.pt + classifier.pt)
  python main.py --sim-only   → simulateur seul (test rapide)
  python main.py --no-chat    → sans chatbot API
"""

import threading
import argparse
import time
import sys
from pathlib import Path


def run_simulator():
    from dossard_simulator import main as sim_main
    sim_main()


def run_fusion():
    from fusion_engine import watch_dossard_events
    watch_dossard_events()


def run_export():
    from export_to_powerbi import export_all
    while True:
        try:
            export_all()
        except Exception as e:
            print(f"[EXPORT ERROR] {e}")
        time.sleep(10)


def run_chatbot():
    import uvicorn
    uvicorn.run(
        "chatbot_api:app",
        host="0.0.0.0",
        port=8000,
        log_level="warning"
    )


def main():
    parser = argparse.ArgumentParser(description="Scout Safety System")
    parser.add_argument("--webcam",   action="store_true")
    parser.add_argument("--sim-only", action="store_true")
    parser.add_argument("--no-chat",  action="store_true")
    args = parser.parse_args()

    print("=" * 55)
    print("🏕️  SCOUT SAFETY SYSTEM — STARTING")
    print("=" * 55)

    # Test DB connection before starting anything
    print("🔌 Testing SQL Server connection...")
    from database import test_connection
    if not test_connection():
        print("❌ Cannot start — check SQL Server (server, credentials, DWH_SCOUT DB)")
        sys.exit(1)

    # ── Mode simulateur seul ──────────────────────────────
    if args.sim_only:
        print("🎮 Mode: Simulator only\n")
        run_simulator()  # bloquant, dans main thread
        return

    # ── Lance les composants background en threads ────────
    background = [
        ("🎮 Dossard Simulator", run_simulator),   # ← maintenant en thread aussi
        ("🔗 Fusion Engine",     run_fusion),
        ("📊 Power BI Export",   run_export),
    ]
    if not args.no_chat:
        background.append(("🤖 Chatbot API :8000", run_chatbot))

    for name, func in background:
        t = threading.Thread(target=func, daemon=True, name=name)
        t.start()
        print(f"  ✅ {name}")
        time.sleep(0.5)   

    print("\n" + "=" * 55)
    print("✅ SYSTEM RUNNING")
    if not args.no_chat:
        print("  🤖 Chatbot : http://localhost:8000")
    print("  📊 CSV data: data/powerbi_export/")
    print("=" * 55)

    # ── Webcam — UNIQUEMENT dans le main thread ───────────
    # OpenCV DOIT tourner dans le thread principal sur Windows
    # Ne jamais lancer cv2 dans un thread séparé
    if args.webcam:
        models_ok = (
            Path("models/detector.pt").exists() and
            Path("models/classifier.pt").exists()
        )
        if not models_ok:
            print("\n❌ Modèles manquants dans models/")
            print("   Télécharge depuis Drive:")
            print("   scout/runs/detector_v1/weights/best.pt   → models/detector.pt")
            print("   scout/runs/classifier_v1/weights/best.pt → models/classifier.pt")
            print("\n💡 Système tourne sans caméra. Ctrl+C pour arrêter.")
            _wait()
        else:
            print("\n🎥 Starting webcam (press Q to quit)...")
            time.sleep(1)  # laisser les threads démarrer
            from inference_pipeline import ScoutPipeline
            ScoutPipeline().run()  # bloquant — 1 seule instance
    else:
        print("\n💡 Tip: ajoute --webcam pour activer la caméra")
        _wait()


def _wait():
    """Attend Ctrl+C proprement."""
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 System stopped")


if __name__ == "__main__":
    main()