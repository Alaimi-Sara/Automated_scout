"""
fusion_engine.py
Combine les détections caméra + événements dossards → alertes enrichies
Tourne en continu, lit la DB dossards et reçoit les events caméra
"""

import math
import time
from datetime import datetime
from database import get_conn, insert_camera_alert, get_scout_positions

# ─── CONFIG ───────────────────────────────────────────────
CAMERA_POSITIONS = {
    # id_caméra: (lat, lon) — positions fixes des caméras sur le terrain
    "cam_1": (36.8521, 10.1234),
    "cam_2": (36.8535, 10.1250),
    "cam_3": (36.8510, 10.1220),
}

# Distance max caméra→scout pour associer une détection à un dossard (en degrés ~50m)
MATCH_RADIUS = 0.0005

# Seuils
CROWD_THRESHOLD = 8   # nb personnes dans frame → crowd_danger
# ──────────────────────────────────────────────────────────


def find_nearest_scout(lat, lon, scouts, max_dist=MATCH_RADIUS):
    """
    Trouve le scout le plus proche d'une position caméra.
    Retourne le scout ou None si aucun dans le rayon.
    """
    nearest  = None
    min_dist = float("inf")

    for scout in scouts:
        if not scout.get("lat") or not scout.get("lon"):
            continue
        dist = math.sqrt(
            (scout["lat"] - lat) ** 2 +
            (scout["lon"] - lon) ** 2
        )
        if dist < min_dist and dist < max_dist:
            min_dist = dist
            nearest  = scout

    return nearest


def process_camera_event(event: dict):
    """
    Reçoit un event caméra et génère une alerte enrichie.

    event = {
        "camera_id": "cam_1",
        "detection_type": "collapsed",   # person/fire/smoke/fight/collapsed/drowning
        "confidence": 0.87,
        "person_count": 1,               # nb personnes dans le frame
        "frame_path": "frames/001.jpg"   # optionnel
    }
    """
    cam_id    = event.get("camera_id", "cam_1")
    det_type  = event["detection_type"]
    conf      = event.get("confidence", 0.0)
    n_persons = event.get("person_count", 1)

    cam_pos = CAMERA_POSITIONS.get(cam_id, CAMERA_POSITIONS["cam_1"])
    scouts  = get_scout_positions()

    # ── Règle crowd ──────────────────────────────────────
    if n_persons >= CROWD_THRESHOLD:
        insert_camera_alert(
            alert_type="crowd_danger",
            confidence=conf,
            description=f"Foule dense détectée — {n_persons} personnes dans {cam_id}",
            lat=cam_pos[0], lon=cam_pos[1]
        )
        return

    # ── Trouver scout associé ────────────────────────────
    nearest = find_nearest_scout(cam_pos[0], cam_pos[1], scouts)

    # ── Rules de fusion caméra + dossard ─────────────────
    if det_type == "collapsed":
        if nearest and nearest.get("fall"):
            level = "CRITICAL"
            desc  = (f"🔴 CRITIQUE: {nearest['name']} (#{nearest['dossard']}) "
                     f"collapsed confirmé caméra + dossard — conf:{conf:.0%}")
        elif nearest:
            level = "WARNING"
            desc  = (f"⚠️  {nearest['name']} (#{nearest['dossard']}) "
                     f"collapsed détecté caméra — dossard normal (repos?) — conf:{conf:.0%}")
        else:
            level = "WARNING"
            desc  = f"⚠️  Personne collapsed détectée ({cam_id}) — scout non identifié — conf:{conf:.0%}"

    elif det_type == "drowning":
        level = "CRITICAL"
        name  = nearest["name"]    if nearest else "inconnu"
        doss  = nearest["dossard"] if nearest else "??"
        desc  = f"🔴 NOYADE: {name} (#{doss}) détecté — conf:{conf:.0%}"

    elif det_type == "fire":
        level = "CRITICAL"
        desc  = f"🔴 FEU détecté — {cam_id} — conf:{conf:.0%}"

    elif det_type == "smoke":
        level = "WARNING"
        desc  = f"⚠️  Fumée détectée — {cam_id} — conf:{conf:.0%} — surveiller"

    elif det_type == "fight":
        level = "WARNING"
        desc  = f"⚠️  Altercation détectée — {cam_id} — conf:{conf:.0%}"

    else:
        return  # 'person' normal → pas d'alerte

    scout_id = nearest["scout_id"] if nearest else None
    insert_camera_alert(
        alert_type=det_type,
        confidence=conf,
        description=desc,
        lat=cam_pos[0], lon=cam_pos[1],
        scout_id=scout_id
    )

    print(f"[FUSION] {level}: {desc}")


def process_dossard_event(scout_id: int, event_type: str):
    """
    Réagit aux events dossard qui ne viennent pas de la caméra.
    Ex: SOS activé hors champ caméra.
    """
    scouts = get_scout_positions()
    scout  = next((s for s in scouts if s["scout_id"] == scout_id), None)
    if not scout:
        return

    if event_type == "sos":
        insert_camera_alert(
            alert_type="sos",
            confidence=1.0,
            description=(f"🆘 SOS: {scout['name']} (#{scout['dossard']}) "
                         f"— position: {scout['lat']:.4f},{scout['lon']:.4f}"),
            lat=scout["lat"], lon=scout["lon"],
            scout_id=scout_id
        )

    elif event_type == "fall":
        insert_camera_alert(
            alert_type="fall_dossard",
            confidence=1.0,
            description=f"💥 Chute dossard: {scout['name']} (#{scout['dossard']}) — hors champ caméra",
            lat=scout["lat"], lon=scout["lon"],
            scout_id=scout_id
        )

    elif event_type == "battery_low":
        insert_camera_alert(
            alert_type="battery_low",
            confidence=1.0,
            description=f"🔋 Batterie faible: {scout['name']} (#{scout['dossard']}) — {scout['battery']:.0f}%",
            lat=scout["lat"], lon=scout["lon"],
            scout_id=scout_id
        )


def watch_dossard_events():
    """
    Surveille les nouveaux events dossard dans la DB et les traite.
    Tourne en boucle — lancé en thread par main.py
    """
     # Démarre depuis le dernier ID existant, pas depuis 0
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT ISNULL(MAX(id_fact_emergency), 0) FROM dbo.fact_Emergency")
    last_id = cursor.fetchone()[0]
    conn.close()
    print(f"[FUSION] Watching dossard events from id={last_id}...")
    
    while True:
        try:
            conn   = get_conn()
            cursor = conn.cursor()
            # pyodbc does not support conn.execute() — must use cursor
            cursor.execute("""
                SELECT id_fact_emergency AS id, id_membre AS scout_id, alert_type AS event_type
                FROM dbo.fact_Emergency
                WHERE id_fact_emergency > ?
                  AND alert_type IN ('fall', 'sos', 'battery_low', 'isolated', 'recovered')
                ORDER BY id_fact_emergency ASC
            """, last_id)
            cols = [d[0] for d in cursor.description]
            rows = [dict(zip(cols, row)) for row in cursor.fetchall()]
            conn.close()

            for row in rows:
                last_id = row["id"]
                process_dossard_event(row["scout_id"], row["event_type"])

        except Exception as e:
            print(f"[FUSION] Error: {e}")

        time.sleep(1)