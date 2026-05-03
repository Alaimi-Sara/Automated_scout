"""
database.py
Connexion SQL Server (remplace SQLite)
Utilisé par fusion_engine, chatbot_api, export_to_powerbi, dossard_simulator
"""

import pyodbc
from datetime import datetime

# ─── CONNECTION STRING ─────────────────────────────────────
DB_CONFIG = {
    "server":   "host.docker.internal",
    "database": "DWH_SCOUT",
    "username": "sa2",
    "password": "asmaasma",
   
}

CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"  # ← 18 au lieu de 17
    f"SERVER={DB_CONFIG['server']},1433;"
    f"UID={DB_CONFIG['username']};"
    f"PWD={DB_CONFIG['password']};"
    "TrustServerCertificate=yes;"
    "Encrypt=no;"
)


def get_conn():
    """Retourne une connexion SQL Server active."""
    return pyodbc.connect(CONN_STR)


# ─── SCOUTS (remplace table 'scouts' SQLite) ───────────────

def get_all_scouts():
    """Liste tous les scouts depuis Dim_membre."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT TOP 10
            membre_id  AS id,
            name,
            CAST(membre_id AS VARCHAR) AS dossard
        FROM dbo.Dim_membre
        ORDER BY membre_id
    """)
    rows = [{"id": r[0], "name": r[1], "dossard": str(r[2]).zfill(2)} 
            for r in cursor.fetchall()]
    conn.close()
    return rows


# ─── SCOUT STATUS (positions temps réel) ──────────────────

def get_scout_positions():
    """Dernière position connue de chaque scout (depuis fact_Emergency récent)."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            fe.id_membre        AS scout_id,
            m.name,
            CAST(fe.id_membre AS VARCHAR) AS dossard,
            fe.alert_type       AS status,
            fe.detection_confidence AS confidence,
            fe.battery_avg_pct  AS battery,
            fe.dist_from_group_m,
            fe.sos_active       AS sos,
            fe.fall_detected_dossard AS fall,
            l.latitude          AS lat,
            l.longitude         AS lon,
            fe.created_at       AS last_update
        FROM dbo.fact_Emergency fe
        JOIN dbo.Dim_membre m ON fe.id_membre = m.membre_id
        JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        WHERE fe.id_fact_emergency IN (
            SELECT MAX(id_fact_emergency)
            FROM dbo.fact_Emergency
            GROUP BY id_membre
        )
        ORDER BY fe.id_membre
    """)
    cols = [d[0] for d in cursor.description]
    rows = [dict(zip(cols, row)) for row in cursor.fetchall()]
    conn.close()
    return rows


# ─── ALERTS ───────────────────────────────────────────────

def get_active_alerts(limit=20):
    """Alertes non résolues des 10 dernières minutes."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT TOP (?)
            fe.id_fact_emergency    AS id,
            fe.urgency_level        AS level,
            fe.alert_type,
            fe.recommended_action   AS description,
            l.latitude              AS lat,
            l.longitude             AS lon,
            fe.resolved,
            fe.created_at           AS timestamp,
            m.name,
            CAST(fe.id_membre AS VARCHAR) AS dossard,
            fe.id_membre            AS scout_id
        FROM dbo.fact_Emergency fe
        LEFT JOIN dbo.Dim_membre m  ON fe.id_membre   = m.membre_id
        LEFT JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        WHERE fe.resolved = 0
          AND fe.created_at > DATEADD(MINUTE, -10, GETDATE())
        ORDER BY fe.created_at DESC
    """, limit)
    cols = [d[0] for d in cursor.description]
    rows = [dict(zip(cols, row)) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_alert_history(hours=1):
    """Historique alertes pour Power BI."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            fe.id_fact_emergency    AS id,
            fe.urgency_level        AS level,
            fe.alert_type,
            fe.recommended_action   AS description,
            l.latitude              AS lat,
            l.longitude             AS lon,
            fe.resolved,
            fe.created_at           AS timestamp,
            m.name,
            CAST(fe.id_membre AS VARCHAR) AS dossard
        FROM dbo.fact_Emergency fe
        LEFT JOIN dbo.Dim_membre m   ON fe.id_membre   = m.membre_id
        LEFT JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        WHERE fe.created_at > DATEADD(HOUR, -?, GETDATE())
        ORDER BY fe.created_at DESC
    """, hours)
    cols = [d[0] for d in cursor.description]
    rows = [dict(zip(cols, row)) for row in cursor.fetchall()]
    conn.close()
    return rows


def resolve_alert(alert_id):
    """Marque une alerte comme résolue."""
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE dbo.fact_Emergency SET resolved = 1 WHERE id_fact_emergency = ?",
        alert_id
    )
    conn.commit()
    conn.close()


def insert_camera_alert(alert_type, confidence, description,
                        lat=None, lon=None, scout_id=None):
    """
    Insère une alerte caméra dans fact_Emergency.
    Appelé par fusion_engine.py
    """
    # Map alert_type → urgency
    urgency_map = {
        "fire":         ("CRITICAL", 3, "evacuate",          "Evacuate area immediately"),
        "drowning":     ("CRITICAL", 3, "water_rescue",      "Perform water rescue immediately"),
        "collapsed":    ("CRITICAL", 3, "first_aid",         "Administer first aid immediately"),
        "sos":          ("CRITICAL", 3, "search_rescue",     "Launch search and rescue"),
        "fall_dossard": ("CRITICAL", 3, "first_aid",         "Administer first aid immediately"),
        "crowd_danger": ("HIGH",     2, "crowd_control",     "Disperse crowd immediately"),
        "isolated":     ("HIGH",     2, "search_rescue",     "Launch search and rescue"),
        "battery_low":  ("MEDIUM",   1, "notify_leader",     "Notify group leader"),
        "smoke":        ("MEDIUM",   1, "notify_leader",     "Notify group leader"),
    }

    urgency_level, urgency_numeric, action_code, recommended_action = urgency_map.get(
        alert_type, ("LOW", 0, "observe_and_wait", "Monitor situation")
    )

    # Resolve dim_emergency id
    conn = get_conn()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id_emergency FROM dbo.dim_emergency WHERE Emergency_Type = ?",
        alert_type
    )
    row = cursor.fetchone()
    id_emergency = row[0] if row else None

    # Resolve id_location from lat/lon (nearest)
    id_location = None
    if lat and lon:
        cursor.execute("""
            SELECT TOP 1 location_id
            FROM dbo.Dim_Location
            ORDER BY ABS(latitude - ?) + ABS(longitude - ?)
        """, lat, lon)
        row = cursor.fetchone()
        id_location = row[0] if row else 1

    # Resolve date_id
    today = datetime.now().date()
    cursor.execute(
        "SELECT date_id FROM dbo.Dim_Time WHERE CAST(date AS DATE) = ?",
        today
    )
    row = cursor.fetchone()
    date_id = row[0] if row else None

    cursor.execute("""
        INSERT INTO dbo.fact_Emergency (
            id_emergency, id_location, date_id, id_membre,
            alert_type, urgency_level, urgency_numeric,
            action_code, recommended_action,
            detection_confidence, sos_active, fall_detected_dossard,
            resolved, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, GETDATE())
    """,
        id_emergency, id_location, date_id, scout_id,
        alert_type, urgency_level, urgency_numeric,
        action_code, recommended_action,
        confidence,
        1 if alert_type in ["sos"] else 0,
        1 if alert_type in ["collapsed", "fall_dossard"] else 0
    )

    conn.commit()
    conn.close()
    print(f"[DB] ✅ Alert inserted: [{urgency_level}] {alert_type} — {description}")


def insert_scout_event(scout_id, event_type, description,
                       lat=None, lon=None, battery=None,
                       speed=None, dist_from_group=None):
    """
    Insère un événement dossard dans fact_Emergency.
    Appelé par dossard_simulator.py
    """
    urgency_map = {
        "fall":         ("CRITICAL", 3, "first_aid",      "Administer first aid immediately"),
        "sos":          ("CRITICAL", 3, "search_rescue",  "Launch search and rescue"),
        "isolated":     ("HIGH",     2, "search_rescue",  "Launch search and rescue"),
        "battery_low":  ("MEDIUM",   1, "notify_leader",  "Notify group leader"),
        "recovered":    ("LOW",      0, "observe_and_wait","Monitor situation"),
        "normal":       ("LOW",      0, "observe_and_wait","Monitor situation"),
    }

    urgency_level, urgency_numeric, action_code, recommended_action = urgency_map.get(
        event_type, ("LOW", 0, "observe_and_wait", "Monitor situation")
    )

    conn = get_conn()
    cursor = conn.cursor()

    # date_id
    today = datetime.now().date()
    cursor.execute(
        "SELECT date_id FROM dbo.Dim_Time WHERE CAST(date AS DATE) = ?", today
    )
    row = cursor.fetchone()
    date_id = row[0] if row else None

    # id_location from lat/lon
    id_location = None
    if lat and lon:
        cursor.execute("""
            SELECT TOP 1 location_id FROM dbo.Dim_Location
            ORDER BY ABS(latitude - ?) + ABS(longitude - ?)
        """, lat, lon)
        row = cursor.fetchone()
        id_location = row[0] if row else 1

    cursor.execute("""
        INSERT INTO dbo.fact_Emergency (
            id_location, date_id, id_membre,
            alert_type, urgency_level, urgency_numeric,
            action_code, recommended_action,
            battery_avg_pct, dist_from_group_m,
            sos_active, fall_detected_dossard,
            resolved, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, GETDATE())
    """,
        id_location, date_id, scout_id,
        event_type, urgency_level, urgency_numeric,
        action_code, recommended_action,
        battery, dist_from_group,
        1 if event_type == "sos" else 0,
        1 if event_type == "fall" else 0
    )

    conn.commit()
    conn.close()


def test_connection():
    """Test rapide de la connexion SQL Server."""
    try:
        conn = get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM dbo.fact_Emergency")
        count = cursor.fetchone()[0]
        conn.close()
        print(f"✅ SQL Server connecté — DWH_SCOUT — fact_Emergency: {count} rows")
        return True
    except Exception as e:
        print(f"❌ Connexion échouée: {e}")
        return False


if __name__ == "__main__":
    test_connection()