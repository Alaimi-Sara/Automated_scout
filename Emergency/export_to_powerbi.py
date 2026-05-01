"""
export_to_powerbi.py
Exporte SQL Server → CSV toutes les 10s pour Power BI DirectQuery
Lance: python export_to_powerbi.py
"""

import csv
import time
from pathlib import Path
from datetime import datetime
from database import get_conn

EXPORT_DIR = Path("data/powerbi_export")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

REFRESH_EVERY = 10  # secondes


def export_all():
    conn   = get_conn()
    cursor = conn.cursor()
    now    = datetime.now().strftime("%H:%M:%S")

    # ── 1. scout_positions.csv ─────────────────────────────
    cursor.execute("""
        SELECT s.membre_id, s.name,
               CAST(s.membre_id AS VARCHAR) AS dossard,
               l.latitude, l.longitude,
               fe.battery_avg_pct,
               fe.alert_type AS status,
               fe.sos_active, fe.fall_detected_dossard, fe.created_at
        FROM dbo.Dim_membre s
        LEFT JOIN (
            SELECT *
            FROM dbo.fact_Emergency
            WHERE id_fact_emergency IN (
                SELECT MAX(id_fact_emergency)
                FROM dbo.fact_Emergency
                GROUP BY id_membre
            )
        ) fe ON s.membre_id = fe.id_membre
        LEFT JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        ORDER BY s.membre_id
    """)
    rows = cursor.fetchall()

    with open(EXPORT_DIR / "scout_positions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "dossard", "lat", "lon", "battery",
                    "status", "sos", "fall", "last_update"])
        w.writerows(rows)

    # ── 2. active_alerts.csv ───────────────────────────────
    cursor.execute("""
        SELECT TOP 200
            fe.id_fact_emergency, fe.urgency_level, fe.alert_type,
            fe.recommended_action AS description,
            l.latitude, l.longitude,
            fe.resolved, fe.created_at,
            m.name AS scout_name,
            CAST(fe.id_membre AS VARCHAR) AS dossard
        FROM dbo.fact_Emergency fe
        LEFT JOIN dbo.Dim_membre m   ON fe.id_membre   = m.membre_id
        LEFT JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        WHERE fe.created_at > DATEADD(HOUR, -2, GETDATE())
        ORDER BY fe.created_at DESC
    """)
    rows = cursor.fetchall()

    with open(EXPORT_DIR / "active_alerts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "level", "alert_type", "description",
                    "lat", "lon", "resolved", "timestamp", "scout_name", "dossard"])
        w.writerows(rows)

    # ── 3. alert_stats.csv (pour graphiques Power BI) ──────
    cursor.execute("""
        SELECT
            alert_type,
            COUNT(*)                                              AS total,
            SUM(CASE WHEN resolved = 0 THEN 1 ELSE 0 END)        AS active,
            SUM(CASE WHEN urgency_level = 'CRITICAL' THEN 1 ELSE 0 END) AS critical
        FROM dbo.fact_Emergency
        WHERE created_at > DATEADD(HOUR, -2, GETDATE())
        GROUP BY alert_type
    """)
    rows = cursor.fetchall()

    with open(EXPORT_DIR / "alert_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["alert_type", "total", "active", "critical"])
        w.writerows(rows)

    # ── 4. positions_history.csv (pour heatmap) ───────────
    cursor.execute("""
        SELECT TOP 500
            fe.id_membre AS scout_id, m.name,
            CAST(fe.id_membre AS VARCHAR) AS dossard,
            l.latitude, l.longitude,
            fe.battery_avg_pct, fe.created_at
        FROM dbo.fact_Emergency fe
        JOIN dbo.Dim_membre m   ON fe.id_membre   = m.membre_id
        JOIN dbo.Dim_Location l ON fe.id_location = l.location_id
        WHERE fe.created_at > DATEADD(MINUTE, -30, GETDATE())
        ORDER BY fe.created_at DESC
    """)
    rows = cursor.fetchall()

    with open(EXPORT_DIR / "positions_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scout_id", "name", "dossard", "lat", "lon", "speed", "battery", "timestamp"])
        w.writerows(rows)

    conn.close()
    print(f"[{now}] ✅ Exported 4 CSV files to {EXPORT_DIR}/")


if __name__ == "__main__":
    print("=" * 55)
    print("📊 POWER BI EXPORT — AUTO REFRESH")
    print(f"   Export dir: {EXPORT_DIR.absolute()}")
    print(f"   Refresh every: {REFRESH_EVERY}s")
    print("   Press Ctrl+C to stop")
    print("=" * 55)

    while True:
        try:
            export_all()
        except Exception as e:
            print(f"[ERROR] {e}")
        time.sleep(REFRESH_EVERY)