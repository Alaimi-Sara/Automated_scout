from database import get_conn

conn = get_conn()
cursor = conn.cursor()
cursor.execute("""
    SELECT TOP 5 *
    FROM dbo.fact_Emergency
    ORDER BY created_at DESC
""")
cols = [d[0] for d in cursor.description]
rows = cursor.fetchall()
conn.close()

print("COLUMNS:", cols)
for r in rows:
    print(dict(zip(cols, r)))