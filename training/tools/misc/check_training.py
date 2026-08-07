import sqlite3
c = sqlite3.connect(r'c:\gitProjects\Quoridor best AI\training\runs\policy_flywheel_v2\training_status.db')
tables = c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
print('Tables:', tables)
for t in tables:
    print(f"\n--- {t[0]} ---")
    try:
        rows = c.execute(f"SELECT * FROM {t[0]} LIMIT 60").fetchall()
        print(f"  {len(rows)} rows")
        for r in rows:
            print(f"  {r}")
    except Exception as e:
        print(f"  Error: {e}")
c.close()
