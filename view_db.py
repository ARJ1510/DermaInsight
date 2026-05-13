"""Quick script to view DermaInsight database contents."""
import sqlite3

conn = sqlite3.connect("database/dermainsight.db")
conn.row_factory = sqlite3.Row

cur = conn.cursor()

print("=== TABLES ===")
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
print([r[0] for r in cur.fetchall()])

print("\n=== USERS ===")
cur.execute("SELECT id, username, email, role, full_name, created_at FROM users")
for r in cur.fetchall():
    print(dict(r))

print("\n=== REPORTS ===")
cur.execute("SELECT id, patient_id, prediction, confidence, status, created_at FROM reports")
rows = cur.fetchall()
if rows:
    for r in rows:
        print(dict(r))
else:
    print("(no reports yet)")

conn.close()
