import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parents[1] / "database" / "crowd_monitor.db"

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            analysis_type TEXT NOT NULL,
            people_count INTEGER NOT NULL,
            threshold INTEGER NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def add_analysis(filename, analysis_type, people_count, threshold, status):
    conn = connect()
    conn.execute("""
        INSERT INTO analyses(filename, analysis_type, people_count, threshold, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (filename, analysis_type, int(people_count), int(threshold), status,
          datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

def _decorate(rows):
    result = []
    for r in rows:
        r = dict(r)
        threshold = max(int(r.get("threshold") or 1), 1)
        count = int(r.get("people_count") or 0)
        ratio = count / threshold
        # Same simple risk language used by the earlier CrowdGuard history design.
        r["risk"] = (
            "CRITICAL" if ratio > 1.5 else
            "HIGH" if ratio > 1.0 else
            "MEDIUM" if ratio >= 0.75 else
            "LOW"
        )
        result.append(r)
    return result

def get_history(source="all", status="all", search=""):
    conn = connect()
    query = "SELECT * FROM analyses WHERE 1=1"
    params = []
    if source and source.lower() != "all":
        mapping = {"image": "Image", "video": "Video", "live": "Live"}
        query += " AND analysis_type = ?"
        params.append(mapping.get(source.lower(), source))
    if status and status.upper() != "ALL":
        query += " AND status = ?"
        params.append(status.upper())
    if search:
        query += " AND filename LIKE ?"
        params.append(f"%{search}%")
    query += " ORDER BY id DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return _decorate(rows)

def get_stats():
    conn = connect()
    total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    alerts = conn.execute("SELECT COUNT(*) FROM analyses WHERE status='ALERT'").fetchone()[0]
    normal = conn.execute("SELECT COUNT(*) FROM analyses WHERE status='NORMAL'").fetchone()[0]
    avg = conn.execute("SELECT AVG(people_count) FROM analyses").fetchone()[0] or 0
    max_count = conn.execute("SELECT MAX(people_count) FROM analyses").fetchone()[0] or 0
    type_rows = conn.execute(
        "SELECT analysis_type, COUNT(*) AS total FROM analyses GROUP BY analysis_type"
    ).fetchall()
    source_counts = {"image": 0, "video": 0, "live": 0}
    for row in type_rows:
        kind = str(row[0]).lower()
        if kind == "image":
            source_counts["image"] = row[1]
        elif kind == "video":
            source_counts["video"] = row[1]
        elif kind in ("live", "live webcam"):
            source_counts["live"] += row[1]

    trend_rows = conn.execute("""
        SELECT substr(created_at,1,10) AS day,
               COUNT(*) AS total,
               AVG(people_count) AS average,
               MAX(people_count) AS peak
        FROM analyses
        GROUP BY substr(created_at,1,10)
        ORDER BY day DESC
        LIMIT 7
    """).fetchall()
    recent_rows = conn.execute("""
        SELECT * FROM analyses ORDER BY id DESC LIMIT 6
    """).fetchall()
    alert_rows = conn.execute("""
        SELECT * FROM analyses WHERE status='ALERT' ORDER BY id DESC LIMIT 5
    """).fetchall()
    conn.close()

    trend = [dict(r) for r in reversed(trend_rows)]
    recent = _decorate(recent_rows)
    recent_alerts = _decorate(alert_rows)

    return {
        "total": total, "alerts": alerts, "normal": normal,
        "average": round(avg, 2), "maximum": max_count,
        "sources": source_counts,
        "trend": trend,
        "recent": recent,
        "recent_alerts": recent_alerts
    }
