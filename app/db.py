"""
db.py — lightweight persistence layer.
In production this role would use Loki (logs) + Tempo (traces) + Prometheus (metrics).
Here we use SQLite so the whole project runs with zero external services.
"""
import sqlite3
import json
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "observability.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            agent_name TEXT,
            query TEXT,
            response TEXT,
            tool_calls TEXT,
            latency_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cost_usd REAL,
            hallucination_score REAL,
            is_hallucination INTEGER,
            is_error INTEGER,
            timestamp TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT,
            severity TEXT,
            summary TEXT,
            metric_value REAL,
            threshold REAL,
            related_trace_ids TEXT,
            rca_result TEXT,
            status TEXT DEFAULT 'open',
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()


def insert_trace(trace: dict):
    conn = get_conn()
    conn.execute("""
        INSERT INTO traces (session_id, agent_name, query, response, tool_calls,
            latency_ms, input_tokens, output_tokens, cost_usd,
            hallucination_score, is_hallucination, is_error, timestamp)
        VALUES (:session_id, :agent_name, :query, :response, :tool_calls,
            :latency_ms, :input_tokens, :output_tokens, :cost_usd,
            :hallucination_score, :is_hallucination, :is_error, :timestamp)
    """, {**trace, "tool_calls": json.dumps(trace.get("tool_calls", []))})
    conn.commit()
    tid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return tid


def insert_incident(incident: dict):
    conn = get_conn()
    conn.execute("""
        INSERT INTO incidents (type, severity, summary, metric_value, threshold,
            related_trace_ids, rca_result, status, timestamp)
        VALUES (:type, :severity, :summary, :metric_value, :threshold,
            :related_trace_ids, :rca_result, :status, :timestamp)
    """, incident)
    conn.commit()
    iid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return iid


def get_traces(limit=200):
    conn = get_conn()
    rows = conn.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_incidents():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM incidents ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_incident(incident_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_incident_rca(incident_id, rca_result):
    conn = get_conn()
    conn.execute("UPDATE incidents SET rca_result = ? WHERE id = ?", (json.dumps(rca_result), incident_id))
    conn.commit()
    conn.close()


def reset_db():
    conn = get_conn()
    conn.execute("DELETE FROM traces")
    conn.execute("DELETE FROM incidents")
    conn.commit()
    conn.close()
