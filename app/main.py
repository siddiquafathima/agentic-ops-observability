"""
main.py — FastAPI service that ties everything together:

  POST /simulate?n=20     -> runs N simulated agent queries, evaluates + stores traces
  GET  /traces            -> raw trace log (like querying Loki/Tempo)
  GET  /metrics           -> aggregated metrics (like a Prometheus/Grafana query)
  GET  /incidents         -> currently detected incidents
  POST /incidents/{id}/analyze -> runs the AI root-cause-analysis on one incident
  POST /reset              -> clears the demo database

Run with:  uvicorn main:app --reload --port 8000
Then open dashboard/index.html in your browser.
"""
import random
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import db
from agents import run_agent_turn, new_session_id, SAMPLE_QUERIES
from evaluator import judge_response
from metrics import compute_metrics
from incident_detector import detect_incidents
from rca_engine import analyze_incident

app = FastAPI(title="Agentic Ops Observability Platform")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

db.init_db()


@app.post("/simulate")
def simulate(n: int = 20):
    session_id = new_session_id()
    trace_ids = []
    for _ in range(n):
        query = random.choice(SAMPLE_QUERIES)
        trace = run_agent_turn(session_id, query)

        judged = judge_response(
            query=trace["query"],
            context=trace["response"],
            response=trace["response"],
            forced_hallucination_hint=trace.pop("_forced_hallucination_hint", False),
        )
        trace.update({
            "hallucination_score": judged["hallucination_score"],
            "is_hallucination": judged["is_hallucination"],
        })

        tid = db.insert_trace(trace)
        trace_ids.append(tid)

    all_traces = db.get_traces(limit=n)
    m = compute_metrics(all_traces)
    new_incidents = detect_incidents(m, trace_ids)
    incident_ids = [db.insert_incident(i) for i in new_incidents]

    return {"traces_created": len(trace_ids), "metrics": m, "new_incidents": incident_ids}


@app.get("/traces")
def get_traces(limit: int = 100):
    return db.get_traces(limit=limit)


@app.get("/metrics")
def get_metrics(window: int = 100):
    traces = db.get_traces(limit=window)
    return compute_metrics(traces)


@app.get("/incidents")
def get_incidents():
    return db.get_incidents()


@app.post("/incidents/{incident_id}/analyze")
def analyze(incident_id: int):
    incident = db.get_incident(incident_id)
    if not incident:
        raise HTTPException(404, "Incident not found")

    trace_ids = [int(x) for x in incident["related_trace_ids"].split(",") if x]
    all_traces = db.get_traces(limit=200)
    related = [t for t in all_traces if t["id"] in trace_ids] or all_traces[:10]

    rca = analyze_incident(incident, related)
    db.update_incident_rca(incident_id, rca)
    return rca


@app.post("/reset")
def reset():
    db.reset_db()
    return {"status": "ok"}


@app.get("/")
def root():
    return {"status": "running", "docs": "/docs", "dashboard": "open dashboard/index.html separately"}
