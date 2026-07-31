import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from metrics import compute_metrics, percentile
from incident_detector import detect_incidents, THRESHOLDS


def make_trace(latency=100, cost=0.0001, halluc=0, error=0, agent="SupportAgent"):
    return {
        "agent_name": agent, "latency_ms": latency, "cost_usd": cost,
        "is_hallucination": halluc, "is_error": error, "query": "test",
    }


def test_percentile_basic():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 95) == 0


def test_compute_metrics_empty():
    m = compute_metrics([])
    assert m["count"] == 0
    assert m["hallucination_rate"] == 0


def test_compute_metrics_basic():
    traces = [make_trace(latency=100), make_trace(latency=200, halluc=1)]
    m = compute_metrics(traces)
    assert m["count"] == 2
    assert m["hallucination_rate"] == 0.5
    assert m["p50_latency_ms"] > 0


def test_incident_detection_triggers_on_high_hallucination():
    m = {
        "hallucination_rate": 0.5, "p95_latency_ms": 100,
        "error_rate": 0.0, "total_cost_usd": 0.0,
    }
    incidents = detect_incidents(m, [1, 2, 3])
    types = [i["type"] for i in incidents]
    assert "HALLUCINATION_SPIKE" in types


def test_incident_detection_no_trigger_when_healthy():
    m = {
        "hallucination_rate": 0.01, "p95_latency_ms": 100,
        "error_rate": 0.0, "total_cost_usd": 0.0,
    }
    incidents = detect_incidents(m, [1])
    assert incidents == []
