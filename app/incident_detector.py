"""
incident_detector.py — rule-based alerting on top of the metrics, the same
concept as Grafana alert rules / Prometheus alerting rules. Kept as simple,
readable thresholds so they're easy to defend in an interview.
"""
from datetime import datetime, timezone

THRESHOLDS = {
    "hallucination_rate": 0.15,   # >15% flagged responses -> incident
    "p95_latency_ms": 1500,       # p95 above 1.5s -> incident
    "error_rate": 0.08,           # >8% tool errors -> incident
    "cost_spike_usd": 0.02,       # total cost in window jumps above this -> incident
}


def detect_incidents(metrics: dict, recent_trace_ids: list) -> list:
    incidents = []
    now = datetime.now(timezone.utc).isoformat()

    if metrics["hallucination_rate"] > THRESHOLDS["hallucination_rate"]:
        incidents.append({
            "type": "HALLUCINATION_SPIKE",
            "severity": "high" if metrics["hallucination_rate"] > 0.3 else "medium",
            "summary": f"Hallucination rate at {metrics['hallucination_rate']*100:.1f}% "
                       f"(threshold {THRESHOLDS['hallucination_rate']*100:.0f}%)",
            "metric_value": metrics["hallucination_rate"],
            "threshold": THRESHOLDS["hallucination_rate"],
            "related_trace_ids": ",".join(map(str, recent_trace_ids)),
            "rca_result": None,
            "status": "open",
            "timestamp": now,
        })

    if metrics["p95_latency_ms"] > THRESHOLDS["p95_latency_ms"]:
        incidents.append({
            "type": "LATENCY_DEGRADATION",
            "severity": "high" if metrics["p95_latency_ms"] > 3000 else "medium",
            "summary": f"p95 latency at {metrics['p95_latency_ms']:.0f}ms "
                       f"(threshold {THRESHOLDS['p95_latency_ms']}ms)",
            "metric_value": metrics["p95_latency_ms"],
            "threshold": THRESHOLDS["p95_latency_ms"],
            "related_trace_ids": ",".join(map(str, recent_trace_ids)),
            "rca_result": None,
            "status": "open",
            "timestamp": now,
        })

    if metrics["error_rate"] > THRESHOLDS["error_rate"]:
        incidents.append({
            "type": "TOOL_ERROR_SPIKE",
            "severity": "medium",
            "summary": f"Tool error rate at {metrics['error_rate']*100:.1f}% "
                       f"(threshold {THRESHOLDS['error_rate']*100:.0f}%)",
            "metric_value": metrics["error_rate"],
            "threshold": THRESHOLDS["error_rate"],
            "related_trace_ids": ",".join(map(str, recent_trace_ids)),
            "rca_result": None,
            "status": "open",
            "timestamp": now,
        })

    if metrics["total_cost_usd"] > THRESHOLDS["cost_spike_usd"]:
        incidents.append({
            "type": "COST_SPIKE",
            "severity": "low",
            "summary": f"Session cost at ${metrics['total_cost_usd']:.4f} "
                       f"(threshold ${THRESHOLDS['cost_spike_usd']})",
            "metric_value": metrics["total_cost_usd"],
            "threshold": THRESHOLDS["cost_spike_usd"],
            "related_trace_ids": ",".join(map(str, recent_trace_ids)),
            "rca_result": None,
            "status": "open",
            "timestamp": now,
        })

    return incidents
