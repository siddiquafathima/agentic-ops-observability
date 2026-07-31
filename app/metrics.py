"""
metrics.py — aggregates raw traces into the metrics an SRE dashboard cares about:
p50/p95 latency, token cost, hallucination rate, tool-error rate.
These are the same metric families you'd get from Prometheus/Grafana in production,
just computed here directly from SQLite for a zero-infra demo.
"""
import statistics


def percentile(values, pct):
    if not values:
        return 0
    values = sorted(values)
    k = (len(values) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def compute_metrics(traces: list) -> dict:
    if not traces:
        return {
            "count": 0, "p50_latency_ms": 0, "p95_latency_ms": 0,
            "avg_cost_usd": 0, "total_cost_usd": 0,
            "hallucination_rate": 0, "error_rate": 0,
            "by_agent": {},
        }

    latencies = [t["latency_ms"] for t in traces]
    costs = [t["cost_usd"] for t in traces]
    hallucinations = [t["is_hallucination"] for t in traces]
    errors = [t["is_error"] for t in traces]

    by_agent = {}
    for t in traces:
        a = t["agent_name"]
        by_agent.setdefault(a, {"count": 0, "hallucinations": 0, "errors": 0, "latencies": []})
        by_agent[a]["count"] += 1
        by_agent[a]["hallucinations"] += t["is_hallucination"]
        by_agent[a]["errors"] += t["is_error"]
        by_agent[a]["latencies"].append(t["latency_ms"])

    for a in by_agent:
        lats = by_agent[a].pop("latencies")
        by_agent[a]["p95_latency_ms"] = round(percentile(lats, 95), 1)
        by_agent[a]["hallucination_rate"] = round(by_agent[a]["hallucinations"] / by_agent[a]["count"], 3)

    return {
        "count": len(traces),
        "p50_latency_ms": round(percentile(latencies, 50), 1),
        "p95_latency_ms": round(percentile(latencies, 95), 1),
        "avg_cost_usd": round(statistics.mean(costs), 8),
        "total_cost_usd": round(sum(costs), 6),
        "hallucination_rate": round(sum(hallucinations) / len(traces), 3),
        "error_rate": round(sum(errors) / len(traces), 3),
        "by_agent": by_agent,
    }
