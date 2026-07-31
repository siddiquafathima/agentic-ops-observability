"""
rca_engine.py — THE key differentiator feature for this role: instead of an
engineer manually digging through logs to find why an incident happened,
an LLM reads the relevant traces and produces a structured diagnosis:
what broke, why, what it's costing the business, and how to fix it.

This is the "use AI to help identify where the problem is, why, and how it's
impacting budget/cost, and how to control it" piece.
"""
import json
from llm_client import call_llm


def analyze_incident(incident: dict, related_traces: list) -> dict:
    trace_summary = "\n".join(
        f"- agent={t['agent_name']} | latency={t['latency_ms']}ms | "
        f"cost=${t['cost_usd']:.6f} | hallucination={bool(t['is_hallucination'])} | "
        f"error={bool(t['is_error'])} | query=\"{t['query'][:60]}\""
        for t in related_traces[:15]
    )

    system_prompt = (
        "You are an SRE copilot for a multi-agent AI system. Given an incident "
        "and a sample of related traces, produce a concise root-cause analysis. "
        "Always include: ROOT_CAUSE, AFFECTED_COMPONENT, BUSINESS_IMPACT, "
        "COST_IMPACT, and REMEDIATION (2-3 concrete steps)."
    )
    user_prompt = (
        f"Incident: {incident['type']} (severity: {incident['severity']})\n"
        f"Summary: {incident['summary']}\n\n"
        f"Sample of related traces:\n{trace_summary}\n\n"
        f"Produce the structured root-cause analysis now."
    )

    result = call_llm(system_prompt, user_prompt, mode="rca", incident_type=incident["type"])
    text = result["text"]

    # crude est. of monthly cost impact if this trend continued (for the "budget impact" ask)
    avg_cost = sum(t["cost_usd"] for t in related_traces) / max(len(related_traces), 1)
    est_monthly_impact = round(avg_cost * 10000, 2)  # assume ~10k similar calls/month

    return {
        "diagnosis_text": text,
        "estimated_monthly_cost_impact_usd": est_monthly_impact,
        "traces_analyzed": len(related_traces),
        "source": result["source"],
    }
