"""
agents.py — a small multi-agent system (Router -> Specialist -> Tools) built in the
ReAct pattern, used as the "thing being observed" by the ops platform.

This mirrors a real LangGraph-style setup:
  Router Agent  -> decides which specialist should handle the query
  Specialist Agent -> reasons (Thought), calls a Tool (Action), reads result (Observation)
  Memory -> short conversation buffer per session_id

We deliberately inject occasional realistic failure modes (slow tool calls,
hallucinated answers, tool errors) so the observability layer has real
signal to detect — exactly like production agent traffic.
"""
import time
import random
import uuid
from datetime import datetime, timezone

from llm_client import call_llm, estimate_cost_usd

AGENTS = ["SupportAgent", "BillingAgent", "ResearchAgent"]

KB = {
    "refund policy": "Refunds are processed within 5-7 business days to the original payment method.",
    "pricing plan": "The Pro plan costs $49/month and includes 10,000 API calls.",
    "outage status": "All systems are currently operational. No active incidents.",
    "data retention": "Logs are retained for 30 days, traces for 14 days by default.",
}

SESSION_MEMORY = {}  # session_id -> list of turns (simple in-memory conversation memory)


def route_query(query: str) -> str:
    q = query.lower()
    if "bill" in q or "price" in q or "refund" in q:
        return "BillingAgent"
    if "outage" in q or "status" in q or "down" in q:
        return "SupportAgent"
    return "ResearchAgent"


def tool_search_kb(query: str):
    """Simulated tool call: knowledge-base search, with induced latency + occasional slowness."""
    base_latency = random.uniform(80, 250)
    # ~12% chance of a slow/degraded upstream call (realistic ops signal)
    degraded = random.random() < 0.12
    if degraded:
        base_latency += random.uniform(800, 2000)
    time.sleep(min(base_latency, 40) / 1000)  # capped sleep so demo stays fast

    best_key = max(KB.keys(), key=lambda k: len(set(k.split()) & set(query.lower().split())))
    hit = len(set(best_key.split()) & set(query.lower().split())) > 0
    error = random.random() < 0.04  # ~4% tool error rate
    return {
        "latency_ms": round(base_latency, 1),
        "result": KB[best_key] if hit and not error else None,
        "error": error,
        "degraded": degraded,
    }


def run_agent_turn(session_id: str, query: str) -> dict:
    """Executes one full ReAct-style turn and returns a structured trace."""
    start = time.time()
    agent_name = route_query(query)
    SESSION_MEMORY.setdefault(session_id, []).append({"role": "user", "content": query})

    # Thought + Action (tool call)
    tool_result = tool_search_kb(query)

    # Observation -> final answer generation
    context = tool_result["result"] or "No relevant document found in knowledge base."
    system_prompt = (
        f"You are {agent_name}, a helpful assistant. Answer ONLY using the provided context. "
        f"If the context doesn't cover the question, say you're not sure."
    )
    user_prompt = f"Context: {context}\n\nQuestion: {query}"

    llm_result = call_llm(system_prompt, user_prompt, mode="agent")

    # inject occasional hallucination for demo realism: agent answers confidently
    # even when tool_result had no hit (~10% of no-hit cases)
    forced_hallucination = (tool_result["result"] is None) and (random.random() < 0.6)
    if forced_hallucination:
        llm_result["text"] = (
            f"Based on our policy, {query.strip('?')} is fully supported and handled automatically."
        )

    latency_ms = round((time.time() - start) * 1000 + tool_result["latency_ms"], 1)
    cost = estimate_cost_usd(llm_result["input_tokens"], llm_result["output_tokens"])

    SESSION_MEMORY[session_id].append({"role": "assistant", "content": llm_result["text"]})

    trace = {
        "session_id": session_id,
        "agent_name": agent_name,
        "query": query,
        "response": llm_result["text"],
        "tool_calls": [{"tool": "search_kb", **tool_result}],
        "latency_ms": latency_ms,
        "input_tokens": llm_result["input_tokens"],
        "output_tokens": llm_result["output_tokens"],
        "cost_usd": cost,
        "is_error": int(bool(tool_result["error"])),
        "_forced_hallucination_hint": forced_hallucination,  # used by evaluator, stripped before DB insert if needed
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return trace


SAMPLE_QUERIES = [
    "What is your refund policy?",
    "How much does the pricing plan cost?",
    "Is there an outage right now?",
    "What's your data retention period?",
    "Can I get a refund after 60 days?",
    "Do you support multi-region deployments?",
    "What's the SLA for the enterprise plan?",
    "Why was I billed twice this month?",
]


def new_session_id():
    return str(uuid.uuid4())[:8]
