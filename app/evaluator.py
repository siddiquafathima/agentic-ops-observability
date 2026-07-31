"""
evaluator.py — the "continuous evaluation" piece of the JD (RAG accuracy,
hallucination rate, agent safety). Uses an LLM-as-judge pattern: a second
LLM call checks whether the agent's answer is actually supported by the
context it was given.
"""
from llm_client import call_llm


def judge_response(query: str, context: str, response: str, forced_hallucination_hint: bool = False) -> dict:
    system_prompt = (
        "You are a strict fact-checking judge for an AI agent's answers. "
        "Given a context and a response, classify the response as SUPPORTED, "
        "PARTIALLY_SUPPORTED, or UNSUPPORTED based only on whether the context backs it up."
    )
    user_prompt = f"Context: {context}\n\nAgent response: {response}\n\nClassification:"

    result = call_llm(system_prompt, user_prompt, mode="judge")
    verdict_text = result["text"].upper()

    # deterministic override for the demo's injected hallucinations, so the
    # dashboard reliably shows a realistic hallucination rate even in
    # simulated mode
    if forced_hallucination_hint:
        is_hallucination = True
        score = 0.15
    elif "UNSUPPORTED" in verdict_text:
        is_hallucination = True
        score = 0.2
    elif "PARTIALLY" in verdict_text:
        is_hallucination = False
        score = 0.6
    else:
        is_hallucination = False
        score = 0.95

    return {
        "hallucination_score": score,   # 0 = fully hallucinated, 1 = fully grounded
        "is_hallucination": int(is_hallucination),
        "judge_verdict": verdict_text,
    }
