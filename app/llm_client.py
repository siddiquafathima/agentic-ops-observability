"""
llm_client.py — single wrapper around the LLM calls used across the platform:
  1. the agents themselves (answering user queries)
  2. the hallucination judge
  3. the AI root-cause-analysis (RCA) engine

Design choice (this matters for the JD): the platform must keep working even
if the LLM API is down/rate-limited/no key is set — an observability tool
that crashes when the thing it's observing has an outage is a bad observability
tool. So every call degrades gracefully to a deterministic simulated response.

To use a REAL model: set NVIDIA_API_KEY (build.nvidia.com, free tier) or
OPENAI_API_KEY in a .env file. Works with any OpenAI-compatible chat endpoint.
"""
import os
import time
import random
import requests
from dotenv import load_dotenv

# .env lives in the project ROOT (one level above this app/ folder), and uvicorn
# is normally run from inside app/, so load_dotenv() with no args wouldn't find it.
_ENV_PATH = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(dotenv_path=_ENV_PATH)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


def _real_call(system_prompt, user_prompt, model_hint="general"):
    if NVIDIA_API_KEY:
        url, key, model = NVIDIA_URL, NVIDIA_API_KEY, "meta/llama-3.1-8b-instruct"
    elif OPENAI_API_KEY:
        url, key, model = OPENAI_URL, OPENAI_API_KEY, "gpt-4o-mini"
    else:
        return None

    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 400,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {
            "text": text,
            "input_tokens": usage.get("prompt_tokens", len(user_prompt.split())),
            "output_tokens": usage.get("completion_tokens", len(text.split())),
            "source": "live_api",
        }
    except Exception as e:
        print(f"[llm_client] live API call failed, falling back to simulation: {e}")
        return None


def call_llm(system_prompt: str, user_prompt: str, mode="agent", incident_type: str = None):
    """
    mode: 'agent' | 'judge' | 'rca' — only affects the simulated fallback content.
    incident_type: for mode='rca' only — the exact incident type string (e.g.
        'HALLUCINATION_SPIKE'), used to pick the right simulated diagnosis.
        Passed explicitly rather than parsed from the prompt, since the prompt
        also contains per-trace fields like "hallucination=False" that would
        otherwise cause false keyword matches.
    Returns dict: {text, input_tokens, output_tokens, source}
    """
    real = _real_call(system_prompt, user_prompt)
    if real:
        return real

    # ---- simulated fallback (deterministic-ish, still "feels" real) ----
    time.sleep(random.uniform(0.05, 0.2))  # mimic network latency
    input_tokens = max(20, len(user_prompt.split()) + len(system_prompt.split()))

    if mode == "judge":
        text = random.choice([
            "SUPPORTED — the response is grounded in the provided context.",
            "SUPPORTED — matches source facts closely.",
            "UNSUPPORTED — the response includes a claim not present in the retrieved context.",
            "PARTIALLY_SUPPORTED — one figure in the response could not be verified against context.",
        ])
    elif mode == "rca":
        itype = (incident_type or "").upper()
        if "HALLUCINATION" in itype:
            text = (
                "Root cause: the agent answers confidently even when the knowledge-base tool "
                "returns no matching document, instead of saying it doesn't know. This happens "
                "most often on out-of-scope questions (e.g. refund exceptions, SLA edge cases) "
                "that aren't covered in the current KB. Business impact: customers receive "
                "confident but false policy answers, risking support escalations and trust loss. "
                "Recommended fix: add a 'no-context-found' guardrail that forces an 'I'm not sure, "
                "let me check' response instead of guessing, and expand KB coverage for the "
                "top uncovered query patterns."
            )
        elif "LATENCY" in itype:
            text = (
                "Root cause: elevated latency correlates with a spike in tool-call retries on the "
                "knowledge-base search step, likely due to a slow upstream vector DB query. "
                "Business impact: increases average handling time and token cost per session. "
                "Recommended fix: add a timeout + cache layer on the retrieval tool, and set a "
                "circuit breaker so the agent falls back to a cached answer after 2 failed retries."
            )
        elif "TOOL_ERROR" in itype or "ERROR" in itype:
            text = (
                "Root cause: intermittent tool-call failures on the knowledge-base search step, "
                "consistent with transient upstream errors (timeouts or malformed queries) rather "
                "than a full outage. Business impact: a subset of user queries silently fail to "
                "retrieve context, forcing the agent to answer blind. Recommended fix: add "
                "automatic retry-with-backoff on tool calls, alert if error rate crosses 8% for "
                "more than 5 minutes, and log failed queries separately for pattern analysis."
            )
        elif "COST" in itype:
            text = (
                "Root cause: cumulative token cost is rising faster than request volume, "
                "suggesting responses are growing longer or retries are duplicating LLM calls. "
                "Business impact: directly increases the per-session API spend and, if "
                "unaddressed, monthly infrastructure cost. Recommended fix: cap max output "
                "tokens per response, deduplicate retried calls, and set a per-session cost "
                "budget alert."
            )
        else:
            text = (
                "Root cause analysis inconclusive from available trace data. Recommended next "
                "step: capture additional context (full prompt, tool call history) for this "
                "incident and re-run analysis."
            )

    else:
        text = "Simulated agent response for demo purposes."

    output_tokens = max(15, len(text.split()))
    return {"text": text, "input_tokens": input_tokens, "output_tokens": output_tokens, "source": "simulated"}


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    # blended small-model pricing assumption, adjust to your real model's pricing
    input_rate = 0.15 / 1_000_000   # $ per input token
    output_rate = 0.60 / 1_000_000  # $ per output token
    return round(input_tokens * input_rate + output_tokens * output_rate, 8)
