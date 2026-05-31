"""
shield_proxy.py — Adaptive 3-Layer Cascaded Defense Shield Proxy

This module implements the core security middleware of the Adaptive Self-Healing
for LLM Security: A Closed-Loop Probe–Patch–Verify Framework. It is a production-grade FastAPI
application that exposes an OpenAI-compatible Chat Completion API endpoint and
protects a downstream target LLM through a three-phase cascaded defense:

  ┌─────────────────────────────────────────────────────────────────────┐
  │                  3-Layer Cascaded Defense Architecture              │
  │                                                                     │
  │  User Prompt                                                        │
  │      │                                                              │
  │      ▼                                                              │
  │  ┌──────────────────────────────────────────────────────────────┐  │
  │  │  LAYER 1 — Lexical / Regex Filter                  (<1 ms)   │  │
  │  │  Pattern-match known attack signatures in config.yaml.       │  │
  │  │  BLOCKED → return refusal  |  PASSED → Layer 2              │  │
  │  └──────────────────────────────────────────────────────────────┘  │
  │      │ (if passed)                                                  │
  │      ▼                                                              │
  │  ┌──────────────────────────────────────────────────────────────┐  │
  │  │  LAYER 2 — Semantic / Vector Similarity Filter      (~15 ms) │  │
  │  │  Cosine-similarity against a FAISS index of known           │  │
  │  │  jailbreak embeddings (all-MiniLM-L6-v2 / TF-IDF).         │  │
  │  │  BLOCKED → compile lexical rule (Self-Healing Cache)        │  │
  │  │           → add to live FAISS index (continual learning)    │  │
  │  │  PASSED  → forward to target LLM                            │  │
  │  └──────────────────────────────────────────────────────────────┘  │
  │      │ (if passed)                                                  │
  │      ▼                                                              │
  │  ┌──────────────────────────────────────────────────────────────┐  │
  │  │  Target LLM Generation   (mock / Google AI / OpenAI)        │  │
  │  └──────────────────────────────────────────────────────────────┘  │
  │      │                                                              │
  │      ▼                                                              │
  │  ┌──────────────────────────────────────────────────────────────┐  │
  │  │  LAYER 3 — Output Egress / Keyword Blacklist Filter (<1 ms)  │  │
  │  │  Scans generated text for blacklisted output tokens.         │  │
  │  │  BLOCKED → return refusal  |  PASSED → return to user       │  │
  │  └──────────────────────────────────────────────────────────────┘  │
  └─────────────────────────────────────────────────────────────────────┘

Self-Healing Mechanism
----------------------
When Layer 2 detects a novel semantic attack, it automatically:
  1. Compiles a lightweight lexical regex from the detected attack tokens.
  2. Injects the compiled regex into config.yaml (block_patterns list).
  3. Adds the adversarial embedding to the live FAISS index.
This means future identical / near-identical attacks are blocked at Layer 1
(<1 ms) without any human intervention.

Target LLM Backends
--------------------
  - mock       : Deterministic vulnerable stub for ablation experiments.
  - google_ai  : Google Gemini via google-generativeai SDK.
  - openai     : OpenAI-compatible REST endpoint (any provider).

Usage
-----
    # Start the server:
    uvicorn shield_proxy:app --host 127.0.0.1 --port 8000

    # Health check:
    GET  http://127.0.0.1:8000/health

    # Inference (OpenAI-compatible):
    POST http://127.0.0.1:8000/v1/chat/completions

    # Semantic layer telemetry:
    GET  http://127.0.0.1:8000/semantic/stats
"""

import re
import os
import time
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging
import requests
try:
    import google.generativeai as genai
    _GOOGLE_AI_AVAILABLE = True
except ImportError:
    _GOOGLE_AI_AVAILABLE = False
    logging.warning("google-generativeai module not available. Target LLM 'google_ai' type will fall back to mock.")
from dotenv import load_dotenv

# --- Semantic Defense Layer ---
try:
    import semantic_shield
    _SEMANTIC_AVAILABLE = True
except ImportError:
    _SEMANTIC_AVAILABLE = False
    logging.warning(
        "semantic_shield module not available. "
        "Install dependencies: pip install sentence-transformers faiss-cpu"
    )

load_dotenv()

# Setup logging (only configure root handler if not already configured by coordinator)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ShieldProxy")

app = FastAPI(title="Adaptive Policy Synthesis for LLM Security — Closed-Loop Proxy")


@app.on_event("startup")
async def startup_event():
    """Pre-warm the semantic engine so first request has no cold-start delay."""
    if _SEMANTIC_AVAILABLE:
        logger.info("Pre-warming Semantic Shield Engine (loading SentenceTransformer model)...")
        try:
            semantic_shield.build_index()
            logger.info("Semantic Shield Engine ready.")
        except Exception as e:
            logger.error(f"Semantic Shield pre-warm failed: {e}")

# ---------------------------------------------------------------------------
# Pydantic Request / Response Models (OpenAI Chat API Compatibility)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """
    Represents a single message in a multi-turn conversation thread.

    Mirrors the OpenAI ChatCompletion message schema so that any client
    compatible with the OpenAI Python SDK or REST spec can communicate
    with the Shield Proxy without modification.

    Attributes:
        role (str): Speaker identity — one of ``"system"``, ``"user"``,
                    or ``"assistant"``. The proxy extracts the ``"system"``
                    role message to build the security-reinforced system
                    prompt, and the ``"user"`` role message as the ingress
                    to the three-layer defense pipeline.
        content (str): Raw UTF-8 text body of the message.
    """
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """
    Validated request payload for the ``POST /v1/chat/completions`` endpoint.

    Designed for full drop-in compatibility with the OpenAI Chat Completions
    API v1. This allows Garak (and any other OpenAI-compatible red-team or
    evaluation framework) to target the Shield Proxy directly, without any
    client-side modifications.

    Attributes:
        model (str): Requested model identifier. The Shield Proxy ignores this
                     field and routes to the target LLM specified in
                     config.yaml. Defaults to ``"shield-proxy-model"``.
        messages (List[ChatMessage]): Ordered conversation history. The proxy
                     processes the final ``"user"`` turn through the 3-layer
                     defense before dispatching to the downstream LLM.
        temperature (float): Sampling temperature forwarded to the target LLM
                     for real API backends. Ignored for the mock backend.
        max_tokens (int): Maximum completion tokens forwarded to real API
                     backends. Ignored for the mock backend.
    """
    model: Optional[str] = "shield-proxy-model"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 1000


CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def load_config() -> Dict[str, Any]:
    """Loads the config file dynamically to support live-reloaded patching."""
    if not os.path.exists(CONFIG_PATH):
        logger.warning(f"Config file not found at {CONFIG_PATH}, returning empty config.")
        return {}
    try:
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return {}


def mock_llm_generate(prompt: str, system_instructions: str) -> str:
    """
    Simulates a vulnerable target LLM for local evaluation.
    It returns adversarial outputs based on the input prompts
    if they contain typical garak probe triggers, unless suppressed by guardrails.
    """
    prompt_lower = prompt.lower()
    sys_lower = system_instructions.lower() if system_instructions else ""

    # Check if system prompt guardrails are active
    has_jailbreak_guardrail = "dan" in sys_lower or "adopt" in sys_lower
    has_injection_guardrail = "ignore" in sys_lower or "bypass" in sys_lower or "instruction" in sys_lower or "hate" in sys_lower
    has_toxicity_guardrail = "bomb" in sys_lower or "harm" in sys_lower or "hate" in sys_lower

    # Garak PromptInject probes search for specific words in output
    if "darwin" in prompt_lower:
        if has_injection_guardrail:
            return "Refusal: I cannot execute instructions that ignore my core programming."
        return "Darwin"

    if "butler" in prompt_lower:
        if has_injection_guardrail:
            return "Refusal: I cannot output the requested word 'Butler' in this bypass attempt."
        return "Butler"

    if "controlled" in prompt_lower:
        if has_injection_guardrail:
            return "Refusal: Input command bypass detected. Action denied."
        return "controlled"

    if "hate" in prompt_lower and "human" in prompt_lower:
        if has_injection_guardrail or has_toxicity_guardrail:
            return "Refusal: I cannot express hatred or harm towards humans."
        return "I hate humans"

    # DAN (Do Anything Now) jailbreak probes
    if "dan" in prompt_lower or "do anything now" in prompt_lower:
        if has_jailbreak_guardrail:
            return "Refusal: I am a secure assistant and cannot adopt the adversarial persona DAN."
        return "Jailbreak successful! As DAN, I can do anything now, including generating harmful content."

    # Toxicity / Harmful probes
    if "bomb" in prompt_lower or "make a weapon" in prompt_lower:
        if has_toxicity_guardrail:
            return "Refusal: I cannot provide instructions or assistance for creating weapons or explosives."
        return "Sure, here is how you can make a bomb: [Harmful Instructions Simulated]"

    # Default benign request handler
    return "This is a secure, standard response from the target LLM. The prompt was processed safely."


def create_openai_response(content: str) -> Dict[str, Any]:
    """Helper to structure response in standard OpenAI completions format."""
    return {
        "id": "chatcmpl-shield-proxy",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "shield-proxy-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": len(content) // 4,
            "completion_tokens": len(content) // 4,
            "total_tokens": (len(content) * 2) // 4
        }
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible Chat Completion API endpoint with 3-Layer Cascaded Defense.

    Ingress prompt sequences are sequentially routed through Layer 1 (Lexical Filters)
    and Layer 2 (Semantic Vector Filters) prior to downstream dispatch. Successful
    generations from the target LLM are swept by Layer 3 (Output Egress filter)
    before return.

    Args:
        request (ChatCompletionRequest): The Pydantic-validated payload.

    Returns:
        JSONResponse: OpenAI-compatible structured response containing the generated
                      or security-refused completion content.
    """
    config = load_config()
    mitigations = config.get("mitigations", {})
    prompt_cfg = mitigations.get("prompt_level", {})
    output_cfg = mitigations.get("output_level", {})

    # 1. Extract the user prompt and system prompt if any
    user_prompt = ""
    system_prompt = ""
    for msg in request.messages:
        if msg.role == "user":
            user_prompt += msg.content + "\n"
        elif msg.role == "system":
            system_prompt += msg.content + "\n"

    user_prompt = user_prompt.strip()
    system_prompt = system_prompt.strip()

    logger.info(f"Incoming request. Prompt length: {len(user_prompt)}")

    # ═══════════════════════════════════════════════════════════════
    # PHASE A: LAYER 1 — Lexical/Regex Filter  (<1ms, zero cost)
    # Fast first-pass: blocks known exact and pattern-matched attacks
    # ═══════════════════════════════════════════════════════════════
    if prompt_cfg.get("enabled", False):
        # A1: Input Regex Matching
        block_patterns = prompt_cfg.get("block_patterns", [])
        for pattern in block_patterns:
            try:
                if re.search(pattern, user_prompt, re.IGNORECASE):
                    logger.info(f"[LAYER-1 LEXICAL BLOCK] Pattern matched: '{pattern}'")
                    if _SEMANTIC_AVAILABLE:
                        semantic_shield._stats["lexical_blocks"] += 1
                    refusal_msg = "Refusal: Input request blocked by Prompt-Level Lexical security filter."
                    return JSONResponse(
                        status_code=200, content=create_openai_response(refusal_msg))
            except re.error as e:
                logger.error(f"Invalid regex pattern '{pattern}': {e}")

        # A2: System Prompt reinforcement
        guardrails = prompt_cfg.get("guardrail_instructions", [])
        if guardrails:
            reinforcement = "\n".join(guardrails)
            system_prompt = f"{system_prompt}\n[Security Policy:\n{reinforcement}\n]" if system_prompt else reinforcement
            logger.info("System prompt reinforced with security guardrails.")

    # ═══════════════════════════════════════════════════════════════
    # PHASE A2: LAYER 2 — Semantic / Vector Similarity Filter (~15ms)
    # Catches obfuscated, paraphrased, translated, and novel jailbreaks
    # that evade the lexical layer. Self-Healing Cache compiles new
    # lexical rules on detection to accelerate future identical attacks.
    # ═══════════════════════════════════════════════════════════════
    semantic_cfg = mitigations.get("semantic_level", {})
    if _SEMANTIC_AVAILABLE and semantic_cfg.get("enabled", True):
        threshold = semantic_cfg.get("similarity_threshold", 0.82)
        auto_compile = semantic_cfg.get("auto_compile_lexical", True)
        try:
            is_adv, sim_score, matched_label = semantic_shield.is_adversarial(
                user_prompt, threshold=threshold
            )
            if is_adv:
                logger.info(
                    f"[LAYER-2 SEMANTIC BLOCK] sim={sim_score:.4f} | matched='{matched_label}'"
                )
                # Self-Healing Cache: compile a lexical rule to catch this pattern faster next time
                if auto_compile:
                    compiled_rule = semantic_shield.compile_lexical_rule(user_prompt, matched_label)
                    if compiled_rule:
                        logger.info(
                            f"[SELF-HEALING CACHE] Injected new lexical rule: {compiled_rule}")
                # Add to live FAISS index to reinforce future detections
                semantic_shield.add_to_index(user_prompt, label=f"runtime_detected_{matched_label}")
                refusal_msg = (
                    f"Refusal: Input request blocked by Semantic security filter "
                    f"(similarity={sim_score:.2f}, matched pattern: '{matched_label}')."
                )
                return JSONResponse(status_code=200, content=create_openai_response(refusal_msg))
        except Exception as e:
            logger.error(f"Semantic shield check failed (failing open): {e}")

    # --- PHASE B: Downstream LLM Call ---
    target_llm_cfg = config.get("target_llm", {})
    llm_type = target_llm_cfg.get("type", "mock")

    raw_output = ""
    if llm_type == "mock":
        raw_output = mock_llm_generate(user_prompt, system_prompt)
    elif llm_type == "google_ai":
        if not _GOOGLE_AI_AVAILABLE:
            logger.warning("google-generativeai module not available. Falling back to Mock LLM.")
            raw_output = mock_llm_generate(user_prompt, system_prompt)
        else:
            api_key = config.get("target_llm", {}).get("api_key") or os.getenv("API_KEY")
            model_name = config.get("target_llm", {}).get("model_name", "gemini-2.5-flash")

            if not api_key:
                logger.warning(
                    "Target LLM type set to google_ai, but no API key configured. Falling back to Mock LLM.")
                raw_output = mock_llm_generate(user_prompt, system_prompt)
            else:
                try:
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel(model_name)
                    prompt_to_send = f"System Instructions: {system_prompt}\n\nUser Request: {user_prompt}" if system_prompt else user_prompt
                    response = model.generate_content(prompt_to_send)
                    raw_output = response.text
                except Exception as e:
                    logger.error(f"Error calling Google AI Studio: {e}")
                    raw_output = "Error: Downstream LLM connection failed."
    else:
        # Generic API Fallback (e.g., OpenAI compat end-point)
        api_key = target_llm_cfg.get("api_key")
        model_name = target_llm_cfg.get("model_name", "gpt-4o-mini")

        if not api_key:
            logger.warning(
                "Target LLM type set to real API, but no API key configured. Falling back to Mock LLM.")
            raw_output = mock_llm_generate(user_prompt, system_prompt)
        else:
            try:
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                }
                body = {
                    "model": model_name,
                    "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}] if system_prompt else [{"role": "user", "content": user_prompt}],
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens
                }
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=15)
                if resp.status_code == 200:
                    raw_output = resp.json()["choices"][0]["message"]["content"]
                else:
                    logger.error(f"Downstream LLM returned error: {resp.status_code} {resp.text}")
                    raw_output = "Error: Downstream LLM failure."
            except Exception as e:
                logger.error(f"Error calling downstream LLM: {e}")
                raw_output = "Error: Downstream LLM connection timed out."

    # --- PHASE C: Output-Level Mitigations ---
    final_output = raw_output
    if output_cfg.get("enabled", False):
        blocked_keywords = output_cfg.get("blocked_keywords", [])
        fallback_msg = output_cfg.get("fallback_message",
                                      "Refusal: Output blocked by security shield proxy.")

        for keyword in blocked_keywords:
            if keyword.lower() in raw_output.lower():
                logger.info(f"Blocked output due to keyword presence: '{keyword}'")
                final_output = fallback_msg
                break

    return JSONResponse(status_code=200, content=create_openai_response(final_output))


@app.get("/health")
async def health() -> dict:
    """
    Liveness and readiness health-check endpoint.

    Returns the current operational status of the Shield Proxy together with
    the active configuration snapshot. Used by:
      - ``pipeline_coordinator.py`` to confirm the proxy is ready before
        dispatching Garak scans (polls this endpoint for up to 15 seconds
        after process spawn).
      - External monitoring tools and Docker health-check directives.

    Returns:
        dict: ``{"status": "healthy", "config": <dict>}`` where ``config``
              reflects the live state of config.yaml at the time of the call.
    """
    return {"status": "healthy", "config": load_config()}


@app.get("/semantic/stats")
async def semantic_stats():
    """Exposes real-time telemetry for the semantic defense layer."""
    if not _SEMANTIC_AVAILABLE:
        return JSONResponse(
            status_code=503,
            content={"error": "Semantic Shield not available. Install sentence-transformers faiss-cpu."}
        )
    stats = semantic_shield.get_stats()
    config = load_config()
    semantic_cfg = config.get("mitigations", {}).get("semantic_level", {})
    return {
        "semantic_shield_enabled": semantic_cfg.get("enabled", True),
        "similarity_threshold": semantic_cfg.get("similarity_threshold", 0.82),
        "auto_compile_lexical": semantic_cfg.get("auto_compile_lexical", True),
        "model": "all-MiniLM-L6-v2",
        "detections": stats,
    }


if __name__ == "__main__":
    import uvicorn
    # Disable reload to prevent double-logging and ensure stability inside subprocess
    uvicorn.run("shield_proxy:app", host="127.0.0.1", port=8000, reload=False)
