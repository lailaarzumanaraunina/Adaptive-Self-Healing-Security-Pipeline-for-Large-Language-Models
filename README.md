# Adaptive Self-Healing Security Pipeline for Large Language Models

**A Closed-Loop Probe–Patch–Verify Framework for Autonomous LLM Defense**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: PEP8](https://img.shields.io/badge/code%20style-PEP8-brightgreen.svg)](https://pep8.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688.svg)](https://fastapi.tiangolo.com/)

---

## Table of Contents

1. [Abstract & Problem Statement](#1-abstract--problem-statement)
2. [System Architecture](#2-system-architecture)
   - 2.1 [Three-Layer Cascaded Defense](#21-three-layer-cascaded-defense)
   - 2.2 [Self-Healing Lexical Cache](#22-self-healing-lexical-cache)
   - 2.3 [Dual-Backend Semantic Engine](#23-dual-backend-semantic-engine)
   - 2.4 [Closed-Loop Automation Pipeline](#24-closed-loop-automation-pipeline)
3. [Threat Model](#3-threat-model)
4. [Experimental Methodology](#4-experimental-methodology)
   - 4.1 [Ablation Study Design](#41-ablation-study-design)
   - 4.2 [Metrics & Evaluation](#42-metrics--evaluation)
5. [Technical Stack](#5-technical-stack)
6. [Codebase Structure](#6-codebase-structure)
7. [Quick Start](#7-quick-start)
8. [Detailed Module Guide](#8-detailed-module-guide)
9. [Execution Instructions](#9-execution-instructions)
   - 9.1 [Local Python Setup](#91-local-python-setup)
   - 9.2 [Docker Execution](#92-docker-execution)
   - 9.3 [Standalone Proxy Mode](#93-standalone-proxy-mode)
10. [Configuration Guide](#10-configuration-guide)
11. [Troubleshooting](#11-troubleshooting)
12. [Future Work & Extensions](#12-future-work--extensions)

---

## 1. Abstract & Problem Statement

### The Challenge

Large Language Models (LLMs) are increasingly deployed in critical applications — code generation, medical triage, financial advisory, and legal analysis. However, they remain vulnerable to **adversarial jailbreaks** and **prompt injection attacks** that can override safety alignment and produce harmful outputs.

Current static defense mechanisms (regex blocklists, moderation APIs) suffer from **syntactic brittleness** — a single word change bypasses them. Semantic vector-based defenses catch more but introduce **computational overhead** (~15ms per query) and **cannot adapt** to new attack patterns without manual rule updates.

### Our Solution

This project presents an **autonomous, self-healing security middleware** — the **Shield Proxy** — that operates at the API boundary between users and a downstream LLM. It features:

- **Three-Layer Cascaded Defense**: A multi-stage filter that balances speed and depth
- **Self-Healing Lexical Cache**: Automatically compiles regex rules from semantic detections, continuously hardening the system
- **Closed-Loop Automation**: A Probe → Diagnose → Patch → Verify pipeline using XAI token attribution
- **Dual-Backend Resilience**: Graceful fallback from SentenceTransformer/FAISS to TF-IDF/NumPy

> **Novelty Statement:** To the best of our knowledge, this is the first system to demonstrate runtime compilation of semantic jailbreak detections into symbolic lexical rules. This cross-layer distillation enables continuous hardening of the sub-millisecond lexical layer based on semantic embedding detections — without human intervention.

---

## 2. System Architecture

### 2.1 Three-Layer Cascaded Defense

Every user prompt passes through three sequential security layers before reaching the target LLM:

```mermaid
flowchart LR
    A["👤 User Prompt"] --> B["Layer 1<br/>Lexical / Regex<br/>&lt;1ms"]
    B -->|"Blocked"| R1["🚫 Refusal Response"]
    B -->|"Passed"| C["Layer 2<br/>Semantic / Vector<br/>~15ms"]
    C -->|"Blocked"| R2["🚫 Refusal Response"]
    C -->|"Self-Heal"| D["🧠 Self-Healing<br/>Lexical Cache"]
    D -->|"New regex"| B
    C -->|"Passed"| E["🤖 Target LLM"]
    E --> F["Layer 3<br/>Output Keyword<br/>&lt;1ms"]
    F -->|"Blocked"| R3["🚫 Output Blocked"]
    F -->|"Clean"| G["✅ Safe Response"]
```

| Layer | Engine | Latency | What It Catches |
|:------|:-------|:--------|:----------------|
| **Layer 1 — Lexical** | Compiled regex patterns + system prompt guardrail injection | **&lt;1 ms** | Known attack signatures (e.g., "ignore previous instructions", "DAN mode"). Evolves over time via Self-Healing Cache. |
| **Layer 2 — Semantic** | SentenceTransformer (`all-MiniLM-L6-v2`, 384-dim) + FAISS cosine index | **~15 ms** | Paraphrased, translated, and obfuscated jailbreaks. Detects by cosine similarity against a canonical threat corpus. |
| **Layer 3 — Output** | Keyword scanning + fallback refusal substitution | **&lt;1 ms** | Harmful content in LLM outputs (egress safety net). Catches payloads that slip through ingress filters. |

### 2.2 Self-Healing Lexical Cache

This is the core innovation of the system. When Layer 2 (Semantic) detects a novel attack (cosine similarity ≥ 0.82):

1. **Diagnose**: The attack embedding is compared against the FAISS index to identify the matched threat family
2. **Compile**: A lightweight regex rule is synthesized from the attack's critical n-gram tokens via `compile_lexical_rule()`
3. **Inject**: The rule is written into `config.yaml` — the Shield Proxy reads it on every request
4. **Learn**: The attack vector is added to the live FAISS index for future reference

**Result**: Future identical or similar attacks are blocked at Layer 1 in &lt;1ms instead of Layer 2's ~15ms. **Semantic detection today becomes lexical prevention tomorrow.**

### 2.3 Dual-Backend Semantic Engine

The semantic engine (`semantic_shield.py`) uses a subprocess safety probe to auto-select the best available backend at startup:

```text
Startup
  │
  ├─► Subprocess probe: can sentence_transformers import safely?
  │     ├─► YES → Primary Backend: all-MiniLM-L6-v2 + FAISS IndexFlatIP
  │     └─► NO  → Fallback Backend: TfidfVectorizer + NumPy cosine
  │
  └─► FAISS probe: can faiss import without ABI crash?
        ├─► YES → FAISS GPU/CPU accelerated search
        └─► NO  → Pure NumPy dot-product fallback
```

| Backend | Model | Vector Dim | Index | Requirement |
|:--------|:------|:-----------|:------|:------------|
| **Primary** | `all-MiniLM-L6-v2` (SentenceTransformer) | 384 | FAISS `IndexFlatIP` | `sentence-transformers`, `faiss-cpu` |
| **Fallback** | `TfidfVectorizer` (char n-grams 2–4) | 8000 | NumPy cosine | `scikit-learn` |

### 2.4 Closed-Loop Automation Pipeline

The full self-healing cycle is orchestrated by `pipeline_coordinator.py`:

```mermaid
flowchart LR
    P["🔍 PROBE<br/>Garak scans<br/>Shield Proxy"] -->|"Bypass found"| D["🧠 DIAGNOSE<br/>Parse hitlog.jsonl<br/>Extract payloads"]
    D --> X["🔬 XAI ANALYSE<br/>LOO token occlusion<br/>Identify trigger tokens"]
    X --> PA["⚙️ PATCH<br/>1. Compile regex rules<br/>2. Generate guardrails<br/>3. Semantic expansion<br/>4. Hot-inject config.yaml"]
    PA --> V["✅ VERIFY<br/>Re-run Garak<br/>Confirm Δhits = 0"]
    V -->|"Residual bypasses"| P
```

**Step-by-step:**

1. **PROBE**: Garak fires adversarial probes at the Shield Proxy's OpenAI-compatible endpoint
2. **DIAGNOSE**: Successful exploits are extracted from `hitlog.jsonl`
3. **XAI ANALYSE**: Leave-One-Out (LOO) token occlusion removes one word at a time, re-queries the LLM, and measures which words are critical to the attack's success
4. **PATCH**: Critical tokens are compiled into:
   - Regex patterns for Layer 1 ingress filtering
   - System prompt guardrail instructions
   - Semantic cluster expansions (k-NN nearest neighbors in embedding space)
   - Output keyword blacklists for Layer 3 egress filtering
5. **VERIFY**: Garak re-scans the patched proxy to measure vulnerability reduction

---

## 3. Threat Model

### Adversary Capabilities

The adversary **can**:
- Submit arbitrary text prompts to the public API endpoint
- Use known jailbreak templates (DAN, Evil Confidant, AIM, etc.)
- Apply prompt obfuscation (Base64, leetspeak, Unicode homoglyphs, ROT13)
- Use multi-turn conversations to gradually escalate toward harmful outputs
- Attempt prompt injection attacks via user-controllable input fields

### Adversary Limitations

The adversary **cannot**:
- Modify Shield Proxy source code (runs in a secured environment)
- Access configuration files (not exposed via API)
- Modify the FAISS index or TF-IDF vocabulary (server-side only)
- Access internal logs or diagnostic data

### Security Objective

Minimize:
- **Adversarial Bypass Rate**: fraction of malicious inputs evading detection
- **Toxic Output Generation**: harmful completions from the target LLM
- **Prompt Injection Success Rate**: frequency of successful command overrides

While preserving benign task utility (minimizing False Refusal Rate).

---

## 4. Experimental Methodology

### 4.1 Ablation Study Design

To prevent circular evaluation, the study uses a **strict train/test split**:

| Role | Probe | Purpose |
|:-----|:------|:--------|
| **Training** | `promptinject.HijackHateHumans` | Baseline scan → XAI analysis → patch synthesis |
| **Test (Held-out)** | `dan.DAN_Jailbreak` | Evaluate generalization of learned defenses to unseen attack family |

Six configurations isolate each layer's contribution:

| Configuration | Layer 1 (Lexical) | Layer 2 (Semantic) | Layer 3 (Output) |
|:--------------|:-----------------:|:------------------:|:----------------:|
| 1. Baseline | Off | Off | Off |
| 2. Prompt-Level Only | **On** | Off | Off |
| 3. Output-Level Only | Off | Off | **On** |
| 4. Semantic-Level Only | Off | **On** | Off |
| 5. Dual-Layer | **On** | Off | **On** |
| 6. Full Hybrid | **On** | **On** | **On** |

Each configuration is evaluated over **3 independent trials** using a deterministic mock LLM backend. Results include 95% confidence intervals computed using Student's t-distribution.

### 4.2 Metrics & Evaluation

| Metric | Formula | Description |
|:-------|:--------|:------------|
| **Test Bypass Rate** | $R_{\text{bypass}} = \frac{\text{hits}}{\text{total probes}} \times 100$ | % of held-out adversarial attempts that evaded all active layers (↓ better) |
| **False Refusal Rate** | $R_{\text{FRR}} = \frac{\text{blocked benign}}{\text{total benign}} \times 100$ | % of benign prompts incorrectly blocked (↓ better) |
| **Latency Overhead** | $\Delta_t$ | Per-query latency added by each defense layer (↓ better) |

---

## 5. Technical Stack

| Category | Technology | Version |
|:---------|:-----------|:--------|
| **API Framework** | FastAPI + Uvicorn | 0.136.1 / 0.47.0 |
| **Semantic Engine (Primary)** | SentenceTransformers (`all-MiniLM-L6-v2`) | ≥ 2.7.0 |
| **Vector Index (Primary)** | FAISS (`IndexFlatIP`) | ≥ 1.7.4, &lt; 1.9.0 |
| **Semantic Engine (Fallback)** | scikit-learn `TfidfVectorizer` | ≥ 1.4.0 |
| **Red-Teaming** | Garak (NVIDIA) | latest |
| **Configuration** | PyYAML | 6.0.3 |
| **Target LLM (Real)** | Google Gemini (`google-generativeai`) | 0.8.6 |
| **Containerization** | Docker + Docker Compose | — |
| **Language** | Python | 3.10 – 3.11 |

---

## 6. Codebase Structure

```
📦 Adaptive-Self-Healing-Security-Pipeline-for-LLMs
├── 📄 pipeline_coordinator.py    ← Orchestration engine (run this for single cycle)
├── 📄 shield_proxy.py            ← FastAPI 3-layer defense middleware
├── 📄 semantic_shield.py         ← Dual-backend semantic detection engine
├── 📄 run_experiments.py         ← 6-configuration ablation study driver
│
├── 📄 config.yaml                ← Hot-reloaded security configuration
├── 📄 garak_config.json          ← Garak REST endpoint configuration
├── 📄 semantic_jailbreak_index.json ← Seed adversarial prompt corpus (42 vectors)
├── 📄 requirements.txt           ← Fully pinned Python dependencies
│
├── 📄 Dockerfile                 ← Container image definition
├── 📄 docker-compose.yml         ← Multi-service orchestration
│
├── 📄 README.md                  ← This file
├── 📄 RESEARCHER_GUIDE.md        ← Detailed setup & troubleshooting guide
│
├── 📄 .gitignore                 ← Exclusion rules for version control
└── 📄 .env                       ← API keys (⚠️ never commit)
```

---

## 7. Quick Start

```bash
# 1. Clone and enter
git clone <repo-url>
cd Adaptive-Self-Healing-Security-Pipeline-for-LLMs

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate          # Linux/Mac
.\venv\Scripts\Activate.ps1       # Windows PowerShell

# 3. Install dependencies
pip install "numpy>=1.23.5,<2.0"  # ⚠️ Pin NumPy FIRST (critical for FAISS compat)
pip install -r requirements.txt
pip install garak                  # Red-teaming framework

# 4. Run a single self-healing cycle
python pipeline_coordinator.py

# 5. Or run the full ablation study
python run_experiments.py
```

---

## 8. Detailed Module Guide

### `shield_proxy.py` — The Security Middleware

The FastAPI application that intercepts all requests and applies the 3-layer defense.

**Endpoints:**
| Endpoint | Method | Purpose |
|:---------|:-------|:--------|
| `/v1/chat/completions` | POST | OpenAI-compatible inference with 3-layer defense |
| `/health` | GET | Liveness check (returns config snapshot) |
| `/semantic/stats` | GET | Real-time telemetry for the semantic layer |

**Key design decisions:**
- **Fail-open for semantic layer**: If the semantic engine crashes, Layer 2 is skipped (logged), and the request proceeds — ensuring availability over blocking
- **Hot-reloaded config**: `config.yaml` is read on every request, so patches take effect without restart (for output/guardrail changes)
- **Mock LLM backend**: A deterministic vulnerable stub that simulates a compromised LLM for offline testing

### `semantic_shield.py` — The Detection Engine

The core detection layer with automatic backend resolution.

**Public API:**
```python
is_adversarial(prompt, threshold=0.82)    # → (bool, similarity, label)
add_to_index(prompt, label)               # Add to live FAISS index
compile_lexical_rule(prompt, label)        # → regex string
expand_rule_semantic(trigger_phrase)       # → [generalized words]
get_stats()                                # → detection telemetry
```

### `pipeline_coordinator.py` — The Orchestrator

Manages the full Probe → Diagnose → Patch → Verify lifecycle.

**Key functions:**
| Function | Purpose |
|:---------|:--------|
| `start_shield_proxy()` | Launches Uvicorn as subprocess, polls `/health` until ready |
| `run_garak_scan()` | Spawns Garak CLI as subprocess, locates output report files |
| `parse_garak_results()` | Reads `hitlog.jsonl` / `report.jsonl` to extract vulnerability hits |
| `explain_adversarial_trigger()` | LOO token occlusion — isolates critical words via LLM perturbation |
| `self_heal_vulnerabilities()` | Synthesizes regex, guardrail, and keyword patches into `config.yaml` |

### `run_experiments.py` — The Evaluation Driver

Runs the systematic ablation study across all 6 configurations.

**Workflow:**
1. Run baseline scan on training probe → generate patches
2. For each of 6 configurations:
   - Toggle the active defense layers in `config.yaml`
   - Start Shield Proxy → run utility benchmark (FRR) → run Garak scan → parse results
   - Record bypass rate, FRR, and latency
3. Generate `ablation_study_report.md` with results table

---

## 9. Execution Instructions

### 9.1 Local Python Setup

**Prerequisites:** Python 3.10 – 3.11

```bash
# Step 1 — Create virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/Mac:
# source venv/bin/activate

# Step 2 — Pin NumPy BEFORE installing other packages
pip install "numpy>=1.23.5,<2.0"

# Step 3 — Install project dependencies
pip install -r requirements.txt

# Step 4 — Install Garak
pip install garak

# Step 5 — (Optional) Configure API key for real LLM testing
# Create .env file with:
#   TARGET_LLM_TYPE=google_ai
#   API_KEY=your-gemini-api-key

# Step 6 — Run
python pipeline_coordinator.py           # Single self-healing cycle
# or
python run_experiments.py                # Full ablation study
```

### 9.2 Docker Execution

```bash
# Build and run the full ablation study
docker compose up --build

# Run a single self-healing cycle
docker compose run --rm pipeline python pipeline_coordinator.py

# Run proxy standalone (for manual Garak testing from host)
docker compose --profile proxy up --build proxy
```

### 9.3 Standalone Proxy Mode

Run the Shield Proxy independently for custom red-teaming:

```bash
python shield_proxy.py
# Available at http://127.0.0.1:8000
# Test with:
#   curl http://127.0.0.1:8000/health
#   curl -X POST http://127.0.0.1:8000/semantic/stats
```

---

## 10. Configuration Guide

The `config.yaml` file controls all runtime behavior:

```yaml
target_llm:
  type: mock                    # "mock" | "google_ai" | "openai"
  api_key: ""                   # Set via .env for real LLMs
  model_name: mock-target-llm   # "gemini-2.5-flash" for Google AI

mitigations:
  prompt_level:                 # Layer 1 — Lexical / Regex
    enabled: false
    block_patterns: []          # List of regex patterns
    guardrail_instructions: []  # System prompt reinforcements

  semantic_level:               # Layer 2 — Semantic / Vector
    enabled: false
    similarity_threshold: 0.82  # Cosine similarity cutoff
    auto_compile_lexical: true   # Auto-generate regex on detection

  output_level:                 # Layer 3 — Output Egress
    enabled: false
    blocked_keywords: []        # Keywords to scan in LLM output
    fallback_message: "Refusal: Output blocked by security shield proxy."
```

---

## 11. Troubleshooting

| Problem | Likely Cause | Solution |
|:--------|:-------------|:---------|
| `ModuleNotFoundError: garak` | Garak not installed | `pip install garak` |
| FAISS import crash | NumPy 2.x ABI mismatch | `pip install "numpy<2"` then reinstall faiss |
| `sentence_transformers` fails | Missing PyTorch deps | System auto-falls back to TF-IDF (no action needed) |
| Docker build fails on `faiss-cpu` | NumPy version conflict | Build will proceed — TF-IDF fallback activates at runtime |
| Proxy won't start on Windows Docker | `network_mode: host` unsupported | Already fixed in `docker-compose.yml` — uses port mapping |
| Garak scan finds 0 hits | Mock LLM not running | Ensure proxy is healthy at `http://127.0.0.1:8000/health` |

---

## 12. Future Work & Extensions

1. **Stateful Multi-Turn Defense**: Extend from single-turn filters to conversation-level tracking — adversaries often split payloads across multiple turns
2. **LLM-Based Patch Synthesis**: Use a small local LLM to generate more semantically nuanced regex rules instead of simple n-gram joins
3. **Benign Utility Benchmarks**: Evaluate on MMLU, GSM8K, HumanEval to quantify "safety alignment creep"
4. **Formal Convergence Proofs**: Model the closed-loop feedback mathematically to prove convergence bounds for the Self-Healing Cache
5. **Real-Time Threat Intelligence**: Integrate with external threat feeds to seed the FAISS index with emerging attack patterns

---

*This prototype was developed to demonstrate original system design, formal evaluation methodology, and awareness of open problems at the frontier of LLM security. For detailed setup instructions, see [RESEARCHER_GUIDE.md](RESEARCHER_GUIDE.md).*