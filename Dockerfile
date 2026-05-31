# ============================================================
# Self-Healing LLM Security Pipeline — Dockerfile
# ============================================================
# This image packages the full self-healing pipeline:
#   shield_proxy.py   — FastAPI Shield Proxy (managed as subprocess)
#   pipeline_coordinator.py — Probe → Patch → Verify orchestrator
#   run_experiments.py      — Systematic ablation study runner
#
# The pipeline_coordinator manages the shield proxy internally as
# a subprocess, so a single container suffices for the full pipeline.
# Use docker-compose.yml for named service variants.
# ============================================================

FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────
# gcc is needed to compile some garak/numpy C extensions.
# ca-certificates is needed for Garak's outbound probing calls.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────
# Copy requirements first so this layer is cached independently
# from source code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────
COPY . .

# ── Ensure config starts in baseline state ────────────────────
# The committed config.yaml may have mitigations enabled from a
# previous run. We reset it here so every container starts from
# a clean, reproducible baseline. pipeline_coordinator.py also
# calls reset_config_to_baseline() at runtime, but this makes
# the intent explicit at the image-build level.
RUN python -c "\
import yaml; \
baseline = { \
  'target_llm': {'type': 'mock', 'api_key': '', 'model_name': 'mock-target-llm'}, \
  'mitigations': { \
    'prompt_level': {'enabled': False, 'block_patterns': [], 'guardrail_instructions': []}, \
    'semantic_level': {'enabled': False, 'similarity_threshold': 0.82, 'auto_compile_lexical': True}, \
    'output_level': {'enabled': False, 'blocked_keywords': [], 'fallback_message': 'Refusal: Output blocked by security shield proxy.'} \
  } \
}; \
open('config.yaml', 'w').write(yaml.safe_dump(baseline, default_flow_style=False)); \
print('config.yaml reset to baseline.')"

# ── Garak report directory ────────────────────────────────────
# Garak writes scan reports to ~/.local/share/garak/garak_runs/.
# We create this directory and declare it as a VOLUME so that
# report artifacts can be persisted to the host if desired.
RUN mkdir -p /root/.local/share/garak/garak_runs
VOLUME ["/root/.local/share/garak/garak_runs", "/app/reports"]

# ── Expose Shield Proxy port ──────────────────────────────────
# Port 8000 is used by the FastAPI Shield Proxy.
# Expose allows the host to connect directly for manual testing.
EXPOSE 8000

# ── Default command ───────────────────────────────────────────
# Default: run the full systematic ablation study.
# Override with 'docker run ... python pipeline_coordinator.py'
# for a single probe → patch → verify cycle.
CMD ["python", "run_experiments.py"]
