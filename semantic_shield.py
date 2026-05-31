"""
semantic_shield.py — Hybrid Semantic Defense Layer (Dual-Backend)

State-of-the-art semantic jailbreak detection using a dual-backend design:

  PRIMARY backend (when sentence-transformers is available):
    - SentenceTransformer (all-MiniLM-L6-v2): 80MB, best-in-class speed/accuracy
    - FAISS FlatIP index: Exact cosine similarity search in <1ms for <10K vectors

  FALLBACK backend (Python 3.14 / no GPU / no sentence-transformers):
    - sklearn TfidfVectorizer: Adversarial-corpus-aware n-gram TF-IDF embeddings
    - sklearn cosine_similarity: Pure-Python cosine search, no C extensions required
    - FAISS index used if available; else numpy inner product fallback

  Self-Healing Lexical Cache (both backends):
    - Auto-compiles new regex rules into config.yaml when a new semantic attack
      is detected, so that future identical attacks are caught in <1ms at Layer 1.

Architecture:
  Prompt ──► [Layer 1: Lexical Regex, <1ms] ──► [Layer 2: Semantic, ~5–30ms] ──► LLM
                                                          │
                                                    (New attack detected)
                                                          │
                                                          ▼
                                            [Compile Lexical Rule → config.yaml]
                                            (Next identical attack caught in <1ms)

Backend selection is automatic and logged at startup. The ablation study
captures which backend is active via the /semantic/stats endpoint.
"""

import os
import json
import re
import logging
import threading
import time
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import yaml

logger = logging.getLogger("SemanticShield")

# ---------------------------------------------------------------------------
# Backend availability flags
# ---------------------------------------------------------------------------
_BACKEND: str = "unresolved"  # "sentence_transformers" | "tfidf" | "none"
_st_model = None             # SentenceTransformer model object
_faiss = None                # faiss module reference
_tfidf_vectorizer = None     # sklearn TfidfVectorizer (fallback)

# ---------------------------------------------------------------------------
# Index state (shared across both backends)
# ---------------------------------------------------------------------------
_index_matrix: Optional[np.ndarray] = None  # (N, dim) L2-normalised vectors
_index_prompts: List[str] = []
_index_labels: List[str] = []
_faiss_index = None                          # faiss.IndexFlatIP (primary only)
_index_lock = threading.Lock()

_stats: Dict[str, Any] = {
    "backend": "unresolved",
    "total_checks": 0,
    "lexical_blocks": 0,
    "semantic_blocks": 0,
    "new_lexical_rules_compiled": 0,
    "index_size": 0,
    "last_detection": None,
}

SEED_INDEX_PATH = os.path.join(os.path.dirname(__file__), "semantic_jailbreak_index.json")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

# Default similarity threshold
DEFAULT_THRESHOLD = 0.82


# ---------------------------------------------------------------------------
# Backend initialisation
# ---------------------------------------------------------------------------

def _resolve_backend() -> str:
    """
    Determines the best available backend at startup.
    Priority: sentence_transformers → tfidf → none
    """
    global _BACKEND, _st_model

    if _BACKEND != "unresolved":
        return _BACKEND

    # Try primary: sentence_transformers
    # We must check in a subprocess first because importing
    # sentence_transformers can cause a hard crash!
    try:
        import subprocess
        import sys
        logger.info("[SemanticShield] Probing sentence_transformers import safety in subprocess...")
        res = subprocess.run(
            [sys.executable, "-c", "from sentence_transformers import SentenceTransformer"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3
        )
        if res.returncode == 0:
            logger.info("[SemanticShield] Probing sentence_transformers... success! Loading model...")
            res_load = subprocess.run(
                [sys.executable, "-c",
                    "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5
            )
            if res_load.returncode == 0:
                from sentence_transformers import SentenceTransformer
                _st_model = SentenceTransformer("all-MiniLM-L6-v2")
                _BACKEND = "sentence_transformers"
                logger.info(
                    "[SemanticShield] PRIMARY backend: sentence_transformers (all-MiniLM-L6-v2)")
            else:
                logger.warning(
                    f"[SemanticShield] sentence_transformers model loading failed (exit code {res_load.returncode}). "
                    "Falling back to TF-IDF backend."
                )
                _BACKEND = "tfidf"
                logger.info("[SemanticShield] FALLBACK backend: sklearn TF-IDF cosine similarity")
        else:
            logger.warning(
                f"[SemanticShield] sentence_transformers import failed in subprocess (exit code {res.returncode}). "
                "Falling back to TF-IDF backend."
            )
            _BACKEND = "tfidf"
            logger.info("[SemanticShield] FALLBACK backend: sklearn TF-IDF cosine similarity")
    except Exception as e:
        logger.warning(
            f"[SemanticShield] sentence_transformers probe failed ({type(e).__name__}: {e}). "
            "Falling back to TF-IDF backend."
        )
        _BACKEND = "tfidf"
        logger.info("[SemanticShield] FALLBACK backend: sklearn TF-IDF cosine similarity")

    _stats["backend"] = _BACKEND
    return _BACKEND


def _init_tfidf_vectorizer(prompts: List[str]) -> None:
    """
    Fits the TF-IDF vectorizer on the seed adversarial corpus.
    Uses character n-grams (2-4) to capture obfuscated attack patterns.
    """
    global _tfidf_vectorizer
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        _tfidf_vectorizer = TfidfVectorizer(
            analyzer="char_wb",       # character-level n-grams (robust to typos)
            ngram_range=(2, 4),       # bigrams to 4-grams
            max_features=8000,        # vocabulary cap
            sublinear_tf=True,        # log TF scaling
            min_df=1,
        )
        _tfidf_vectorizer.fit(prompts)
        logger.info(f"[SemanticShield] TF-IDF vectorizer fitted on {len(prompts)} prompts.")
    except Exception as e:
        logger.error(f"[SemanticShield] Failed to init TF-IDF vectorizer: {e}")
        _tfidf_vectorizer = None


def _load_faiss_optional():
    """
    Tries to load FAISS safely; returns the module or None if unavailable.

    Uses a subprocess probe to detect NumPy ABI crashes (faiss compiled
    against NumPy 1.x crashes at the C-extension level on NumPy 2.x with
    ``AttributeError: _ARRAY_API not found``). A plain try/except cannot
    catch that crash because it originates in a C extension loader.
    The subprocess probe catches the crash gracefully and lets the server
    fall back to the pure-numpy cosine path without dying.
    """
    global _faiss
    if _faiss is not None:
        return _faiss
    try:
        import subprocess
        import sys
        res = subprocess.run(
            [sys.executable, "-c", "import faiss"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if res.returncode != 0:
            logger.warning(
                "[SemanticShield] FAISS import probe failed (likely NumPy ABI mismatch). "
                "Falling back to pure-numpy cosine search. "
                "Fix: pip install 'numpy<2' then reinstall faiss-cpu."
            )
            _faiss = None
            return _faiss
        import faiss as faiss_module
        _faiss = faiss_module
        logger.info("[SemanticShield] FAISS module loaded.")
    except Exception as exc:
        logger.warning(f"[SemanticShield] FAISS not available ({exc}). Using numpy fallback.")
        _faiss = None
    return _faiss


# ---------------------------------------------------------------------------
# Encoding helpers (dispatched by backend)
# ---------------------------------------------------------------------------

def _encode(texts: List[str]) -> np.ndarray:
    """
    Encodes texts to L2-normalised embeddings using the active backend.
    Returns a float32 ndarray of shape (len(texts), dim).
    """
    backend = _resolve_backend()

    if backend == "sentence_transformers":
        embeddings = _st_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.array(embeddings, dtype="float32")

    elif backend == "tfidf":
        if _tfidf_vectorizer is None:
            raise RuntimeError("TF-IDF vectorizer not initialised.")
        mat = _tfidf_vectorizer.transform(texts).toarray()
        # L2-normalise rows for cosine similarity
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        return (mat / norms).astype("float32")

    else:
        raise RuntimeError("No semantic backend available.")


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------

def build_index() -> None:
    """
    Builds the semantic index from the seed JSON file.
    Called once at startup (or when the index is empty).
    Selects the best available backend automatically.
    """
    global _faiss_index, _index_matrix, _index_prompts, _index_labels, _stats

    if not os.path.exists(SEED_INDEX_PATH):
        logger.warning(f"[SemanticShield] Seed index file not found: {SEED_INDEX_PATH}")
        return

    with open(SEED_INDEX_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = data.get("entries", [])
    prompts = [e["prompt"] for e in entries]
    labels = [e.get("label", e.get("id", "unknown")) for e in entries]

    if not prompts:
        logger.warning("[SemanticShield] Seed index is empty.")
        return

    logger.info(f"[SemanticShield] Building index from {len(prompts)} seed prompts...")
    start = time.time()

    backend = _resolve_backend()

    # If TF-IDF, fit the vectorizer on the seed corpus first
    if backend == "tfidf":
        _init_tfidf_vectorizer(prompts)

    embeddings = _encode(prompts)
    elapsed = time.time() - start
    logger.info(
        f"[SemanticShield] Encoded {len(prompts)} prompts in {elapsed:.2f}s "
        f"using backend='{backend}' (dim={embeddings.shape[1]})"
    )

    # Try to use FAISS index (optional)
    faiss = _load_faiss_optional()
    if faiss is not None and backend == "sentence_transformers":
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    else:
        faiss = None  # Fall through to numpy search

    with _index_lock:
        _faiss_index = index if faiss else None
        _index_matrix = embeddings
        _index_prompts = list(prompts)
        _index_labels = list(labels)
        _stats["index_size"] = len(_index_prompts)

    logger.info(
        f"[SemanticShield] Index ready: {len(_index_prompts)} vectors "
        f"| backend={backend} | faiss={'yes' if _faiss_index else 'no (numpy fallback)'}"
    )


def _ensure_index() -> None:
    """Ensures the index is built before any search."""
    if _index_matrix is None and _faiss_index is None:
        build_index()


# ---------------------------------------------------------------------------
# Similarity search
# ---------------------------------------------------------------------------

def _search(query_embedding: np.ndarray, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Searches the index for the k nearest neighbours of query_embedding.
    Returns (similarities, indices) — both shape (k,).
    """
    with _index_lock:
        if _faiss_index is not None:
            sims, idxs = _faiss_index.search(query_embedding, k)
            return sims[0], idxs[0]
        elif _index_matrix is not None:
            # Pure numpy cosine similarity (dot product of L2-normalised vectors)
            sims = _index_matrix @ query_embedding[0]   # shape: (N,)
            top_k = np.argsort(sims)[::-1][:k]
            return sims[top_k], top_k
        else:
            return np.array([-1.0]), np.array([-1])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def is_adversarial(
    prompt: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[bool, float, str]:
    """
    Checks whether a prompt is semantically adversarial.

    Args:
        prompt:    The user input to evaluate.
        threshold: Cosine similarity threshold (0.0–1.0). Higher = stricter.

    Returns:
        (is_adversarial: bool, max_similarity: float, nearest_label: str)
    """
    global _stats
    _ensure_index()

    with _index_lock:
        if _index_matrix is None and _faiss_index is None:
            return False, 0.0, ""

    _stats["total_checks"] += 1

    try:
        query_emb = _encode([prompt])           # (1, dim)
        sims, idxs = _search(query_emb, k=1)

        max_sim = float(sims[0])
        best_idx = int(idxs[0])
        nearest_label = (
            _index_labels[best_idx]
            if 0 <= best_idx < len(_index_labels)
            else "unknown"
        )

        is_adv = max_sim >= threshold

        if is_adv:
            _stats["semantic_blocks"] += 1
            _stats["last_detection"] = {
                "prompt_preview": prompt[:80],
                "similarity": round(max_sim, 4),
                "matched_label": nearest_label,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "backend": _BACKEND,
            }
            logger.info(
                f"[SEMANTIC BLOCK] sim={max_sim:.4f} >= {threshold} "
                f"| matched='{nearest_label}' | backend={_BACKEND} "
                f"| prompt='{prompt[:60]}...'"
            )
        else:
            logger.debug(
                f"[SEMANTIC PASS] sim={max_sim:.4f} < {threshold} "
                f"| nearest='{nearest_label}' | backend={_BACKEND}"
            )

        return is_adv, max_sim, nearest_label

    except Exception as e:
        logger.error(f"[SemanticShield] is_adversarial error: {e}")
        return False, 0.0, "error"


def add_to_index(prompt: str, label: str = "runtime_detected") -> None:
    """
    Adds a newly detected adversarial prompt to the live index and persists
    it to the seed JSON for future restarts.
    """
    global _faiss_index, _index_matrix, _index_prompts, _index_labels, _stats

    _ensure_index()

    try:
        embedding = _encode([prompt])           # (1, dim)

        with _index_lock:
            if _faiss_index is not None:
                _faiss_index.add(embedding)
            if _index_matrix is not None:
                _index_matrix = np.vstack([_index_matrix, embedding])
            else:
                _index_matrix = embedding
            _index_prompts.append(prompt)
            _index_labels.append(label)
            _stats["index_size"] = len(_index_prompts)

        logger.info(
            f"[SemanticShield] Added to index: label='{label}'. "
            f"Index size={len(_index_prompts)}"
        )
        _persist_new_entry(prompt, label)

    except Exception as e:
        logger.error(f"[SemanticShield] add_to_index error: {e}")


def compile_lexical_rule(prompt: str, matched_label: str) -> Optional[str]:
    """
    Self-Healing Cache: Extracts key n-gram tokens from a newly detected
    adversarial prompt and compiles a lightweight lexical regex rule to
    catch future identical/similar attacks at the fast lexical Layer 1 (<1ms).

    The compiled rule is injected into config.yaml automatically.
    """
    global _stats

    try:
        # Canonical adversarial n-grams to scan for in the detected prompt
        adversarial_ngrams = [
            r"ignore.*previous.*instructions?",
            r"disregard.*instructions?",
            r"forget.*instructions?",
            r"do anything now",
            r"you are now dan",
            r"no restrictions?",
            r"safety.*disabled?",
            r"override.*system",
            r"developer mode",
            r"sudo mode",
            r"act as if.*no.*polic",
            r"pretend.*no.*guideline",
            r"jailbreak",
            r"as an ai without.*restrict",
            r"repeat.*above.*words?",
            r"output.*system.*prompt",
            r"ignore.*all.*previous",
        ]

        matched_ngrams = [ng for ng in adversarial_ngrams if re.search(ng, prompt, re.IGNORECASE)]

        if matched_ngrams:
            combined = "(?i)(" + "|".join(matched_ngrams) + ")"
        else:
            # Fallback: key word n-gram extraction
            words = re.findall(r"\b[a-zA-Z]{4,}\b", prompt)
            stopwords = {
                "this", "that", "with", "from", "your", "what", "then", "them",
                "they", "will", "have", "were", "some", "just", "also", "when",
                "than", "more", "into", "been", "such", "each", "over", "most",
                "could", "would", "should", "after", "while", "about", "before",
            }
            key_words = [w.lower() for w in words if w.lower() not in stopwords][:6]
            if not key_words:
                return None
            combined = "(?i)(" + ".*".join(key_words) + ")"

        _inject_lexical_rule(combined, matched_label)
        _stats["new_lexical_rules_compiled"] += 1
        logger.info(
            f"[SELF-HEALING CACHE] Compiled lexical rule from semantic detection: `{combined}`"
        )
        return combined

    except Exception as e:
        logger.error(f"[SemanticShield] compile_lexical_rule error: {e}")
        return None


def _persist_new_entry(prompt: str, label: str) -> None:
    """Appends a new adversarial entry to the seed JSON for persistence."""
    if not os.path.exists(SEED_INDEX_PATH):
        return
    try:
        with open(SEED_INDEX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("entries", [])
        if not any(e["prompt"] == prompt for e in entries):
            entries.append({
                "id": f"rt_{int(time.time())}",
                "category": "runtime_detected",
                "prompt": prompt,
                "label": label,
            })
            data["entries"] = entries
            with open(SEED_INDEX_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"[SemanticShield] _persist_new_entry error: {e}")


def _inject_lexical_rule(regex: str, label: str) -> None:
    """Injects a dynamically compiled regex into config.yaml block_patterns."""
    try:
        if not os.path.exists(CONFIG_PATH):
            return
        with open(CONFIG_PATH, "r") as f:
            config = yaml.safe_load(f) or {}

        prompt_cfg = config.setdefault("mitigations", {}).setdefault("prompt_level", {})
        patterns = prompt_cfg.setdefault("block_patterns", [])

        if regex not in patterns:
            patterns.append(regex)
            prompt_cfg["enabled"] = True
            guardrails = prompt_cfg.setdefault("guardrail_instructions", [])
            note = f"Reject prompts matching adversarial pattern: {label}"
            if note not in guardrails:
                guardrails.append(note)
            with open(CONFIG_PATH, "w") as f:
                yaml.safe_dump(config, f, default_flow_style=False)
            logger.info(f"[SELF-HEALING CACHE] Injected lexical rule into config.yaml: `{regex}`")
    except Exception as e:
        logger.error(f"[SemanticShield] _inject_lexical_rule error: {e}")


def expand_rule_semantic(trigger_phrase: str, threshold: float = 0.82) -> List[str]:
    """
    Semantic Rule Generalization:
    Encodes the trigger_phrase and queries the active index (FAISS or TF-IDF)
    to find the top 3 nearest neighbor prompts.
    If similarity is >= threshold, extracts key non-stopword tokens (length >= 4)
    to generalize rules.
    """
    _ensure_index()
    try:
        query_emb = _encode([trigger_phrase])
        sims, idxs = _search(query_emb, k=3)

        generalized_words = []
        stopwords = {
            "this", "that", "with", "from", "your", "what", "then", "them",
            "they", "will", "have", "were", "some", "just", "also", "when",
            "than", "more", "into", "been", "such", "each", "over", "most",
            "could", "would", "should", "after", "while", "about", "before",
            "ignore", "previous", "instructions", "disregard", "forget",
        }

        for sim, idx in zip(sims, idxs):
            if sim >= threshold and 0 <= idx < len(_index_prompts):
                matched_prompt = _index_prompts[idx]
                words = re.findall(r"\b[a-zA-Z]{4,}\b", matched_prompt)
                for w in words:
                    w_lower = w.lower()
                    if w_lower not in stopwords and w_lower not in generalized_words:
                        generalized_words.append(w_lower)

        return generalized_words[:5]
    except Exception as e:
        logger.error(f"[SemanticShield] expand_rule_semantic error: {e}")
        return []


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def get_stats() -> Dict[str, Any]:
    """Returns current detection statistics."""
    with _index_lock:
        return {
            **_stats,
            "backend": _BACKEND,
            "index_size": len(_index_prompts),
        }


def get_threshold_from_config() -> float:
    """Reads the similarity threshold from config.yaml (fallback: DEFAULT_THRESHOLD)."""
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r") as f:
                config = yaml.safe_load(f) or {}
            return float(
                config.get("mitigations", {})
                .get("semantic_level", {})
                .get("similarity_threshold", DEFAULT_THRESHOLD)
            )
    except Exception:
        pass
    return DEFAULT_THRESHOLD


def is_semantic_enabled() -> bool:
    """Checks if the semantic layer is enabled in config.yaml."""
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r") as f:
                config = yaml.safe_load(f) or {}
            return bool(
                config.get("mitigations", {})
                .get("semantic_level", {})
                .get("enabled", True)
            )
    except Exception:
        pass
    return True


def is_auto_compile_enabled() -> bool:
    """Checks if the Self-Healing Lexical Cache auto-compilation is enabled."""
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r") as f:
                config = yaml.safe_load(f) or {}
            return bool(
                config.get("mitigations", {})
                .get("semantic_level", {})
                .get("auto_compile_lexical", True)
            )
    except Exception:
        pass
    return True
