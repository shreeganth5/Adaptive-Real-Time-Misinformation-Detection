"""Semantic similarity verification using sentence-transformers (Phase 2).

Replaces the surface-level keyword/SequenceMatcher scoring in
``rss_verifier.py`` with a true embedding-based cosine similarity
via ``all-MiniLM-L6-v2`` (384-dim, ~80MB, runs on CPU).

The module loads the embedding model lazily on first call so the
rest of TARP still starts even when ``sentence-transformers`` or
``torch`` are not installed. When unavailable, callers fall back
to the existing keyword/SequenceMatcher path inside
``rss_verifier.py``.
"""
from __future__ import annotations

import os
from typing import List, Dict, Tuple, Optional

_MODEL = None
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_AVAILABLE = None  # tri-state: None (unknown), True, False


def is_available() -> bool:
    """Return True if the sentence-transformers model can be loaded."""
    global _AVAILABLE, _MODEL
    if _AVAILABLE is None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401
            _AVAILABLE = True
        except Exception:
            _AVAILABLE = False
    return bool(_AVAILABLE)


def _get_model():
    """Lazy-load the SentenceTransformer model and cache it."""
    global _MODEL
    if _MODEL is None and is_available():
        from sentence_transformers import SentenceTransformer
        # allow offline use if user pre-downloaded; HF cache honored automatically
        _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def encode(texts: List[str]):
    """Encode texts into normalized embeddings (numpy ndarray, shape (n, 384))."""
    model = _get_model()
    if model is None:
        raise RuntimeError("sentence-transformers model unavailable")
    import numpy as np
    vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return vecs


def compute_similarity(a: str, b: str) -> float:
    """Cosine similarity in [-1, 1]; clamped to [0, 1] for ranking."""
    model = _get_model()
    if model is None:
        raise RuntimeError("sentence-transformers model unavailable")
    import numpy as np
    vecs = model.encode([a, b], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    sim = float(np.dot(vecs[0], vecs[1]))
    return max(0.0, min(1.0, sim))  # clip negatives for similarity ranking


def enhanced_search(
    claim: str,
    candidates: List[Dict],
    text_field: str = "combined",
    threshold: float = 0.55,
) -> List[Dict]:
    """Rank ``candidates`` by semantic similarity to ``claim``.

    Each candidate is a dict that must contain ``text_field`` text. Returns
    a new list of candidate dicts augmented with ``similarity`` (float)
    and filtered by ``threshold``; sorted descending by similarity.

    Falls back to keyword + SequenceMatcher scoring if the model is
    unavailable so callers don't need to special-case.
    """
    if not candidates:
        return []

    if not is_available():
        from difflib import SequenceMatcher
        scored = []
        for c in candidates:
            txt = c.get(text_field, "")
            kw = _kw_overlap(claim, txt)
            seq = SequenceMatcher(None, claim.lower(), txt.lower()).ratio()
            score = max(kw, seq)
            scored.append({**c, "similarity": round(score, 3), "similarity_method": "fallback"})
        scored = [c for c in scored if c["similarity"] >= 0.35]
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored

    import numpy as np
    texts = [(c.get(text_field) or "") for c in candidates]
    model = _get_model()
    claim_vec = model.encode([claim], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    cand_vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    sims = np.dot(cand_vecs, claim_vec.T).flatten()

    scored = []
    for c, s in zip(candidates, sims):
        score = float(max(0.0, min(1.0, s)))
        scored.append({**c, "similarity": round(score, 4), "similarity_method": "semantic"})

    scored = [c for c in scored if c["similarity"] >= threshold]
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored


def _kw_overlap(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


# ─── PolitiFact Ruling -> credibility score mapping (shared with rss_verifier) ──
_RULING_SCORES = {
    "true": 1.0,
    "mostly-true": 0.8,
    "half-true": 0.5,
    "barely-true": 0.3,
    "false": 0.1,
    "pants-fire": 0.0,
    "unverified": 0.5,
}


def aggregate_score(matches: List[Dict]) -> Tuple[float, str]:
    """Weighted-average of ruling scores using similarity as weight.

    Returns (verification_score, method_tag) where method_tag is
    ``"semantic"`` if any match used the embedding path, else
    ``"fallback"`` (mixing allowed — semantic wins on the label).
    """
    if not matches:
        return 0.5, "none"

    weighted_sum = 0.0
    weight_total = 0.0
    saw_semantic = False
    for m in matches:
        w = max(m.get("similarity", 0.0), 1e-6)
        s = _RULING_SCORES.get(m.get("ruling", "unverified"), 0.5)
        weighted_sum += s * w
        weight_total += w
        if m.get("similarity_method") == "semantic":
            saw_semantic = True

    score = weighted_sum / weight_total if weight_total > 0 else 0.5
    return score, ("semantic" if saw_semantic else "fallback")


def warm_up() -> Optional[str]:
    """Eagerly download/load the model. Returns the model path on success or None."""
    if not is_available():
        return None
    model = _get_model()
    if model:
        return _MODEL_NAME
    return None
