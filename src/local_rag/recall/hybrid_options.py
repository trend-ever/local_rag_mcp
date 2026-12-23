"""Hybrid search ranker and weight options resolver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from local_rag.errors import ValidationError


@dataclass(frozen=True)
class ResolvedHybridSearchOptions:
    enabled: bool = False
    ranker: str = "rrf"
    vector_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_k: int = 60


def resolve_hybrid_search_options(
    hybrid_search: bool = True,
    hybrid_ranker: Optional[str] = None,
    hybrid_vector_weight: Optional[float] = None,
    hybrid_rrf_k: Optional[int] = None,
) -> ResolvedHybridSearchOptions:
    if not hybrid_search:
        return ResolvedHybridSearchOptions(enabled=False)

    ranker = (hybrid_ranker or "rrf").strip().lower()
    if ranker not in {"rrf", "weighted"}:
        raise ValidationError(
            f"Invalid hybrid_ranker {hybrid_ranker!r}; expected 'rrf' or 'weighted'."
        )

    vector_weight = 0.5 if hybrid_vector_weight is None else float(hybrid_vector_weight)
    if vector_weight < 0.0 or vector_weight > 1.0:
        raise ValidationError("hybrid_vector_weight must be between 0 and 1.")
    bm25_weight = 1.0 - vector_weight

    rrf_k = 60 if hybrid_rrf_k is None else int(hybrid_rrf_k)
    if rrf_k <= 0:
        raise ValidationError("hybrid_rrf_k must be positive.")

    return ResolvedHybridSearchOptions(
        enabled=True,
        ranker=ranker,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        rrf_k=rrf_k,
    )
