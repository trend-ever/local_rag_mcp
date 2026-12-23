"""Orthogonal retrieval strategy arms and zero-latency rule-based query bucketing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

BUCKETS: Tuple[str, ...] = ("B_exact", "B_compare", "B_howto", "B_general")


@dataclass(frozen=True)
class StrategyArm:
    arm_id: str
    profile_id: str  # "struct" | "fine"
    ranker: str  # "weighted" | "rrf"
    vector_weight: float
    bm25_weight: float
    rrf_k: int
    top_k: int
    expand_neighbors: int  # 0 or 1
    requires_vectors: bool = False
    description: str = ""


ARMS: Dict[str, StrategyArm] = {
    "A1_fine_bm25": StrategyArm(
        arm_id="A1_fine_bm25",
        profile_id="fine",
        ranker="weighted",
        vector_weight=0.30,
        bm25_weight=0.70,
        rrf_k=60,
        top_k=6,
        expand_neighbors=1,
        requires_vectors=False,
        description="Fine chunks (~350 chars) + BM25-heavy weighted hybrid (exact clauses/codes/numbers)",
    ),
    "A3_struct_balanced": StrategyArm(
        arm_id="A3_struct_balanced",
        profile_id="struct",
        ranker="rrf",
        vector_weight=0.50,
        bm25_weight=0.50,
        rrf_k=60,
        top_k=5,
        expand_neighbors=1,
        requires_vectors=False,
        description="Structural chunks (~1000 chars) + balanced RRF (factory default)",
    ),
    "A4_struct_semantic": StrategyArm(
        arm_id="A4_struct_semantic",
        profile_id="struct",
        ranker="weighted",
        vector_weight=0.80,
        bm25_weight=0.20,
        rrf_k=60,
        top_k=5,
        expand_neighbors=1,
        requires_vectors=True,
        description="Structural chunks (~1000 chars) + semantic-heavy weighted hybrid",
    ),
    "A5_struct_wide": StrategyArm(
        arm_id="A5_struct_wide",
        profile_id="struct",
        ranker="rrf",
        vector_weight=0.50,
        bm25_weight=0.50,
        rrf_k=60,
        top_k=10,
        expand_neighbors=0,
        requires_vectors=False,
        description="Structural chunks (~1000 chars) + wide top_k=10 recall (comparison/overview)",
    ),
}

ALL_ARM_IDS: List[str] = [
    "A1_fine_bm25",
    "A3_struct_balanced",
    "A4_struct_semantic",
    "A5_struct_wide",
]

ARM_TIE_BREAK_ORDER: List[str] = [
    "A3_struct_balanced",
    "A1_fine_bm25",
    "A5_struct_wide",
    "A4_struct_semantic",
]

_EXACT_RE = re.compile(
    r'["“”\'`]|'
    r"\b[A-Z]{2,}[_-][A-Z0-9_-]{2,}\b|"
    r"ERR[_:-]?\d+|HTTP\s*\d{3}|"
    r"第[一二三四五六七八九十百千0-9]+[条款项章条]|"
    r"\d+(?:\.\d+)?\s*(?:%|万元|亿元|天|日|个月|年|倍)|"
    r"(?:报错|错误码|指标|比例|上限|下限|年限|阈值|额度|费率|编号|代码|条款)"
)
_COMPARE_RE = re.compile(
    r"(?:对比|比较|区别|差异|异同|汇总|总结|所有|全部|清单|盘点|分别|哪些|列出|排名|综述|全景)"
)
_HOWTO_RE = re.compile(
    r"(?:怎么|如何|步骤|流程|配置|安装|部署|排查|操作|申请|办理|指南|接入|启用|回滚|修复)"
)


def classify_bucket(query: str) -> str:
    """Zero-latency deterministic rule classifier into 4 query buckets."""
    q = (query or "").strip()
    if _EXACT_RE.search(q):
        return "B_exact"
    if _COMPARE_RE.search(q):
        return "B_compare"
    if _HOWTO_RE.search(q):
        return "B_howto"
    return "B_general"


def get_active_arms(embedding_mode: str, dual_readiness_ratio: float) -> List[str]:
    """Return currently eligible orthogonal arms (prevents deadlock when fine/vectors unavailable)."""
    arms: List[str] = []
    for arm_id in ALL_ARM_IDS:
        arm = ARMS[arm_id]
        if arm.requires_vectors and embedding_mode == "bm25_only":
            continue
        if arm.profile_id == "fine" and dual_readiness_ratio < 0.80:
            continue
        arms.append(arm_id)
    if not arms:
        arms = ["A3_struct_balanced"]
    return arms
