#!/usr/bin/env python3
"""One-command end-to-end walkthrough for local-rag-demo (v0.0.1-alpha)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from local_rag.config import LocalRagConfig  # noqa: E402
from local_rag.recall.engine import LocalRagEngine  # noqa: E402


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def main() -> int:
    sample_dir = ROOT / "sample_docs"
    if not sample_dir.exists():
        print(f"Missing sample_docs directory: {sample_dir}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="local_rag_walkthrough_") as tmpdir:
        db_path = Path(tmpdir) / "meta.db"
        # Use local_hash_demo so zero-key walkthrough demonstrates hybrid vector+BM25 code path
        # (Explicitly marked hash_demo_uncalibrated; switch to DASHSCOPE_API_KEY / OPENAI_API_KEY for semantic vectors)
        cfg = LocalRagConfig.from_env(db_path=str(db_path), embed_mode="local_hash_demo")
        with LocalRagEngine(cfg) as engine:
            _banner("Step 1: 导入多格式示例文档集 (kb_add_source)")
            add_res = engine.add_source(str(sample_dir), kb_name="demo", build_fine=True)
            print(json.dumps(add_res, ensure_ascii=False, indent=2))

            _banner("Step 2: 查看知识库与策略面板初始状态 (kb_status)")
            st0 = engine.status(kb_name="demo", include_arms=True)
            print(
                json.dumps(
                    {
                        "doc_counts_by_status": st0["doc_counts_by_status"],
                        "chunk_counts_by_profile": st0["chunk_counts_by_profile"],
                        "dual_readiness_ratio": st0["dual_readiness_ratio"],
                        "vector_coverage_ratio": st0["vector_coverage_ratio"],
                        "embedding_mode": st0["embedding_mode"],
                        "vector_backend": st0["vector_backend"],
                        "pdf_backend": st0["pdf_backend"],
                        "active_arms": st0["active_arms"],
                        "active_arm_by_bucket": st0["active_arm_by_bucket"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

            _banner("Step 3: 日常单路查询 (kb_search mode=single)")
            q_single = "商户准入对结算账户和经营年限有什么具体要求？"
            sr = engine.search(q_single, kb_name="demo", mode="single")
            print(
                f"bucket={sr['bucket_id']} | arm={sr['arm_used']} | hits={len(sr['hits'])} | "
                f"latency={sr['latency_ms']}ms | sufficiency={sr['sufficiency']['reason']}"
            )
            for idx, h in enumerate(sr["hits"][:3], 1):
                print(f"  [{idx}] {h['file_path']} | {h['breadcrumb']} | span={h['char_span']}")
                print("      " + h["text"].replace("\n", " ")[:120] + "...")

            _banner("Step 4: 盲测差异依据卡对比 (mode=compare, style=evidence_card)")
            q_exact = "第3条和ERR_502错误码分别规定了什么？"
            cmp_ec = engine.search(
                q_exact,
                kb_name="demo",
                mode="compare",
                compare_style="evidence_card",
                _force_arms=("A1_fine_bm25", "A3_struct_balanced"),
            )
            print(
                json.dumps(
                    {
                        "comparison_id": cmp_ec["comparison_id"],
                        "bucket_id": cmp_ec["bucket_id"],
                        "span_jaccard": cmp_ec["span_jaccard"],
                        "containment_min": cmp_ec["containment_min"],
                        "shared_hits_count": len(cmp_ec["shared_hits"]),
                        "candidate_A_unique_count": len(cmp_ec["candidate_A_unique"]),
                        "candidate_B_unique_count": len(cmp_ec["candidate_B_unique"]),
                        "fairness_note": cmp_ec["fairness_note"],
                        "blind_ref_example": (
                            cmp_ec["shared_hits"][0]["ref_id"]
                            if cmp_ec["shared_hits"]
                            else (cmp_ec["candidate_A_unique"][0]["ref_id"] if cmp_ec["candidate_A_unique"] else None)
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

            # Demonstrate transparent expansion via blinded ref_id
            sample_ref = (
                cmp_ec["shared_hits"][0]["ref_id"]
                if cmp_ec["shared_hits"]
                else (cmp_ec["candidate_A_unique"][0]["ref_id"] if cmp_ec["candidate_A_unique"] else None)
            )
            if sample_ref:
                exp = engine.expand_context(sample_ref, before=1, after=1, kb_name="demo")
                print(
                    f"  -> 使用盲化句柄 {sample_ref} 扩读成功: {exp['file_path']} | "
                    f"chunks_included={exp['chunks_included']} | span={exp['char_span']}"
                )

            _banner("Step 5: GPT 式双候选并排优选模式 (mode=compare, style=dual_answer)")
            cmp_da = engine.search(
                "对比各支付渠道的费率与结算周期，并汇总风险保证金比例",
                kb_name="demo",
                mode="compare",
                compare_style="dual_answer",
            )
            print(
                json.dumps(
                    {
                        "comparison_id": cmp_da["comparison_id"],
                        "bucket_id": cmp_da["bucket_id"],
                        "diff_summary": cmp_da["diff_summary"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

            _banner("Step 6: 偏好自迭代学习演示 (18 票覆盖全部活跃臂 -> 观察 L2-MAP BT 收敛)")
            # Simulate a user consistently preferring fine-grained BM25 (A1) for B_exact clause queries
            challengers = [a for a in st0["active_arms"] if a != "A1_fine_bm25"]
            for i in range(18):
                opp = challengers[i % len(challengers)]
                # Alternate slot placement to prove blind slot handling
                pair = ("A1_fine_bm25", opp) if i % 2 == 0 else (opp, "A1_fine_bm25")
                preferred_slot = "A" if pair[0] == "A1_fine_bm25" else "B"
                c = engine.search(
                    f"第3条与ERR_502精确条款测试 #{i + 1}",
                    kb_name="demo",
                    mode="compare",
                    _force_arms=pair,
                )
                fb = engine.feedback(
                    action="vote",
                    comparison_id=c["comparison_id"],
                    preferred=preferred_slot,
                    note="偏好细粒度精确条款定位",
                    operation_id=f"demo-vote-{i + 1}",
                )
                if i in (0, 5, 11, 17):
                    st_b = fb["updated_bucket_state"]
                    print(
                        f"  第 {i + 1:2d} 票 | 揭示={fb['revealed_arms']} | 胜者={fb['resolved_winner_arm']} | "
                        f"当前冠军={st_b['active_champion']} | P(best)={st_b['mc_win_probability']:.4f} | "
                        f"converged={st_b['converged']} | explore={st_b['exploration_rate']}"
                    )

            _banner("Step 7: 一键重置并留存快照 (kb_feedback action=reset)")
            rst = engine.feedback(action="reset", kb_name="demo", reason="演示收尾重置")
            print(json.dumps(rst, ensure_ascii=False, indent=2))

    print("\n[OK] 端到端演示全部跑通！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
