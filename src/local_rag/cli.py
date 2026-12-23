"""Command-line interface and interactive REPL (`local-rag chat`) for local-rag-demo."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from local_rag import __version__
from local_rag.config import LocalRagConfig
from local_rag.errors import LocalRagError
from local_rag.installer import SUPPORTED_TARGETS, install_mcp_target, uninstall_mcp_target
from local_rag.mcp_server import run_stdio_server
from local_rag.recall.engine import LocalRagEngine
from local_rag.security import redact_secrets


def _print_json(data: object) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _print_pretty_search(res: Dict[str, Any]) -> None:
    mode = res.get("mode_executed")
    if mode == "compare":
        print(
            f"\n[盲测对比 | {res['comparison_id']}] 场景桶={res['bucket_id']} | "
            f"模式={res['compare_style']} | Span-Jaccard={res['span_jaccard']} | "
            f"耗时={res['latency_ms']}ms"
        )
        if res.get("granularity_note"):
            print(f"  提示: {res['granularity_note']}")
        if res.get("overlap_warning"):
            print("  提示: 两路结果重合度较高（强制对比模式仍为你展示）。")
        if res["compare_style"] == "dual_answer":
            print("\n--- 【视角 A 上下文】 ---")
            for idx, h in enumerate(res.get("candidate_A_context", []), 1):
                print(f"  [A{idx}] {h['file_path']} | {h['breadcrumb']} (ref={h['ref_id']})")
                print("       " + h["text"].replace("\n", " ")[:180])
            print("\n--- 【视角 B 上下文】 ---")
            for idx, h in enumerate(res.get("candidate_B_context", []), 1):
                print(f"  [B{idx}] {h['file_path']} | {h['breadcrumb']} (ref={h['ref_id']})")
                print("       " + h["text"].replace("\n", " ")[:180])
        else:
            print(f"\n  {res.get('fairness_note', '')}")
            if res.get("shared_hits"):
                print("\n--- 共同命中核心依据 ---")
                for idx, h in enumerate(res["shared_hits"][:4], 1):
                    print(f"  [S{idx}] {h['file_path']} | {h['breadcrumb']} (ref={h['ref_id']})")
                    print("       " + h["text"].replace("\n", " ")[:160])
            print("\n--- 【视角 A 独有补充】 ---")
            for idx, h in enumerate(res.get("candidate_A_unique", [])[:4], 1):
                print(f"  [A{idx}] {h['file_path']} | {h['breadcrumb']} (ref={h['ref_id']})")
                print("       " + h["excerpt"].replace("\n", " ")[:160])
            if not res.get("candidate_A_unique"):
                print("  （无独有新增）")
            print("\n--- 【视角 B 独有补充】 ---")
            for idx, h in enumerate(res.get("candidate_B_unique", [])[:4], 1):
                print(f"  [B{idx}] {h['file_path']} | {h['breadcrumb']} (ref={h['ref_id']})")
                print("       " + h["excerpt"].replace("\n", " ")[:160])
            if not res.get("candidate_B_unique"):
                print("  （无独有新增）")
        print("\n  👉 输入 A / B / tie / both_bad 即可提交偏好反馈，或用 `local-rag feedback <ID> A`。")
        return

    print(
        f"\n[单路检索] 桶={res['bucket_id']} | 策略={res['arm_used']} | "
        f"轨道={res['embedding_mode']} | 耗时={res['latency_ms']}ms | 命中={len(res['hits'])}"
    )
    if res.get("suppressed_reason"):
        print(f"  （对比免打扰: {res['suppressed_reason']}）")
    if res.get("warnings"):
        print(f"  告警: {', '.join(res['warnings'])}")
    for idx, h in enumerate(res.get("hits", []), 1):
        print(f"\n  [{idx}] {h['file_path']}")
        print(f"      章节: {h['breadcrumb']} | span={h['char_span']} | id={h['chunk_id']}")
        snippet = h["text"].replace("\n", " ")
        print("      " + (snippet[:240] + "…" if len(snippet) > 240 else snippet))
    if not res.get("hits"):
        print("  （未命中相关片段）")


def _print_pretty_status(st: Dict[str, Any]) -> None:
    print(f"\n[知识库状态: {st['kb_name']}] DB={st['db_path']}")
    print(
        f"  文档: ready_dual={st['ready_dual_count']} / ready_primary={st['ready_primary_count']} "
        f"| 切块: struct={st['chunk_counts_by_profile'].get('struct', 0)}, fine={st['chunk_counts_by_profile'].get('fine', 0)}"
    )
    print(
        f"  运行后端: embed={st['embedding_mode']} | vec={st['vector_backend']} | "
        f"tokenizer={st['index_tokenizer_backend']} | pdf={st['pdf_backend']}"
    )
    print(
        f"  调优统计: 交互检索={st['interactive_searches']} | 对比曝光={st['delivered_comparisons']} | "
        f"有效投票={st['voted_comparisons']} | 活跃臂={st['active_arms']}"
    )
    if "bucket_details" in st:
        print("  各场景桶当前胜出策略:")
        for b, bd in st["bucket_details"].items():
            scores = ", ".join(f"{a}={m['effective_strength']:+.2f}" for a, m in bd["arms"].items())
            print(
                f"    - {b:10s}: 冠军={bd['champion']:18s} | 票数={bd['bucket_comparisons']:2d} | "
                f"P={bd['mc_win_probability']:.2f} | 收敛={bd['converged']} | [{scores}]"
            )
    if st.get("warnings"):
        print("  告警:", "; ".join(st["warnings"]))


def _run_interactive_chat(engine: LocalRagEngine, kb_name: str, path_prefix: Optional[str]) -> int:
    st = engine.status(kb_name=kb_name, include_arms=False)
    print("=" * 72)
    print(f"  local-rag 交互式本地知识库 (v{__version__})")
    print(
        f"  知识库: {kb_name} | 文档={st['ready_primary_count']} | "
        f"块={st['chunk_counts_by_profile']} | 轨道={st['embedding_mode']}"
    )
    print("  直接输入问题检索；输入 A/B/tie/both_bad 给上一次对比投票；")
    print("  命令: :c <问题> 强制对比 | :d <问题> 双候选对比 | :e <序号或ref_id> 扩读 |")
    print("        :p <目录前缀或all> 切范围 | :status 看调优面板 | :reset 重置 | :q 退出")
    print("=" * 72)

    last_cmp_id: Optional[str] = None
    last_ids: List[str] = []
    cur_prefix = path_prefix
    session_id = "interactive-repl"

    while True:
        prefix_tag = f"[{cur_prefix}] " if cur_prefix else ""
        try:
            raw = input(f"\n{prefix_tag}local-rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not raw:
            continue
        if raw in (":q", ":quit", ":exit", "quit", "exit"):
            print("已退出。")
            return 0
        if raw in (":h", ":help"):
            print(
                "  直接提问 = 自动检索（按探索率触发低打扰对比）\n"
                "  A / B / tie / both_bad = 给上一次对比投票\n"
                "  :s <问题> = 强制单路检索\n"
                "  :c <问题> = 强制差异依据卡对比\n"
                "  :d <问题> = 强制 GPT 式双候选上下文对比\n"
                "  :e <编号或REF-ID> = 扩读上下文（如 :e 1 或 :e REF-xxxx-A1）\n"
                "  :p <目录前缀|all> = 设置/清空目录过滤\n"
                "  :status = 查看各桶策略得分与收敛度\n"
                "  :reset = 一键重置权重（自动留快照）\n"
                "  :q = 退出"
            )
            continue

        # Direct vote on last comparison
        if last_cmp_id and raw in ("A", "B", "a", "b", "tie", "both_bad"):
            choice = raw.upper() if raw in ("a", "b", "A", "B") else raw
            try:
                fb = engine.feedback(action="vote", comparison_id=last_cmp_id, preferred=choice)
                ub = fb["updated_bucket_state"]
                print(
                    f"  ✅ 已记录偏好 {choice} | 揭示={fb['revealed_arms']} | "
                    f"桶={fb['bucket_id']} 新冠军={ub['active_champion']} "
                    f"(P={ub['mc_win_probability']:.3f}, converged={ub['converged']})"
                )
            except LocalRagError as exc:
                print(f"  ❌ 投票失败 ({exc.code}): {exc}")
            continue

        if raw == ":status":
            _print_pretty_status(engine.status(kb_name=kb_name, include_arms=True))
            continue

        if raw == ":reset":
            rst = engine.feedback(action="reset", kb_name=kb_name, reason="interactive REPL reset")
            last_cmp_id = None
            print(f"  ✅ {rst['note']} (snapshot={rst['snapshot_id']}, reset={rst['reset_events_count']} 条)")
            continue

        if raw.startswith(":p "):
            arg = raw[3:].strip()
            cur_prefix = None if arg in ("all", "*", "none", "") else arg
            print(f"  ✅ 当前目录过滤: {cur_prefix or '全库'}")
            continue

        if raw.startswith(":e "):
            target = raw[3:].strip()
            if target.isdigit():
                idx = int(target) - 1
                if 0 <= idx < len(last_ids):
                    target = last_ids[idx]
                else:
                    print("  ❌ 编号超出上一次命中范围。")
                    continue
            try:
                exp = engine.expand_context(target, before=1, after=2, kb_name=kb_name, session_id=session_id)
                print(f"\n[扩读] {exp['file_path']} | {exp['breadcrumb']} | span={exp['char_span']}")
                print(exp["text"])
            except LocalRagError as exc:
                print(f"  ❌ 扩读失败: {exc}")
            continue

        mode = "auto"
        style = "evidence_card"
        query = raw
        if raw.startswith(":s "):
            mode = "single"
            query = raw[3:].strip()
        elif raw.startswith(":c "):
            mode = "compare"
            style = "evidence_card"
            query = raw[3:].strip()
        elif raw.startswith(":d "):
            mode = "compare"
            style = "dual_answer"
            query = raw[3:].strip()

        try:
            res = engine.search(
                query=query,
                kb_name=kb_name,
                path_prefix=cur_prefix,
                mode=mode,
                compare_style=style,
                interactive=True,
                session_id=session_id,
            )
            _print_pretty_search(res)
            if res["mode_executed"] == "compare":
                last_cmp_id = res["comparison_id"]
                items = (
                    res.get("shared_hits", [])
                    + res.get("candidate_A_unique", [])
                    + res.get("candidate_B_unique", [])
                    + res.get("candidate_A_context", [])
                    + res.get("candidate_B_context", [])
                )
                last_ids = [str(it["ref_id"]) for it in items]
            else:
                last_ids = [str(h["chunk_id"]) for h in res.get("hits", [])]
        except LocalRagError as exc:
            print(f"  ❌ 查询失败 ({exc.code}): {exc}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="local-rag",
        description="Zero-container local RAG MCP plugin & CLI with L2-MAP Bradley-Terry preference tuning.",
    )
    p.add_argument("--version", action="version", version=f"local-rag-demo {__version__}")
    p.add_argument("--db", default=None, help="Path to SQLite meta.db (default ~/.local-rag/meta.db)")
    p.add_argument(
        "--embed-mode",
        choices=["api", "local_onnx", "bm25_only", "local_hash_demo"],
        default=None,
        help="Override embedding mode (default: api if key set, else local_onnx if installed, else bm25_only).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # add
    p_add = sub.add_parser("add", help="Import and incrementally index a local file or directory.")
    p_add.add_argument("path", help="File or directory path")
    p_add.add_argument("--kb", default="default")
    p_add.add_argument("--prune-missing", action="store_true")
    p_add.add_argument("--no-fine", action="store_true", help="Skip fine (~350-char) index")
    p_add.add_argument("--force-reindex", action="store_true")
    p_add.add_argument("--follow-symlinks", action="store_true")
    p_add.add_argument("--exclude", action="append", default=[], help="Glob pattern to exclude (repeatable)")
    p_add.add_argument(
        "--include-ext",
        default=None,
        help="Comma-separated extension whitelist (e.g. .md,.txt,.docx,.pdf,.csv)",
    )
    p_add.add_argument("--op-id", default=None)

    # status
    p_st = sub.add_parser("status", help="Inspect KB readiness, backends, and tuning state.")
    p_st.add_argument("--kb", default="default")
    p_st.add_argument("--brief", action="store_true")
    p_st.add_argument("-p", "--pretty", action="store_true", help="Human-readable terminal format")

    # search
    p_sr = sub.add_parser("search", help="Run single or auto-explore search.")
    p_sr.add_argument("query")
    p_sr.add_argument("--kb", default="default")
    p_sr.add_argument("--prefix", default=None)
    p_sr.add_argument("--mode", choices=["auto", "single", "compare"], default="auto")
    p_sr.add_argument("--style", choices=["evidence_card", "dual_answer"], default="evidence_card")
    p_sr.add_argument("--non-interactive", action="store_true")
    p_sr.add_argument("--top-k", type=int, default=None)
    p_sr.add_argument("--session", default="cli")
    p_sr.add_argument("-p", "--pretty", action="store_true", help="Human-readable terminal format")

    # compare shortcut
    p_cmp = sub.add_parser("compare", help="Force blinded A/B comparison search.")
    p_cmp.add_argument("query")
    p_cmp.add_argument("--kb", default="default")
    p_cmp.add_argument("--prefix", default=None)
    p_cmp.add_argument("--style", choices=["evidence_card", "dual_answer"], default="evidence_card")
    p_cmp.add_argument("--session", default="cli")
    p_cmp.add_argument("-p", "--pretty", action="store_true", help="Human-readable terminal format")

    # expand
    p_ex = sub.add_parser("expand", help="Expand neighboring chunks around chunk_id or blinded ref_id.")
    p_ex.add_argument("chunk_id")
    p_ex.add_argument("--before", type=int, default=1)
    p_ex.add_argument("--after", type=int, default=2)
    p_ex.add_argument("--kb", default="default")
    p_ex.add_argument("--session", default="cli")
    p_ex.add_argument("-p", "--pretty", action="store_true")

    # feedback
    p_fb = sub.add_parser("feedback", help="Submit preference vote (A/B/tie/both_bad) for a comparison_id.")
    p_fb.add_argument("comparison_id")
    p_fb.add_argument("preferred", choices=["A", "B", "tie", "both_bad"])
    p_fb.add_argument("--note", default="")
    p_fb.add_argument("--op-id", default=None)

    # reset
    p_rs = sub.add_parser("reset", help="Reset learned Bradley-Terry weights (saves snapshot first).")
    p_rs.add_argument("--kb", default="default")
    p_rs.add_argument("--bucket", default=None)
    p_rs.add_argument("--reason", default="manual CLI reset")
    p_rs.add_argument("--op-id", default=None)

    # chat (interactive terminal REPL)
    p_ch = sub.add_parser("chat", help="Launch interactive terminal search & A/B preference tuning loop.")
    p_ch.add_argument("--kb", default="default")
    p_ch.add_argument("--prefix", default=None)

    # install / uninstall one-click CLI host configurator
    p_inst = sub.add_parser("install", help="One-click MCP install with automatic .bak backup.")
    p_inst.add_argument("target", choices=list(SUPPORTED_TARGETS))
    p_inst.add_argument("--project-dir", default=None, help="For claude/codex project-local config & skill")
    p_inst.add_argument("--with-skill", action="store_true", help="Also inject retrieval boundary skill into AGENTS.md / CLAUDE.md")
    p_inst.add_argument("--config-path", default=None, help="Override target config file path")
    p_inst.add_argument("-p", "--pretty", action="store_true", help="Formatted output (default JSON is already indented)")

    p_uninst = sub.add_parser("uninstall", help="Cleanly remove local-rag MCP entry with automatic .bak backup.")
    p_uninst.add_argument("target", choices=list(SUPPORTED_TARGETS))
    p_uninst.add_argument("--project-dir", default=None)
    p_uninst.add_argument("--config-path", default=None)
    p_uninst.add_argument("-p", "--pretty", action="store_true", help="Formatted output (default JSON is already indented)")

    # serve-mcp
    sub.add_parser("serve-mcp", help="Run stdio JSON-RPC 2.0 MCP server.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = LocalRagConfig.from_env(db_path=args.db, embed_mode=args.embed_mode)

    if args.command == "serve-mcp":
        return run_stdio_server(config)

    if args.command == "install":
        try:
            res = install_mcp_target(
                target=args.target,
                data_dir=config.data_dir,
                embed_mode=args.embed_mode,
                project_dir=args.project_dir,
                with_skill=args.with_skill,
                config_path_override=args.config_path,
            )
            _print_json(res)
            return 0
        except LocalRagError as exc:
            sys.stderr.write(json.dumps({"error": {"code": exc.code, "message": str(exc)}}, ensure_ascii=False) + "\n")
            return 1

    if args.command == "uninstall":
        try:
            res = uninstall_mcp_target(
                target=args.target,
                project_dir=args.project_dir,
                config_path_override=args.config_path,
            )
            _print_json(res)
            return 0
        except LocalRagError as exc:
            sys.stderr.write(json.dumps({"error": {"code": exc.code, "message": str(exc)}}, ensure_ascii=False) + "\n")
            return 1

    try:
        with LocalRagEngine(config) as engine:
            if args.command == "chat":
                return _run_interactive_chat(engine, kb_name=args.kb, path_prefix=args.prefix)

            if args.command == "add":
                inc_exts = (
                    [x.strip() for x in args.include_ext.split(",") if x.strip()]
                    if args.include_ext
                    else None
                )
                res = engine.add_source(
                    path=args.path,
                    kb_name=args.kb,
                    prune_missing=args.prune_missing,
                    build_fine=not args.no_fine,
                    force_reindex=args.force_reindex,
                    follow_symlinks=args.follow_symlinks,
                    exclude_patterns=args.exclude,
                    include_extensions=inc_exts,
                    operation_id=args.op_id,
                )
                _print_json(res)
            elif args.command == "status":
                res = engine.status(kb_name=args.kb, include_arms=not args.brief)
                if args.pretty:
                    _print_pretty_status(res)
                else:
                    _print_json(res)
            elif args.command == "search":
                res = engine.search(
                    query=args.query,
                    kb_name=args.kb,
                    path_prefix=args.prefix,
                    mode=args.mode,
                    compare_style=args.style,
                    interactive=not args.non_interactive,
                    top_k=args.top_k,
                    session_id=args.session,
                )
                if args.pretty:
                    _print_pretty_search(res)
                else:
                    _print_json(res)
            elif args.command == "compare":
                res = engine.search(
                    query=args.query,
                    kb_name=args.kb,
                    path_prefix=args.prefix,
                    mode="compare",
                    compare_style=args.style,
                    interactive=True,
                    session_id=args.session,
                )
                if args.pretty:
                    _print_pretty_search(res)
                else:
                    _print_json(res)
            elif args.command == "expand":
                res = engine.expand_context(
                    chunk_id=args.chunk_id,
                    before=args.before,
                    after=args.after,
                    kb_name=args.kb,
                    session_id=args.session,
                )
                if args.pretty:
                    print(f"\n[扩读] {res['file_path']} | {res['breadcrumb']} | span={res['char_span']}\n")
                    print(res["text"])
                else:
                    _print_json(res)
            elif args.command == "feedback":
                res = engine.feedback(
                    action="vote",
                    comparison_id=args.comparison_id,
                    preferred=args.preferred,
                    note=args.note,
                    operation_id=args.op_id,
                )
                _print_json(res)
            elif args.command == "reset":
                res = engine.feedback(
                    action="reset",
                    kb_name=args.kb,
                    bucket_id=args.bucket,
                    reason=args.reason,
                    operation_id=args.op_id,
                )
                _print_json(res)
            else:
                parser.error(f"Unknown command: {args.command}")
                return 2
        return 0
    except LocalRagError as exc:
        safe = redact_secrets(str(exc), config.embed_api_key)
        sys.stderr.write(json.dumps({"error": {"code": exc.code, "message": safe}}, ensure_ascii=False) + "\n")
        return 1
    except Exception as exc:
        safe = redact_secrets(str(exc), config.embed_api_key)
        sys.stderr.write(json.dumps({"error": {"code": "INTERNAL_ERROR", "message": safe}}, ensure_ascii=False) + "\n")
        return 1
