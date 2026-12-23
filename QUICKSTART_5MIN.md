# 5 分钟上手指南（`local-rag-demo v0.0.1-alpha`）

无需 Docker，无需重型数据库，只需本机自带的 **Python 3.9+** 即可在 5 分钟内跑通「导入文档 → 检索 → 盲测 A/B 对比 → 偏好学习越用越准」全闭环。

---

## 第 1 步：一键体验端到端演示（30 秒，零 API Key）

进入 `local-rag-demo` 目录执行：

```bash
PYTHONPATH=src python3 scripts/demo_walkthrough.py
```

你会看到脚本在临时库中依次演示：
1. 导入 `sample_docs/`（涵盖 `.md/.txt/.csv/.json/.docx/.pptx/.xlsx/.pdf`）；
2. 查看 `kb_status` 就绪率、双粒度与活跃策略臂；
3. 发起日常单路查询（带动态章节面包屑与精确字符坐标）；
4. 触发盲化 `evidence_card` 依据卡对比 + 用盲化 `REF-...` 扩读上下文；
5. 触发 `dual_answer` 双候选上下文隔离优选；
6. 连续提交偏好反馈，实时观察 `B_exact` 桶胜出策略切换为 `A1_fine_bm25` 并收敛（`converged: true`），随后演示无损改票与一键重置。

---

## 第 2 步：导入你自己的本地文档目录（1 分钟）

### 方式 A：零 API Key 离线真中文语义检索（推荐，已安装 `.venv` 时自动启用）
```bash
# 如尚未安装增强依赖，可一键装入隔离 .venv：
# python3 -m venv .venv && .venv/bin/pip install 'pypdf[crypto]' openpyxl rjieba numpy fastembed

local-rag add ~/Documents/你的研报目录
local-rag status -p
local-rag search "企业开立结算账户要准备哪些证件？" -p
```
> 首次运行会自动下载 `BAAI/bge-small-zh-v1.5`（约 95MB ONNX 权重）至 `~/.local-rag/models`，此后全程本地离线、零 API 费用；若未安装 `fastembed`，系统自动安全回退为纯标准库 `bm25_only` 全文检索基线。

### 方式 B：接入外部 Embedding API（可选）
在终端设置 DashScope 或 OpenAI 兼容 API Key（**切勿写入代码或配置文件**）：
```bash
export DASHSCOPE_API_KEY="你的Key"
# 如需改用 OpenAI 或其他兼容网关：
# export LOCAL_RAG_EMBED_BASE_URL="https://api.openai.com/v1"
# export LOCAL_RAG_EMBED_MODEL="text-embedding-3-small"

local-rag add ~/Documents/你的研报目录
```
> 若之前已导入过文档，切换至 `local_onnx` 或配好 API Key 后只需再执行一次 `add` 命令，系统会**自动补算缺失向量（`backfilled_embeddings`）**，无需删库重导！

---

## 第 3 步：一键挂载到 Codex / Claude Code / Kimi / WorkBuddy / Antigravity（30 秒）

直接使用内置安装器（自动创建 `.bak` 备份、键级合并、绝不覆盖现有其他 MCP）：

```bash
# 一键接入 Codex（写入 ~/.codex/config.toml，加 --with-skill 同时写入 AGENTS.md）
local-rag install codex --with-skill

# 一键接入 Claude Code（全局 ~/.claude.json，或加 --project-dir . 写项目 .mcp.json）
local-rag install claude --with-skill

# 一键接入 Kimi Code CLI / WorkBuddy / Antigravity
local-rag install kimi
local-rag install workbuddy
local-rag install antigravity

# 随时无损卸载（仅移除 local-rag 条目并自动备份）
local-rag uninstall codex
```

重启对应客户端后，直接用自然语言说：
- *“用 local-rag 把 `~/Documents/研报` 加进知识库并告诉我哪些文件被跳过了”*
- *“在知识库里对比查一下：跨境商户准入的经营年限和保证金要求（用 dual_answer 模式）”*

*(如需手工配置，模板仍保留在 `configs/` 目录中。)*

---

## 第 4 步：体验对比优选与一键重置（1 分钟）

```bash
# 1. 强制盲测对比（evidence_card 或 dual_answer）
PYTHONPATH=src python3 -m local_rag compare "第3条对结算账户与经营年限的要求是什么？" --style evidence_card

# 2. 用返回里的 comparison_id 提交偏好（A / B / tie / both_bad）
PYTHONPATH=src python3 -m local_rag feedback <CMP-ID> A --note "A 找出了精确条款数字"

# 3. 实时查看各桶胜出策略与收敛置信度
PYTHONPATH=src python3 -m local_rag status

# 4. 随时一键重置（自动留存快照，不丢历史）
PYTHONPATH=src python3 -m local_rag reset --reason "清空测试投票"
```

---

## 常见问题速查
- **扫描版 PDF 怎么处理？** 默认零外网并在 `skipped_details` 明确标 `ocr_required`；如需 OCR，在终端导出 `export LOCAL_RAG_OCR_PLUGIN=mineru` 与自己的 `export MINERU_API_TOKEN="你的Token"` 后重新 `add` 即可自动触发 MinerU 插件补提。
- **不想在自动写代码时弹对比卡？** 设置环境变量 `export LOCAL_RAG_SILENT=1` 或由 Skill 在编码流程自动传 `interactive=false`。
- **重命名了本地文件会重复扣 Embedding 费吗？** 不会，内容 `SHA-256` 与后缀未变时自动复用原 `doc_id` 且动态更新展示文件名，0 次重新向量化。
