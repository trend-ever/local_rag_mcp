# local_rag_mcp (`v0.0.1-alpha`)

> **Zero-container, offline-first local RAG MCP server & CLI** tailored for Chinese/bilingual research reports & office documents (PDF / Word / Excel / PPT / Markdown / TXT / CSV / JSON), featuring dual-granularity hybrid search and interactive **A/B preference self-tuning** (L2-MAP Bradley-Terry).

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](pyproject.toml)

为 **Codex / Claude Code / Antigravity / Kimi Code CLI / WorkBuddy** 提供零 Docker、单文件 SQLite WAL 的本地知识库外挂，让 AI 助手能够高精度检索本机海量文档，并随着你的偏好反馈越用越准。

---

## 核心特性

1. **单文件 SQLite WAL + 零容器**：
   - 纯 Python `3.9+` 标准库即可零依赖运行（FTS5 全文检索基线）；
   - 安装可选增强包后自动启用 **`rjieba` 中文分词** + **`numpy` 矩阵余弦加速** + **`pypdf[crypto]`**，全程无需 Docker、Redis 或外部向量数据库。
2. **四轨 Embedding（内置零 API Key 离线中文真语义）**：
   - **`local_onnx`（推荐，全离线/零 Key）**：基于 `fastembed` + `ONNX Runtime` 本地运行 `BAAI/bge-small-zh-v1.5`（512 维，多线程 + 无损长度分桶加速），权重缓存至 `~/.local-rag/models`，所有 4 条策略臂（含 `A4_struct_semantic`）全部解锁；
   - **`api`**：兼容 OpenAI / DashScope / 本机 Ollama（`http://127.0.0.1:11434/v1`），自动重试、本地向量缓存断点续传、禁跨站重定向、全出口密钥脱敏；
   - **`bm25_only`**：纯标准库 / 断网默认安全降级；
   - **`local_hash_demo`**：离线确定性特征哈希调试模式（显式标注非语义）。
3. **面向中文复杂文档的章节切块器**：
   - 保留首个 `#` 前导正文、屏蔽代码块 `#` 注释、解耦文件名与存储章节路径（重命名文件 0 次重算向量）；
   - 精确记录 `[char_start, char_end)` 字符坐标，同时维护 `struct`（~1000 字）与 `fine`（~350 字）双粒度索引；
   - 宽表跨块续写自动注入表头（`display_prefix` 不污染 FTS5），支持中英混合词（如 `A股`、`第3条`、`C++`、`[ERR:502]`）精确检索。
4. **跨粒度 `Span-Jaccard` 去重 + 盲测 A/B 偏好自调优**：
   - 按 4 类问题自动分桶（`B_exact` / `B_compare` / `B_howto` / `B_general`）；
   - 支持低打扰 **差异依据卡（`evidence_card`）** 与 **双候选并排优选（`dual_answer`）**，严格盲隐策略名并生成 `REF-...` 扩读句柄；
   - 内置 20 维批量 L2-MAP 分层 Bradley-Terry 求解器 + Event Sourcing，顺序无关、支持改票与一键重置快照。
5. **二进制帧 `stdio` MCP Server + 一键多端安装器**：
   - 零外部 MCP SDK 依赖，同时兼容 NDJSON（`2025-03-26`）与 `Content-Length`（`2024-11-05`）UTF-8 字节帧；
   - 5 个稳定工具：`kb_add_source`、`kb_status`、`kb_search`、`kb_expand_context`、`kb_feedback`；
   - 一键挂载/卸载：`local-rag install codex|claude|kimi|workbuddy|antigravity [--with-skill]`（自动 `.bak` 备份、键级合并、绝不覆盖其他 MCP）。
6. **企业级安全与合规边界**：
   - 默认依赖严格零 AGPL/GPL（排除 `PyMuPDF`、`MinerU` 本地引擎等）；
   - 内置敏感凭据目录自动屏蔽（`*凭据*` / `*密钥*` / `*secret*` / `*credential*` / `*private_key*` / `*keystore*`）与 `.localragignore` 支持；
   - 防 XML Billion Laughs / Zip Bomb / 符号链接越界，数据库文件强制 `0600` 权限，召回片段带防 Prompt Injection 边界隔离；
   - 扫描版 PDF 默认安全标记 `ocr_required` 且零外网请求；仅当显式导出 `LOCAL_RAG_OCR_PLUGIN=mineru` 与个人 `MINERU_API_TOKEN` 时启用可选 MinerU v4 插件。

---

## 3 分钟快速开始

```bash
# 1. 克隆并一键初始化（创建隔离 .venv + 离线中文语义依赖；国内可加 --mirror 走清华源）
git clone https://github.com/trend-ever/local_rag_mcp.git
cd local_rag_mcp
bash scripts/setup.sh --mirror    # 或 --zero-dep 仅用纯标准库

# 2. 一键挂载到你的 AI 客户端（自动备份原配置）
local-rag install antigravity     # 或 codex --with-skill / claude --with-skill / kimi / workbuddy

# 3. 导入本地文档并开始检索（国内首次拉取 95MB ONNX 权重建议配镜像）
export HF_ENDPOINT=https://hf-mirror.com
local-rag add ~/Documents/你的文档目录
local-rag status -p
local-rag search "你的问题" -p
local-rag compare "你的问题" --style evidence_card -p
```

- 完整安装与进阶配置请看：[INSTALL_AND_USE.md](INSTALL_AND_USE.md)
- 5 分钟交互演示说明请看：[QUICKSTART_5MIN.md](QUICKSTART_5MIN.md)

---

## 本地演示与全量测试

```bash
# 30 秒端到端演示剧本（使用 sample_docs/ 脱敏样本，零 API Key）
PYTHONPATH=src python3 scripts/demo_walkthrough.py

# 零依赖系统 Python 全量测试（TC-D01 ~ TC-D14）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 增强 .venv 全量测试（含 local_onnx 真语义与 4 策略臂解锁验证）
PYTHONPATH=src .venv/bin/python3 -m unittest discover -s tests -v
```

---

## 跨平台文档支持

| 平台 | `.md/.txt/.csv/.tsv/.json/.docx/.pptx/.xlsx` | `.pdf` |
| :--- | :--- | :--- |
| **macOS** | 零依赖开箱可用（装 `openpyxl` 时优先使用） | 优先 `pypdf[crypto]`/`pdfplumber`；已装 Xcode CLT 时自动回退原生 `PDFKit` |
| **Linux / Windows** | 零依赖开箱可用 | 需安装 `pypdf[crypto]`（`setup.sh` 默认已装），否则明确报 `extractor_missing` |

> 注：旧版二进制 `.doc` / `.xls` / `.ppt` 归入后续迭代；纯扫描 PDF 默认标记 `ocr_required`（零外网），可按需配置可选 MinerU OCR 插件。

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for optional third-party dependency attributions.
