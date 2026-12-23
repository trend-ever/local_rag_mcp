# `local-rag` 本地知识库 MCP 分发与使用指南

> **版本**：`v0.0.1-alpha`（含零 API Key 离线中文语义 `local_onnx` + 一键多端安装器 + 可选 MinerU OCR 插件）  
> **定位**：无 Docker、单文件 SQLite WAL、面向中文复杂办公/研报文档（PDF/Word/Excel/PPT/Markdown/TXT/CSV/JSON），支持双粒度混合检索与盲测 A/B 偏好自调优的本地 MCP 插件。  
> **协议**：[Apache License 2.0](LICENSE)（纯宽松依赖，零 AGPL）。

---

## 一、环境要求

- **操作系统**：macOS（Apple Silicon / Intel）、Linux（Windows 可通过 `python -m local_rag` 直接运行）
- **Python**：`>= 3.9`
- **两种运行模式按需选**：
  - **推荐模式（完整增强版，零 API Key 离线中文真语义）**：运行 `setup.sh` 自动创建隔离 `.venv`，安装 `fastembed`、`onnxruntime`、`numpy`、`pypdf[crypto]`、`openpyxl`、`rjieba`（全部为 MIT / Apache-2.0 / BSD 宽松许可证，无 AGPL）。首次向量化会自动下载 `BAAI/bge-small-zh-v1.5`（约 95 MB）到 `~/.local-rag/models`，此后全程断网离线可用。
  - **极速零依赖模式（`--zero-dep`）**：不安装任何第三方包，仅靠 Python 标准库 + SQLite FTS5 即可跑通全文检索与 A/B 对比（适合临时演示或受限环境）。

---

## 二、3 分钟快速安装与启用

### 第 1 步：解压并一键初始化（macOS / Linux）

```bash
git clone https://github.com/trend-ever/local_rag_mcp.git
cd local_rag_mcp

# 方式 A（推荐）：安装离线中文语义 + PDF/中文分词增强依赖（国内网络建议加 --mirror）
bash scripts/setup.sh --mirror

# 方式 B：纯零依赖体验（不装任何 pip 包）
# bash scripts/setup.sh --zero-dep
```

若提示 `~/.local/bin` 不在 `PATH` 中，将其加入 `~/.zshrc` 或 `~/.bashrc`：

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

> **Windows PowerShell 手动初始化**：
> ```powershell
> python -m venv .venv
> .\.venv\Scripts\pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "pypdf[crypto]" openpyxl rjieba numpy fastembed
> $env:PYTHONPATH = "$PWD\src"
> .\.venv\Scripts\python -m local_rag --version
> ```

### 第 2 步：一键挂载到你的 AI 客户端（自动备份原配置，不覆盖其他 MCP）

```bash
# 按你正在使用的客户端选一条执行：
local-rag install antigravity                 # 写入 ~/.gemini/config/mcp_config.json
local-rag install codex --with-skill          # 写入 ~/.codex/config.toml 并注入 AGENTS.md 规范
local-rag install claude --with-skill         # 写入 ~/.claude.json 并注入 CLAUDE.md 规范
local-rag install claude --project-dir . --with-skill   # 仅当前项目 .mcp.json
local-rag install kimi                        # 写入 ~/.kimi/mcp.json
local-rag install workbuddy                   # 写入 ~/.workbuddy/mcp.json
```

执行后**重启或重载对应客户端的 MCP 服务**即可生效。  
如需随时临时关闭/卸载（同样自动 `.bak` 备份且保留其他 MCP）：

```bash
local-rag uninstall antigravity   # 或 codex / claude / kimi / workbuddy
```

*(如需手工粘贴 JSON/TOML，配置模板位于 `configs/` 目录。)*

### 第 3 步：导入本地文档目录并开始使用

```bash
# 如国内下载 HuggingFace 模型慢，首次执行前可先配国内镜像：
export HF_ENDPOINT=https://hf-mirror.com

# 1. 导入本地文件夹（支持增量更新、改名零重算、默认自动跳过 *凭据*/*credential* 目录）
local-rag add ~/Documents/你的文档目录

# 如需排除特定子目录或限定后缀：
# local-rag add ~/Documents/知识库 --exclude "历史留档*" --include-ext .md,.txt,.pdf,.docx,.pptx,.xlsx,.csv

# 2. 查看建库状态、向量覆盖率与 4 条策略臂状态
local-rag status -p

# 3. 终端快速检索与盲测 A/B 对比
local-rag search "跨境商户准入对结算账户有什么要求？" -p
local-rag compare "从零搭建生产服务器有哪些关键注意事项？" --style evidence_card -p
```

挂载进 AI 客户端（Antigravity / Codex / Claude Code 等）后，直接用自然语言调用 5 个 MCP 工具即可：
- *“用 local-rag 把 `~/Documents/研报` 加进知识库，告诉我哪些文件被跳过了”*（调用 `kb_add_source`）
- *“查一下 local-rag 知识库状态”*（调用 `kb_status`）
- *“用 local-rag 查一下：……（可选：用对比模式给我看不同检索视角）”*（调用 `kb_search`）
- *“把刚才命中片段前后再扩读两段原文”*（调用 `kb_expand_context`）
- *“这轮我更偏好 A，记录反馈”*（调用 `kb_feedback`，驱动 L2-MAP Bradley-Terry 越用越准）

---

## 三、常用命令速查

| 场景 | 命令 |
| :--- | :--- |
| 跑 30 秒端到端演示（使用自带脱敏样本文档，零 API Key） | `PYTHONPATH=src .venv/bin/python3 scripts/demo_walkthrough.py` |
| 导入 / 增量更新目录（含自动补算缺失向量） | `local-rag add <目录路径>` |
| 同步清理源目录已删除的文档 | `local-rag add <目录路径> --prune-missing` |
| 查看知识库状态与各问题桶胜出策略 | `local-rag status -p` |
| 单路日常检索（带章节面包屑与余弦分） | `local-rag search "<问题>" -p` |
| 强制盲测 A/B 对比（`evidence_card` 或 `dual_answer`） | `local-rag compare "<问题>" --style dual_answer -p` |
| 扩读某个命中块或盲测句柄 `REF-...` 上下文 | `local-rag expand <chunk_id或REF句柄> --before 1 --after 2 -p` |
| 提交偏好反馈（`A` / `B` / `tie` / `both_bad`） | `local-rag feedback <CMP-ID> A --note "A 定位条款更准"` |
| 一键重置调优权重（自动留存快照） | `local-rag reset --reason "清空测试投票"` |
| 启动终端交互式问答循环 | `local-rag chat` |
| 运行全量自动化验收测试（TC-D01 ~ TC-D14） | `PYTHONPATH=src .venv/bin/python3 -m unittest discover -s tests -v` |

---

## 四、进阶配置（按需选配）

### 1. 切换 Embedding 轨道
优先级默认自动选择：**外部 API Key > 本机 `local_onnx`（零 Key 离线）> `bm25_only`**。常用环境变量：

```bash
# 强制指定模式：local_onnx | api | bm25_only | local_hash_demo
export LOCAL_RAG_EMBED_MODE=local_onnx

# 切换更强的本地 ONNX 中文模型（默认 BAAI/bge-small-zh-v1.5，512 维）
export LOCAL_RAG_ONNX_MODEL=BAAI/bge-base-zh-v1.5

# 或改接通义 DashScope / OpenAI / 本机 Ollama（如 http://127.0.0.1:11434/v1）
export LOCAL_RAG_EMBED_MODE=api
export LOCAL_RAG_EMBED_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export LOCAL_RAG_EMBED_MODEL="text-embedding-v3"
export LOCAL_RAG_EMBED_API_KEY="你的个人Key"   # 严禁写入代码或提交 Git
```
> 切换向量模型后，无需删库，重新执行一次 `local-rag add <目录>` 即可自动补算新模型向量。

### 2. 扫描版 PDF 可选 OCR 插件（默认严格关闭、零外网）
默认遇到纯扫描无文字层 PDF 会安全标记 `ocr_required` 并跳过。如需开启 MinerU v4 云端 OCR：

```bash
export LOCAL_RAG_OCR_PLUGIN=mineru
export MINERU_API_TOKEN="你的个人MinerU_Token"
local-rag add ~/Documents/扫描PDF目录
```

### 3. 静音模式与目录排除
- 在自动编码流程中不想触发对比卡：设置 `export LOCAL_RAG_SILENT=1`。
- 排除不想建库的目录：在知识库根目录新建 `.localragignore`（语法同 `.gitignore`，如写入 `历史留档/`、`*.tmp`）。
- **内置敏感防护**：无论是否配置 `.localragignore`，系统始终自动跳过 `*凭据*`、`*密钥*`、`*secret*`、`*credential*`、`*private_key*`、`*keystore*` 目录。

---

## 五、常见问题排查

1. **首次运行 `add` 下载模型卡住？**
   - 首次会从 HuggingFace 下载约 95 MB 的 `BAAI/bge-small-zh-v1.5` ONNX 权重到 `~/.local-rag/models`；请先执行 `export HF_ENDPOINT=https://hf-mirror.com` 后重试。
2. **几百份文档首次向量化需要多久？**
   - 在 Apple Silicon M 系列本机 CPU 上，约 **60–80 切块/秒**（约 600 篇 / 2.9 万切块首次全量补算约 10–12 分钟），支持**逐文档断点续传**；后续增量改动只算变动文档，秒级完成。
3. **数据存在哪里？如何彻底清理？**
   - 索引数据库位于 `~/.local-rag/meta.db`（权限 `0600`），离线模型缓存位于 `~/.local-rag/models`。彻底清理只需卸载 MCP 后删除 `~/.local-rag` 与解压目录即可，零系统残留。
