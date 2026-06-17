# 智能语音阅读问答 Agent

> 基于 ReAct 架构的全链路听书 Agent：自动搜索 → 下载 → TTS 朗读 → RAG 问答，支持多模态图文检索、层次化实体摘要、Adaptive RAG 联网兜底，并留有 ESP32-S3 语音终端接口。

---
前端迎来更新
<img width="3840" height="2158" alt="image" src="https://github.com/user-attachments/assets/d1774234-9dae-4ce9-9996-408d7d99f41f" />
<img width="3840" height="2160" alt="image" src="https://github.com/user-attachments/assets/14527c78-fbc1-4091-a5db-370ecc99df65" />
<img width="3840" height="2160" alt="image" src="https://github.com/user-attachments/assets/54dd4f12-6611-4de5-beb7-644034a39a87" />


## ✨ 项目亮点

| 特性 | 说明 |
|---|---|
| **Agent Harness** | ReAct 循环 + Tool Use 多工具并发，Multi-Agent 子任务隔离，三层上下文压缩支持无限轮次对话 |
| **多模态 RAG** | Vision LLM 解析书籍图表（单本教材提取 117 张图片描述），文字+图像联合检索 |
| **层次化检索** | 实体摘要层（HTSIR 简化版）解决小说人物碎片化问题；Adaptive RAG 置信度兜底触发联网搜索 |
| **高性能推理** | BGE-M3 + BM25 混合召回（RRF）+ Cross-Encoder 精排，GPU 加速端到端延迟 **3.5s → 330ms（10.6x）** |
| **多格式摄取** | epub / mobi / azw3 / pdf / docx 五种格式，Calibre CLI 转换 Kindle 格式，已索引 **300+ 本书** |
| **MCP 集成** | RAG 能力封装为标准 MCP Server，兼容 Claude Desktop、GitHub Copilot 等 |
| **评测验证** | 自建评测框架，300+ 本书 10+ 种类型，**Rerank@5 = 95%** |
| **Session 持久化** | 对话历史跨进程恢复，`/new` 归档旧会话 |
| **TTS 朗读** | lue + Edge TTS（默认）或 **GPT-SoVITS 声音克隆**（本地推理，任意音色），支持调速/翻页/书签 |
| **可拓展** | FastAPI + WebSocket 服务端预留 ESP32-S3 语音交互接口 |

---

## 📐 整体架构

```
用户输入（CLI / Web / ESP32-S3）
         ↓
   FastAPI + WebSocket
         ↓
   ReAct Agent Loop (main.py)
   ├── Tool Use / Function Calling
   ├── Multi-Agent 子任务隔离
   └── 三层上下文压缩
         ↓
   ┌─────────────────────────────────┐
   │         工具层                  │
   │  search_book  → ZLibrary/鸠摩  │
   │  download_file → Playwright    │
   │  play_book    → WSL lue TTS    │
   │  index_book   → 多格式摄取     │
   │  ask_book     → 多模态RAG      │
   │  web_search   → DuckDuckGo     │
   │  build_entity → 实体摘要层     │
   └─────────────────────────────────┘
         ↓
   RAG Pipeline
   BGE-M3 Embedding + BM25
   RRF Fusion → Reranker
   置信度判断 → 联网兜底
         ↓
   FAISS 索引 + SQLite 书库
```

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/righter37/BookMind.git
cd BookMind
```

### 2. 环境配置

**主环境（Agent + 爬虫）：**

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**GPU 推理环境（RAG + 服务器）：**

```bash
conda create -n mcp_rag python=3.11 -y
conda activate mcp_rag
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install sentence-transformers faiss-cpu rank-bm25 beautifulsoup4 \
            pymupdf python-docx pillow fastapi "uvicorn[standard]" \
            anthropic httpx ddgs jieba mcp
```

### 3. 配置 API Key

在 `learn-claude-code-main/.env` 中填写：

```env
ANTHROPIC_BASE_URL=https://api.moonshot.cn/anthropic/v1/
MODEL_ID=moonshot-v1-32k
```

### 4. 下载模型

```bash
# BGE-M3 embedding 模型（~2.3GB）
# BGE-Reranker-Base（~1.1GB）
# 放置到 models/BAAI/bge-m3 和 models/BAAI/bge-reranker-base
```

> 可通过 HuggingFace 或 ModelScope 下载，详见 [模型下载](#模型下载)。

### 5. 配置 Playwright（书籍搜索）

```bash
venv\Scripts\playwright install chromium
```

### 6. 配置 lue TTS（WSL 环境）

lue 是一个 TUI 听书播放器，通过 Microsoft Edge TTS 实现高质量语音朗读，支持翻页、调速、书签等操作。

```bash
# 在 WSL Ubuntu-22.04 内执行
python3 -m venv ~/lue-wslenv
~/lue-wslenv/bin/pip install lue edge-tts
```

> ⚠️ **必须使用 WSL Ubuntu-22.04**（不能是 docker-desktop），且必须用虚拟环境内的 Python 启动，否则缺少 edge-tts 依赖。

**使用说明：**
- Agent 调用 `play_book` 后会弹出新的 Windows Terminal 窗口运行 lue
- 首次播放有 **5-10 秒** Edge TTS 预热延迟，属正常现象
- 界面出现后按 **Shift 切换为英文输入法**，再按 `p` 开始朗读
- 常用快捷键：`p` 播放/暂停，`[` / `]` 调速，`←` / `→` 翻页

**支持格式：** `.epub` `.pdf` `.txt` `.docx` `.html` `.rtf` `.md`（不支持 `.mobi`，需先转换）

---

### 7. 声音克隆（GPT-SoVITS，可选）

除默认的 Edge TTS 外，lue 支持接入 **GPT-SoVITS** 实现个性化声音克隆——只需提供 3-10 秒参考音频，即可用任意声音朗读书籍。

**架构：**

```
Windows 主机                          WSL2（lue）
┌─────────────────────────┐  HTTP:9880  ┌──────────────────────┐
│ GPT-SoVITS API Server   │ ◄─────────► │ lue + gptsovits_tts  │
│ api_v2.py（GPU 推理）    │            └──────────────────────┘
└─────────────────────────┘
```

**启动 GPT-SoVITS 服务端（Windows PowerShell）：**

```powershell
cd E:\BaiduNetdiskDownload\GPT-SoVITS-v3lora-20250401
runtime\python api_v2.py -a 0.0.0.0 -p 9880
```

**在 WSL 中配置参考音频：**

```bash
export GPTSOVITS_URL="http://$(ip route show default | awk '{print $3}'):9880"
export GPTSOVITS_REF_AUDIO="E:\\your_voice_sample.wav"   # 3-10秒参考音频
export GPTSOVITS_PROMPT_TEXT="参考音频中说的文字内容"
export GPTSOVITS_PROMPT_LANG="zh"
```

**使用克隆声音朗读：**

```bash
# Edge TTS（默认，在线，快）
lue /mnt/e/books/三体.epub

# GPT-SoVITS（本地，声音克隆，高质量）
lue --tts gptsovits /mnt/e/books/三体.epub
```

| | Edge TTS | GPT-SoVITS |
|---|---|---|
| 速度 | <1s/句 | 5-30s/句 |
| 声音 | 预设音色 | **任意克隆** |
| 网络 | 需要联网 | 完全本地 |
| GPU | 不需要 | 需要 CUDA |

> 项目地址：[E:\lue-main](E:\lue-main)，详细配置见 `docs/gptsovits/GPTSOVITS_SETUP.md`

---

## 💻 启动方式

### CLI 模式（调试推荐）

```bash
venv\Scripts\python main.py
```

```
你 >> 三体
Agent >> 正在搜索《三体》...
[搜索结果] Z-Library 找到 5 个结果...
```

### Web 模式（浏览器访问）

```bash
# 使用 GPU 推理环境启动服务器
conda run -n mcp_rag python -m uvicorn app:app --host 127.0.0.1 --port 8002
```

然后访问 **http://localhost:8002**

### MCP Server 模式（Claude Desktop 等）

```bash
conda run -n mcp_rag python rag_mcp_server.py
```

在 `claude_desktop_config.json` 中添加：

```json
{
  "mcpServers": {
    "listenbook-rag": {
      "command": "conda",
      "args": ["run", "-n", "mcp_rag", "python",
               "绝对路径/rag_mcp_server.py"]
    }
  }
}
```

---

## 📚 使用指南

### 听书流程

```
你 >> 我想听《三体》
Agent >> 检查本地... 未找到，开始搜索
       >> 找到 epub 版本，是否下载？
你 >> 是
Agent >> 下载完成，正在播放...
```

### 书籍问答

```
你 >> 三体中的水滴是什么
Agent >> [rerank 召回 8 段，置信度: 0.96]
       >> 水滴是三体文明派往太阳系的探测器...
       >> 💡 此书尚未建立实体摘要层，需要更全面的问答可以告诉我，约10分钟建好
```

### 实体摘要层（DLC）

```
你 >> 帮我建立三体的实体摘要
Agent >> 正在提取高频实体：程心、罗辑、智子、水滴...
       >> 生成实体摘要中（约10分钟）...
       >> 完成！新增 10 个实体摘要，下次问"水滴是什么"会更准确
```

### Session 管理

```
/new        开始新对话（旧对话自动存档）
/sessions   查看历史对话列表
q           退出（自动保存）
```

### 批量索引书库

```bash
venv\Scripts\python scripts/batch_index.py E:/ebooks --max-chunks 5000
```

---

## 🔬 RAG 技术细节

### 检索管线

```
问题
 ↓
BGE-M3 Embedding（1024维）→ FAISS 向量检索
BM25 字级分词检索
 ↓ RRF 融合
候选 Top-20
 ↓ BGE-Reranker-Base 精排
Top-K 结果 + 置信度分数
 ↓ 置信度 < 0.3 → 触发 web_search
最终回答
```

### 多模态摄取

- PDF/epub 中的图片 → PyMuPDF 提取 → Vision LLM 生成描述 → 作为文本 chunk 入索引
- 支持图表、示意图、插图的语义检索

### 层次化索引（HTSIR 简化版）

```
原始 chunks（500字）
     +
实体摘要 chunks（[实体摘要: 程心] 全书所有描述汇总）
     ↓
同一个 FAISS 索引，自动命中最相关层次
```

### 评测结果

| 类型 | 代表书目 | Rerank@5 |
|---|---|---|
| 经济（6本）| 小岛经济学、曼昆... | **100%** |
| 心理 | 思考，快与慢 | **100%** |
| 历史 | 枪炮、病菌与钢铁 | 98% |
| 科幻 | 三体全集 | 96% |
| 散文 | 朝花夕拾 | 95% |
| 文学 | 战争与和平 | 92% |
| **平均** | **300+本书 10+种类型** | **95%** |

---

## ⚙️ 工具列表

| 工具 | 说明 |
|---|---|
| `search_book` | Z-Library + 鸠摩搜书双源搜索 |
| `download_file` | Playwright 带 Cookie 下载 |
| `play_book` | WSL lue TTS 朗读，弹出新窗口 |
| `check_local` | SQLite + 文件系统双重检查 |
| `list_library` | 列出所有已下载 + 已索引书籍 |
| `index_book` | 多格式解析 → 分块 → 向量化 |
| `ask_book` | 混合 RAG + Reranker + 置信度 |
| `build_entity_summaries` | 实体摘要层构建（可选 DLC）|
| `web_search` | DuckDuckGo 联网兜底 |
| `task` | 派发子 Agent，隔离上下文 |
| `todo` | 任务进度管理 |

---

## 🔧 模型下载

```bash
# BGE-M3
huggingface-cli download BAAI/bge-m3 --local-dir models/BAAI/bge-m3

# BGE-Reranker-Base
huggingface-cli download BAAI/bge-reranker-base --local-dir models/BAAI/bge-reranker-base
```

国内镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download BAAI/bge-m3 \
  --local-dir models/BAAI/bge-m3
```

---

## 📱 ESP32-S3 拓展（规划中）

硬件终端通过 WiFi 调用 FastAPI 接口，实现语音交互：

```
麦克风 → INMP441（I2S）
     ↓ RNNoise 降噪（利用 ESP32-S3 神经网络加速器）
     ↓ ASR 发送到服务端
     ↓ Agent 处理
     ↓ TTS 音频流返回
扬声器 → MAX98357A（I2S）
```

---

## 📁 目录结构

```
listenBookAgent/
├── main.py              # Agent 主循环 + 工具定义
├── app.py               # FastAPI + WebSocket 服务端
├── rag_mcp_server.py    # MCP Server
├── eval_framework.py    # RAG 评测框架
├── tools/
│   ├── rag.py           # RAG 核心（检索 + 实体摘要 + 多模态）
│   ├── zlibrary.py      # Z-Library 爬虫
│   ├── jiuemo.py        # 鸠摩搜书爬虫
│   ├── downloader.py    # Playwright 下载器
│   ├── player.py        # lue TTS 播放器
│   ├── library.py       # SQLite 书库管理
│   └── websearch.py     # DuckDuckGo 联网搜索
├── scripts/
│   └── batch_index.py   # 批量索引脚本
├── models/              # 本地模型（不入 Git）
├── books/               # 下载书库（不入 Git）
├── index/               # FAISS 索引（不入 Git）
└── .sessions/           # 对话历史（不入 Git）
```

---

## 📝 .gitignore 建议

```
models/
books/
index/
.sessions/
.transcripts/
*.db
.zlibrary_cookies.json
.jiuemo_cookies.json
venv/
__pycache__/
*.pyc
```

---

## 📄 License

MIT
