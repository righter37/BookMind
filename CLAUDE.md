# 听书 Agent — Claude 上下文

## 项目目标

用户输入书名 → Agent 自动搜索、下载、在新窗口用 lue 朗读，支持对书籍内容 RAG 问答。

## 启动方法

**CLI 模式（推荐调试用）：**
```bash
venv\Scripts\python main.py
```

**Web 前端模式（FastAPI + WebSocket）：**
```bash
venv\Scripts\uvicorn app:app --reload
# 然后访问 http://localhost:8000
```

app.py 在 e:\audio_agent_v1\ 目录，不在本项目目录。

## 运行环境

- **Agent 本体**：Windows Python，venv 在 `e:\listenBookAgent\venv\`
- **API**：Kimi（moonshot），配置在 `learn-claude-code-main\.env`（ANTHROPIC_BASE_URL + MODEL_ID）
- **lue 播放器**：WSL Ubuntu-22.04，通过 `wt.exe` 弹出新窗口运行
- **lue 安装位置**：WSL 内 `~/lue-wslenv/bin/python3 -m lue`（非 `/usr/local/bin/lue`，后者用系统 Python，没有 edge-tts）
- **WSL 发行版**：必须指定 `-d Ubuntu-22.04`，默认 distro 是 docker-desktop（没有 bash）

## 当前实现的工具

| 工具 | 文件 | 说明 |
|------|------|------|
| `search_book` | `tools/zlibrary.py` + `tools/jiuemo.py` | Z-Library 优先，鸠摩备用，Playwright 爬虫 |
| `download_file` | `tools/downloader.py` | Playwright 带 cookie 下载到 `books/`，成功后写入 library.db |
| `play_book` | `tools/player.py` | `wt.exe wsl -d Ubuntu-22.04` 弹新窗口跑 lue |
| `check_local` | `main.py` | 先查 SQLite，再扫文件系统兜底 |
| `list_library` | `main.py` | 列出所有已下载书籍，自动同步磁盘文件到 DB |
| `index_book` | `tools/rag.py` | epub→分块→sentence-transformers→FAISS 索引，保存到 `index/` |
| `ask_book` | `tools/rag.py` | FAISS 检索相关段落，LLM 回答 |
| `task` | `main.py` | 派发子 Agent，独立 messages=[]，串行执行，结果摘要回父 Agent |
| `todo` | `main.py` | 任务进度管理，超 3 轮未更新会注入提醒 |

## 书库管理（SQLite）

- 数据库文件：`library.db`（根目录）
- 模块：`tools/library.py`
- 核心函数：`add_book` / `search_local` / `list_all` / `sync_from_disk` / `remove_missing`
- `sync_from_disk()`：扫 `books/` 目录把未入库的文件补录，解决历史文件不在 DB 里的问题
- `check_local` 和 `list_library` 调用前都会先 sync

## 架构说明

**三层上下文压缩：**
1. `micro_compact`：每轮静默替换旧 tool_result 内容为占位符，保留最近 3 条
2. `auto_compact`：token 超 20000 时，存档到 `.transcripts/`，LLM 摘要替换所有消息
3. 子 Agent 隔离：每个 task 独立 messages=[]，只把最终摘要返回父 Agent

**多工具并发调用防御：**
- Agent 一轮可能同时调多个工具（如同时 index 多本书）
- 任何工具抛异常都用 try/except 捕获，返回错误字符串而不是中断循环
- 循环结束后做完整性检查：每个 tool_use_id 都有对应 tool_result，缺的补 `[未执行]`
- 防止 API 400（"tool_use without tool_result"）

**子 Agent：**
- `run_subagent(prompt)` 独立执行搜索+下载
- 只有 `search_book` 和 `download_file` 两个工具，不能再派生子任务
- 最多循环 10 次，返回最后一条文本摘要给父 Agent

## 关键技术细节

**Z-Library**
- cookie 保存在 `tools/.zlibrary_cookies.json`
- 搜索 URL 格式：`/s/{query}`
- 书籍信息在 Web Component `<z-bookcard>` 的属性里（extension/filesize/href/download）
- `download_url` 直接从搜索结果的 `download` 属性获取，无需跳详情页

**下载器（downloader.py）**
- `expect_download` 必须在 `page.goto()` 之前注册，否则下载事件已触发会丢失
- `page.goto()` 遇到下载链接会抛 "Download is starting"，这是正常的，忽略即可
- 下载成功后调 `library.add_book()` 写入 SQLite

**lue 播放器**
- lue 是 TUI 程序，必须在真实终端里运行，不能 subprocess 静默执行
- 通过 `wt.exe` 弹出新 Windows Terminal 窗口
- 文件名含括号/感叹号等特殊字符时，必须用 `shlex.quote()` 处理 WSL 路径
- 用户需要在新窗口切换英文输入法后按 `p` 开始朗读
- 第一次播放有 5-10 秒 Edge TTS 预热延迟，属正常现象

**lue 支持的格式**：`.epub` `.pdf` `.txt` `.docx` `.html` `.rtf` `.md`（不支持 `.mobi`）

**Windows → WSL 路径转换**：`E:\foo\bar` → `/mnt/e/foo/bar`（见 `tools/player.py`）

**API 限流处理**
- Kimi API 会触发 429，主循环和子 Agent 都有重试逻辑
- httpx 设置了 90s 读超时（connect 10s），防止 API 无响应时永久挂起
- 重试最多 5 次，每次等待 15/30/45/60/75 秒

**RAG**
- 索引保存在 `index/{书名}/`（faiss 文件 + chunks json）
- 分块大小约 500 字，sentence-transformers 本地向量化
- FAISS IndexFlatIP 内积检索，默认召回 5 段

## 已完成的模块

- [x] ReAct Agent Loop（main.py）
- [x] 子 Agent 上下文隔离（task 工具）
- [x] 三层上下文压缩
- [x] Z-Library + 鸠摩搜书
- [x] Playwright 下载（expect_download 竞态修复）
- [x] lue 播放器集成
- [x] RAG 问答（epub→FAISS→LLM）
- [x] SQLite 书库管理
- [x] 多工具并发调用防御（tool_result 完整性保障）
- [x] FastAPI + WebSocket 前端（在 e:\audio_agent_v1\）

## 待完成

- [ ] mobi 格式支持（需 Calibre 转换）
- [ ] 真正的并行下载（async_playwright 重构，目前串行）
- [ ] 移除 app.py 里的 DEBUG 日志

## 踩过的坑

1. `wsl --` 默认用 docker-desktop distro，没有 bash → 加 `-d Ubuntu-22.04`
2. `/usr/local/bin/lue` shebang 是系统 Python，没有 edge-tts → 改用 `~/lue-wslenv/bin/python3 -m lue`
3. `bash -l -c` 会加载 conda 环境干扰运行 → 直接指定完整 python 路径
4. lue 界面键盘无响应 → 中文输入法拦截，需切英文输入（Shift）
5. Z-Library 搜索用 `data-href` 不是 `href`，书名在 slot 子元素里
6. `asyncio.wait_for` 超时会破坏 WebSocket 内部状态导致死锁 → 改用独立 receiver task
7. 多工具调用时某个 handler 抛异常会中断 results 循环，导致 API 400 → 双层防御（try/except + 完整性检查）
8. 旧书未入库导致 list_library 看不到 → sync_from_disk() 补录
9. Playwright 下载竞态：`wait_for_event` 在 `goto` 后注册会错过事件 → 用 `expect_download` context manager
