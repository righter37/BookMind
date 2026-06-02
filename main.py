#!/usr/bin/env python3
"""
听书Agent - Step 1
基于 s01_agent_loop，把工具换成听书场景。
agent_loop 本身一行没变，只换了 SYSTEM / TOOLS / TOOL_HANDLERS。
"""

import os
import json
import time
import httpx
import concurrent.futures
from pathlib import Path
from anthropic import Anthropic
from dotenv import load_dotenv

# 复用 learn-claude-code-main 的 .env（API Key、MODEL_ID、BASE_URL）
_env_path = os.path.join(os.path.dirname(__file__), "learn-claude-code-main", ".env")
load_dotenv(_env_path, override=True)

# 禁用系统代理：moonshot.cn 是国内地址，不需要代理
client = Anthropic(
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
    http_client=httpx.Client(
        trust_env=False,
        timeout=httpx.Timeout(90.0, connect=10.0),
    ),
)
MODEL = os.environ["MODEL_ID"]

SUBAGENT_SYSTEM = """你是一个搜索+下载助手，独立完成单本书的搜索和下载。

步骤：
1. 用 search_book 搜索书名，指定 epub 格式
2. 从结果中选最合适的版本（epub 优先，同格式选文件最小的）
3. 用 download_file 下载

完成后一句话汇报：成功给出文件路径，失败说明原因。"""

SYSTEM = """你是一个听书助手，帮用户完成找书→下载→播放的完整流程。

流程：
1. 先用 todo 工具写下本次任务的步骤，标记第一步为 in_progress
2. 用 check_local 检查本地是否已有这本书
   - 有 → 直接用 play_book 播放，跳过搜索和下载
   - 没有 → 继续下面的流程
3. 用 search_book 搜索书籍，把结果展示给用户
4. 用户确认后，为每本书单独调用一个 task 工具，prompt 只需包含书名（子 Agent 会自行搜索+下载）。多本书同时发出多个 task，最多 3 个并发
5. 下载成功后，用 play_book 播放
6. 每完成一步，用 todo 更新进度

6. 用户问书里的问题时（Adaptive RAG）：
   - 先用 index_book 建立索引（若已建立则跳过）
   - 用 ask_book 召回相关段落，根据段落内容回答
   - 若 ask_book 返回"置信度低"警告，或问题超出书本范围（作者背景、历史背景、跨书比较），自动调用 web_search 补充

注意：
- 每步开始前把该步标记为 in_progress，完成后标记为 completed
- 下载前必须先得到用户确认
- play_book 的 file_path 必须是完整的 Windows 路径
- 用中文回复"""

# ── s06 上下文压缩：三层机制 ──
TRANSCRIPT_DIR = Path(__file__).parent / ".transcripts"
COMPACT_THRESHOLD = 20000  # token 估算超过这个值触发 auto_compact
KEEP_RECENT = 3             # micro_compact 保留最近几条 tool_result


def estimate_tokens(messages: list) -> int:
    """粗略估算 token 数：4个字符≈1个token"""
    return len(str(messages)) // 4


def micro_compact(messages: list) -> list:
    """
    Layer 1：把较早的 tool_result 替换成占位符，保留最近 KEEP_RECENT 条。
    每轮都跑，静默执行，不打扰用户。
    """
    tool_results = []
    for msg_idx, msg in enumerate(messages):
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for part_idx, part in enumerate(msg["content"]):
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    tool_results.append((msg_idx, part_idx, part))

    if len(tool_results) <= KEEP_RECENT:
        return messages

    # 建立 tool_use_id → tool_name 的映射
    tool_name_map = {}
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if hasattr(block, "type") and block.type == "tool_use":
                        tool_name_map[block.id] = block.name

    # 把旧的 tool_result 替换成占位符
    for _, _, result in tool_results[:-KEEP_RECENT]:
        if isinstance(result.get("content"), str) and len(result["content"]) > 100:
            tool_id = result.get("tool_use_id", "")
            tool_name = tool_name_map.get(tool_id, "unknown")
            result["content"] = f"[Previous: used {tool_name}]"

    return messages


def auto_compact(messages: list) -> list:
    """
    Layer 2：token 超阈值时触发。
    把完整对话存档到 .transcripts/，然后让 LLM 总结，用摘要替换所有消息。
    """
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with open(transcript_path, "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(json.dumps(msg, default=str, ensure_ascii=False) + "\n")
    print(f"\033[33m[auto_compact] 对话已存档: {transcript_path}\033[0m")

    # 让 LLM 总结对话
    conversation_text = json.dumps(messages, default=str, ensure_ascii=False)[:60000]
    response = client.messages.create(
        model=MODEL,
        messages=[{"role": "user", "content":
            "请用中文总结以下对话，保留：1）已完成的操作，2）当前状态，3）关键信息（书名/路径/用户偏好）。简洁但不丢失关键细节。\n\n" + conversation_text}],
        max_tokens=1000,
    )
    summary = response.content[0].text
    print(f"\033[33m[auto_compact] 压缩完成，摘要长度: {len(summary)} 字\033[0m")

    return [
        {"role": "user",      "content": f"[对话已压缩，原始记录: {transcript_path}]\n\n{summary}"},
        {"role": "assistant", "content": "已获取上下文摘要，继续为您服务。"},
    ]


# ── TodoManager（来自 s03）──
class TodoManager:
    def __init__(self):
        self.items = []

    def update(self, items: list) -> str:
        validated = []
        in_progress_count = 0
        for i, item in enumerate(items):
            text = str(item.get("text", "")).strip()
            status = str(item.get("status", "pending")).lower()
            item_id = str(item.get("id", str(i + 1)))
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"id": item_id, "text": text, "status": status})
        if in_progress_count > 1:
            raise ValueError("只能有一个 in_progress 任务")
        self.items = validated
        rendered = self.render()
        print(f"\033[36m{rendered}\033[0m")  # 青色显示进度
        return rendered

    def render(self) -> str:
        if not self.items:
            return "No todos."
        markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        lines = [markers[t["status"]] + f" {t['text']}" for t in self.items]
        done = sum(1 for t in self.items if t["status"] == "completed")
        lines.append(f"({done}/{len(self.items)} 完成)")
        return "\n".join(lines)

TODO = TodoManager()

# ── 工具定义 ──
TOOLS = [
    {
        "name": "todo",
        "description": "更新任务进度列表，每步开始标记 in_progress，完成标记 completed",
        "input_schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id":     {"type": "string"},
                            "text":   {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
                        },
                        "required": ["id", "text", "status"]
                    }
                }
            },
            "required": ["items"]
        }
    },
    {
        "name": "check_local",
        "description": "检查本地 books/ 目录是否已有匹配的书籍文件，有则返回文件路径",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "书名关键词，模糊匹配"}
            },
            "required": ["title"]
        }
    },
    {
        "name": "search_book",
        "description": "搜索书籍，优先 Z-Library，备用鸠摩搜书。返回包含 download_url 的结果列表",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "书名，可加作者名提高精度"},
                "format": {
                    "type": "string",
                    "enum": ["epub", "mobi", "pdf", "txt"],
                    "description": "希望的格式，默认 epub"
                }
            },
            "required": ["title"]
        }
    },
    {
        "name": "play_book",
        "description": "在新窗口播放已下载的书籍，调用 lue TTS 朗读",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "书籍的 Windows 绝对路径，如 E:\\listenBookAgent\\books\\三体.epub"}
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "build_entity_summaries",
        "description": "为已索引书籍构建实体摘要层（层次化RAG）。提取书中高频实体（人物/地点/物品），用LLM汇总每个实体在全书的所有描述，追加到索引中。适合小说类书籍，解决情节碎片化问题。建议在index_book后调用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "book_name": {"type": "string", "description": "书名"},
                "top_n": {"type": "integer", "description": "提取实体数量，默认15", "default": 15}
            },
            "required": ["book_name"]
        }
    },
    {
        "name": "index_book",
        "description": "为本地书籍建立 RAG 向量索引，支持 epub/txt/md/pdf/docx/mobi/azw3，建立后才能用 ask_book 提问",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "书籍的 Windows 绝对路径"}
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "ask_book",
        "description": "向已索引的书籍提问，召回相关段落后回答",
        "input_schema": {
            "type": "object",
            "properties": {
                "book_name": {"type": "string", "description": "书名（模糊匹配），如 '三体'"},
                "question":  {"type": "string", "description": "要问的问题"},
                "top_k":     {"type": "integer", "description": "召回段落数，默认 5", "default": 5}
            },
            "required": ["book_name", "question"]
        }
    },
    {
        "name": "list_library",
        "description": "列出书库中所有已下载的书籍，包含格式、大小、下载时间",
        "input_schema": {"type": "object", "properties": {}}
    },
    {
        "name": "web_search",
        "description": "搜索网络信息。当 ask_book 返回置信度低的提示，或问题超出书本范围（作者背景、历史背景、跨书比较等），调用此工具补充信息",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "max_results": {"type": "integer", "description": "返回结果数，默认 5", "default": 5}
            },
            "required": ["query"]
        }
    },
    {
        "name": "task",
        "description": "派发搜索+下载任务给子 Agent。每本书一个 task，多个 task 同时发出即可并发执行",
        "input_schema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "书名，子 Agent 会自行搜索并下载最合适的版本"}
            },
            "required": ["prompt"]
        }
    }
]

# 子 Agent 的工具定义（search + download，不能再派生子任务）
SUBAGENT_TOOLS = [
    {
        "name": "search_book",
        "description": "搜索书籍，优先 Z-Library，备用鸠摩搜书。返回包含 download_url 的结果列表",
        "input_schema": {
            "type": "object",
            "properties": {
                "title":  {"type": "string", "description": "书名，可加作者名提高精度"},
                "format": {"type": "string", "enum": ["epub", "mobi", "pdf", "txt"], "description": "希望的格式，默认 epub"}
            },
            "required": ["title"]
        }
    },
    {
        "name": "download_file",
        "description": "下载书籍文件到本地 books/ 目录",
        "input_schema": {
            "type": "object",
            "properties": {
                "download_url": {"type": "string", "description": "直接下载链接"},
                "title":        {"type": "string", "description": "书名，用于生成文件名"},
                "format":       {"type": "string", "description": "文件格式，如 epub、mobi"}
            },
            "required": ["download_url", "title", "format"]
        }
    }
]


# ── 工具实现 ──
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from tools.jiuemo import search as jiuemo_search
from tools.zlibrary import search as zlib_search
from tools.downloader import download as do_download
from tools.player import play as do_play
from tools.rag import index_book as do_index, ask_book as do_ask, build_entity_summaries as do_entity_summary
from tools.websearch import web_search as do_web_search
from tools import browser as _zlib_browser
from tools.library import search_local, list_all, remove_missing, sync_from_disk

BOOKS_DIR = __import__("pathlib").Path(__file__).parent / "books"

def check_local(title: str) -> str:
    """先查 SQLite，再扫文件系统兜底"""
    sync_from_disk()
    rows = search_local(title)
    if rows:
        lines = [f"书库中找到 {len(rows)} 条记录："]
        for r in rows:
            lines.append(f"  [{r['format']}] {r['title']}  {r['file_size_kb']}KB  →  {r['file_path']}")
        return "\n".join(lines)
    # 兜底：文件系统扫描（旧文件未入库时使用）
    if not BOOKS_DIR.exists():
        return "本地书库为空"
    matches = [f for f in BOOKS_DIR.iterdir() if title.lower() in f.name.lower()]
    if not matches:
        return f"本地未找到《{title}》相关文件"
    lines = [f"文件系统找到 {len(matches)} 个文件（未入库）："]
    for f in matches:
        lines.append(f"  {f.name}  →  {f}")
    return "\n".join(lines)


def list_library() -> str:
    """列出所有已下载书籍"""
    sync_from_disk()
    remove_missing()
    rows = list_all()

    # 补充：已建索引但未入 library.db 的书（来自批量索引）
    from tools.rag import _books_json
    indexed_names = set(_books_json().keys())
    db_names = {r['title'] for r in rows}
    index_only = sorted(indexed_names - db_names)

    total = len(db_names) + len(index_only)
    lines = [f"书库共 {total} 本（{len(db_names)} 本已下载，{len(index_only)} 本仅索引可问答）："]
    for r in rows:
        lines.append(f"  [{r['format']}] {r['title']}  {r['file_size_kb']}KB")
    if index_only:
        lines.append(f"\n  已索引可问答（{len(index_only)} 本）：")
        for name in index_only[:20]:
            lines.append(f"  · {name}")
        if len(index_only) > 20:
            lines.append(f"  ...共 {len(index_only)} 本，可直接用 ask_book 提问")
    return "\n".join(lines)


def search_book(title: str, format: str = "") -> str:
    print(f"\033[33m[search_book] 搜索: {title} ({format or '不限格式'})\033[0m")

    results = zlib_search(title, fmt=format)
    source_name = "Z-Library"

    if not results:
        print(f"\033[33m[search_book] Z-Library 无结果，转鸠摩搜书...\033[0m")
        results = jiuemo_search(title, fmt=format)
        source_name = "鸠摩搜书"

    if not results:
        return f"未找到《{title}》的电子书"

    lines = [f"[{source_name}] 找到 {len(results)} 个结果："]
    for i, r in enumerate(results, 1):
        fmt_str = r.get("format", "unknown")
        size_str = f" {r['size']}" if r.get("size") else ""
        author_str = r.get("author") or r.get("source", "")
        dl_url = r.get("download_url", r.get("url", ""))
        lines.append(f"  {i}. {r['title']} [{fmt_str}]{size_str} - {author_str}")
        lines.append(f"     download_url: {dl_url}")
    return "\n".join(lines)


def play_book(file_path: str) -> str:
    print(f"\033[33m[play_book] 播放: {file_path}\033[0m")
    result = do_play(file_path)
    return result["message"]


def download_file(download_url: str, title: str, format: str) -> str:
    print(f"\033[33m[download_file] 下载: {title}.{format}\033[0m")
    result = do_download(download_url, title, format)
    if result["success"]:
        return f"下载成功！文件保存在: {result['path']}"
    return f"下载失败: {result['error']}"


# ── s04 Subagent：全新 messages=[]，只返回摘要给父 Agent ──
SUBAGENT_HANDLERS = {
    "search_book":   lambda **kw: search_book(kw["title"], kw.get("format", "epub")),
    "download_file": lambda **kw: download_file(kw["download_url"], kw["title"], kw["format"]),
}

def run_subagent(prompt: str) -> str:
    """
    子 Agent 核心：独立的消息历史，执行下载任务。
    父 Agent 的 messages 不会被下载过程污染，只收到最终摘要。
    """
    print(f"\033[35m[subagent] 启动，任务: {prompt[:80]}\033[0m")
    sub_messages = [{"role": "user", "content": prompt}]  # ← 全新空 context

    for _ in range(10):  # 安全上限
        for _attempt in range(3):
            try:
                response = client.messages.create(
                    model=MODEL,
                    system=SUBAGENT_SYSTEM,
                    messages=sub_messages,
                    tools=SUBAGENT_TOOLS,
                    max_tokens=2000,
                )
                break
            except Exception as e:
                if "429" in str(e) and _attempt < 2:
                    time.sleep(20 * (_attempt + 1))
                else:
                    raise
        sub_messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            break

        results = []
        try:
            for block in response.content:
                if block.type == "tool_use":
                    handler = SUBAGENT_HANDLERS.get(block.name)
                    try:
                        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                    except Exception as e:
                        output = f"[工具执行出错] {e}"
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        finally:
            result_ids = {r["tool_use_id"] for r in results}
            for block in response.content:
                if hasattr(block, "type") and block.type == "tool_use" and block.id not in result_ids:
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": "[未执行]"})
            sub_messages.append({"role": "user", "content": results})

    # 只把最后的文字摘要返回给父 Agent，中间过程全部丢弃
    summary = "".join(b.text for b in response.content if hasattr(b, "text")) or "(无摘要)"
    print(f"\033[35m[subagent] 完成，摘要: {summary[:100]}\033[0m")
    return summary


# ── 父 Agent 工具派发表 ──
TOOL_HANDLERS = {
    "todo":          lambda **kw: TODO.update(kw["items"]),
    "check_local":   lambda **kw: check_local(kw["title"]),
    "list_library":  lambda **kw: list_library(),
    "search_book":   lambda **kw: search_book(kw["title"], kw.get("format", "epub")),
    "task":          lambda **kw: run_subagent(kw["prompt"]),
    "play_book":     lambda **kw: play_book(kw["file_path"]),
    "index_book":    lambda **kw: do_index(kw["file_path"]),
    "build_entity_summaries": lambda **kw: do_entity_summary(kw["book_name"], kw.get("top_n", 15)),
    "ask_book":      lambda **kw: do_ask(kw["book_name"], kw["question"], kw.get("top_k", 5)),
    "web_search":    lambda **kw: do_web_search(kw["query"], kw.get("max_results", 5)),
}


# ── agent_loop：s01 骨架 + s03 nag reminder + s06 上下文压缩 ──
def agent_loop(messages: list):
    rounds_since_todo = 0
    while True:
        # Layer 1：每轮都跑，静默替换旧 tool_result
        micro_compact(messages)
        # Layer 2：token 超阈值，存档并压缩
        if estimate_tokens(messages) > COMPACT_THRESHOLD:
            print("\033[33m[auto_compact] token 超限，压缩中...\033[0m")
            messages[:] = auto_compact(messages)

        current_system = SYSTEM
        if rounds_since_todo >= 3:
            current_system = SYSTEM + "\n\n<reminder>请立即用 todo 工具更新当前进度。</reminder>"

        for _attempt in range(5):
            try:
                response = client.messages.create(
                    model=MODEL,
                    system=current_system,
                    messages=messages,
                    tools=TOOLS,
                    max_tokens=4000,
                )
                break
            except Exception as e:
                if ("429" in str(e) or "timeout" in str(e).lower()) and _attempt < 4:
                    wait = 15 * (_attempt + 1)
                    print(f"[限流] 等待 {wait}s 后重试...")
                    time.sleep(wait)
                else:
                    raise
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return

        results = []
        used_todo = False
        try:
            for block in response.content:
                if block.type != "tool_use":
                    continue
                handler = TOOL_HANDLERS.get(block.name)
                try:
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                except Exception as e:
                    output = f"[工具执行出错] {e}"
                if block.name != "todo":
                    print(f"  → {str(output)[:300]}")
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
                if block.name == "todo":
                    used_todo = True
        finally:
            # 无论是否异常，都保证每个 tool_use 有对应 tool_result，防止 API 400
            result_ids = {r["tool_use_id"] for r in results if r.get("type") == "tool_result"}
            for block in response.content:
                if hasattr(block, "type") and block.type == "tool_use" and block.id not in result_ids:
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": "[未执行]"})
            messages.append({"role": "user", "content": results})

        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1


# ── Session 持久化 ──
SESSION_DIR = Path(__file__).parent / ".sessions"
SESSION_DIR.mkdir(exist_ok=True)


def _serialize_history(history: list) -> list:
    """把 Anthropic SDK 对象序列化为纯 dict，便于 JSON 存储"""
    result = []
    for msg in history:
        content = msg["content"]
        if isinstance(content, list):
            serialized = []
            for block in content:
                if isinstance(block, dict):
                    serialized.append(block)
                elif hasattr(block, "type"):
                    d = {"type": block.type}
                    if block.type == "text":
                        d["text"] = block.text
                    elif block.type == "tool_use":
                        d.update({"id": block.id, "name": block.name, "input": block.input})
                    elif block.type == "tool_result":
                        d.update({"tool_use_id": getattr(block, "tool_use_id", ""),
                                  "content": getattr(block, "content", "")})
                    serialized.append(d)
            result.append({"role": msg["role"], "content": serialized})
        else:
            result.append({"role": msg["role"], "content": content})
    return result


def save_session(history: list, session_id: str = "last"):
    path = SESSION_DIR / f"{session_id}.json"
    path.write_text(
        json.dumps(_serialize_history(history), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"\033[33m[session] 已保存 {len(history)} 条记录 → {path.name}\033[0m")


def load_session(session_id: str = "last") -> list:
    path = SESSION_DIR / f"{session_id}.json"
    if path.exists():
        history = json.loads(path.read_text(encoding="utf-8"))
        print(f"\033[33m[session] 恢复上次对话（{len(history)} 条）\033[0m")
        return history
    return []


if __name__ == "__main__":
    print("听书Agent")
    print("输入书名，Agent 会帮你搜索。输入 q 退出，输入 /new 开始新对话，输入 /sessions 列出历史。\n")

    history = load_session()
    while True:
        try:
            query = input("\033[36m你 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            save_session(history)
            _zlib_browser.close()
            break
        if query.lower() in ("q", "exit"):
            save_session(history)
            _zlib_browser.close()
            break
        if query == "/new":
            save_session(history, f"session_{int(time.time())}")
            history = []
            print("已开始新对话\n")
            continue
        if query == "/sessions":
            sessions = sorted(SESSION_DIR.glob("*.json"))
            for s in sessions:
                data = json.loads(s.read_text(encoding="utf-8"))
                print(f"  {s.stem}: {len(data)} 条")
            continue
        if query == "":
            continue

        history.append({"role": "user", "content": query})
        try:
            agent_loop(history)
        except Exception as e:
            print(f"\033[31m[错误] {e}\033[0m")
            # 清理 history：补全所有孤立的 tool_use，避免下次 400
            for msg in history:
                if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                    tool_use_ids = {b.id for b in msg["content"] if hasattr(b, "type") and b.type == "tool_use"}
                    if not tool_use_ids:
                        continue
                    # 找紧随其后的 user message
                    idx = history.index(msg)
                    if idx + 1 < len(history) and history[idx + 1].get("role") == "user":
                        existing = {r.get("tool_use_id") for r in history[idx + 1].get("content", []) if isinstance(r, dict)}
                        for tid in tool_use_ids - existing:
                            history[idx + 1]["content"].append({"type": "tool_result", "tool_use_id": tid, "content": "[未执行]"})
                    else:
                        history.insert(idx + 1, {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": tid, "content": "[未执行]"}
                            for tid in tool_use_ids
                        ]})

        # 打印最后一条 assistant 消息
        last = history[-1]["content"]
        if isinstance(last, list):
            for block in last:
                if hasattr(block, "text"):
                    print(f"\n\033[32mAgent >> \033[0m{block.text}\n")
        elif isinstance(last, str):
            print(f"\n\033[32mAgent >> \033[0m{last}\n")
