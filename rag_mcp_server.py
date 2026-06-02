"""
RAG MCP Server — 将听书 Agent 的 RAG 能力通过 MCP 协议暴露
支持 Claude Desktop、GitHub Copilot 等任何 MCP Client 直接调用

启动方式：
    conda run -n mcp_rag python rag_mcp_server.py

Claude Desktop 配置 (claude_desktop_config.json)：
    {
      "mcpServers": {
        "listenbook-rag": {
          "command": "conda",
          "args": ["run", "-n", "mcp_rag", "python",
                   "E:/listenBookAgent/rag_mcp_server.py"]
        }
      }
    }
"""

import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from tools.rag import index_book as do_index, ask_book as do_ask, _books_json
from tools.library import sync_from_disk, list_all

server = Server("listenbook-rag")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="query_book",
            description="向已索引的书籍提问，使用 BGE-M3 向量检索 + BM25 混合召回 + Reranker 精排",
            inputSchema={
                "type": "object",
                "properties": {
                    "book_name": {"type": "string", "description": "书名（模糊匹配）"},
                    "question":  {"type": "string", "description": "要提问的问题"},
                    "top_k":     {"type": "integer", "description": "召回段落数，默认 5", "default": 5},
                },
                "required": ["book_name", "question"],
            },
        ),
        Tool(
            name="index_book",
            description="为书籍建立 RAG 向量索引，支持 epub/mobi/azw3/pdf/docx/txt",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "书籍的完整 Windows 路径"},
                    "force":     {"type": "boolean", "description": "强制重建索引", "default": False},
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="list_books",
            description="列出所有已建立索引的书籍",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "query_book":
        result = do_ask(
            arguments["book_name"],
            arguments["question"],
            top_k=arguments.get("top_k", 5),
        )
        return [TextContent(type="text", text=result)]

    elif name == "index_book":
        result = do_index(
            arguments["file_path"],
            force=arguments.get("force", False),
        )
        return [TextContent(type="text", text=result)]

    elif name == "list_books":
        books = _books_json()
        if not books:
            return [TextContent(type="text", text="暂无已索引书籍")]
        lines = [f"已索引 {len(books)} 本书："] + [f"  · {name}" for name in books]
        return [TextContent(type="text", text="\n".join(lines))]

    return [TextContent(type="text", text=f"未知工具: {name}")]


async def main():
    async with stdio_server() as streams:
        await server.run(streams[0], streams[1], server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
