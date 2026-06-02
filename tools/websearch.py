"""
网络搜索工具 — Adaptive RAG 的补充检索源
当书本 RAG 置信度不足时触发，或用户明确需要书外信息时直接调用
"""
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


def web_search(query: str, max_results: int = 5) -> str:
    """搜索网络，返回摘要文本"""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results, region="cn-zh"))
        if not results:
            return f"未找到与「{query}」相关的网络结果"
        lines = [f"[网络搜索结果：{query}]"]
        for i, r in enumerate(results, 1):
            lines.append(f"\n{i}. {r['title']}")
            lines.append(f"   {r['body'][:200]}")
            lines.append(f"   来源：{r['href']}")
        return "\n".join(lines)
    except Exception as e:
        return f"搜索失败: {e}"
