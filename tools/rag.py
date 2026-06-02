import os
import pickle
import zipfile
import numpy as np
from pathlib import Path
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import faiss

RRF_K = 60  # RRF 融合常数
RERANK_FETCH_K = 20  # hybrid 召回候选数，reranker 从中选 top_k

# 首次运行会自动下载模型（~400MB），之后缓存到本地
_MODEL_PATH = Path(__file__).parent.parent / "models/BAAI/bge-m3"
_RERANKER_PATH = Path(__file__).parent.parent / "models/BAAI/bge-reranker-base"

_model = None
_reranker = None

INDEX_DIR = Path(__file__).parent.parent / "index"
BOOKS_DIR = Path(__file__).parent.parent / "books"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def _get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_model():
    global _model
    if _model is None:
        device = _get_device()
        print(f"[embed] 加载 BGE-M3 ({device})...")
        _model = SentenceTransformer(str(_MODEL_PATH), device=device)
    return _model


def _get_reranker():
    global _reranker
    if _reranker is None:
        device = _get_device()
        print(f"[rerank] 加载 BGE-Reranker ({device})...")
        _reranker = CrossEncoder(str(_RERANKER_PATH), max_length=512, device=device)
    return _reranker


def _hyde_embed(question: str) -> np.ndarray:
    """生成假设答案文档并 embed，用于 HyDE 检索"""
    import os, httpx
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / "learn-claude-code-main" / ".env", override=False)
    _client = Anthropic(
        base_url=os.getenv("ANTHROPIC_BASE_URL"),
        http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(30.0, connect=10.0)),
    )
    resp = _client.messages.create(
        model=os.environ["MODEL_ID"],
        max_tokens=200,
        messages=[{"role": "user", "content":
            f"请写一段约100字的中文段落，内容是对以下问题的可能回答。只输出段落本身。\n\n问题：{question}"}],
    )
    hypo_doc = resp.content[0].text.strip()
    return _embed([hypo_doc])


def _rerank(query: str, chunks: list, top_k: int) -> list:
    reranker = _get_reranker()
    pairs = [(query, c) for c in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


def _embed(texts: list) -> np.ndarray:
    model = _get_model()
    import torch
    # 大 batch 在 GPU 显存不足时会静默回退 CPU，用小 batch 更稳
    batch_size = 16 if torch.cuda.is_available() else 32
    vecs = model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 32)
    return np.array(vecs, dtype="float32")


def _caption_image(image_bytes: bytes, context: str = "") -> str:
    """用 Kimi Vision API 为图片生成文字描述，失败时返回空串"""
    import base64, httpx, os
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / "learn-claude-code-main" / ".env", override=False)
    client = Anthropic(
        base_url=os.getenv("ANTHROPIC_BASE_URL"),
        http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(30.0, connect=10.0)),
    )
    try:
        resp = client.messages.create(
            model=os.environ["MODEL_ID"],
            max_tokens=300,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(image_bytes).decode(),
                }},
                {"type": "text", "text":
                    f"{'上下文：' + context + chr(10) if context else ''}"
                    "请用中文简洁描述这张图片的内容（图表/插图/示意图等），"
                    "重点说明其表达的核心信息。只输出描述，不超过150字。"},
            ]}],
        )
        return resp.content[0].text.strip()
    except Exception:
        return ""


def _extract_image_chunks_from_pdf(pdf_path: str) -> list[str]:
    """从 PDF 提取图片并用 VLM 生成描述，返回描述文本列表"""
    import fitz
    doc = fitz.open(pdf_path)
    captions = []
    for page_num, page in enumerate(doc, 1):
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                # 跳过太小的图（图标/装饰）
                if len(img_bytes) < 5000:
                    continue
                # 渲染为 PNG
                import io
                from PIL import Image
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                caption = _caption_image(buf.getvalue(), f"第{page_num}页")
                if caption:
                    captions.append(f"[图片描述 第{page_num}页] {caption}")
            except Exception:
                continue
    doc.close()
    return captions


def _extract_image_chunks_from_epub(epub_path: str) -> list[str]:
    """从 epub 提取图片并用 VLM 生成描述，返回描述文本列表"""
    import io
    captions = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        img_names = [n for n in zf.namelist()
                     if n.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp"))]
        for name in img_names:
            try:
                data = zf.read(name)
                if len(data) < 5000:
                    continue
                from PIL import Image
                img = Image.open(io.BytesIO(data)).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                caption = _caption_image(buf.getvalue())
                if caption:
                    captions.append(f"[图片描述] {caption}")
            except Exception:
                continue
    return captions


def _epub_to_text(epub_path: str) -> str:
    parts = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith((".html", ".xhtml", ".htm")):
                with zf.open(name) as f:
                    soup = BeautifulSoup(f.read(), "html.parser")
                    parts.append(soup.get_text(separator="\n", strip=True))
    return "\n\n".join(parts)


def _pdf_to_text(pdf_path: str) -> str:
    import fitz
    doc = fitz.open(pdf_path)
    parts = [page.get_text() for page in doc]
    doc.close()
    return "\n\n".join(parts)


def _docx_to_text(docx_path: str) -> str:
    from docx import Document
    doc = Document(docx_path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _mobi_to_text(mobi_path: str) -> str:
    """通过 Calibre ebook-convert 转换 mobi/azw3"""
    import subprocess, tempfile, shutil
    exe = shutil.which("ebook-convert") or r"C:\Program Files\Calibre2\ebook-convert.exe"
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "out.epub"
        result = subprocess.run(
            [exe, mobi_path, str(out)],
            capture_output=True, timeout=120,
        )
        if result.returncode != 0 or not out.exists():
            raise RuntimeError(f"Calibre 转换失败: {result.stderr.decode(errors='ignore')[:200]}")
        return _epub_to_text(str(out))


def _split_text(text: str, chunk_size: int, overlap: int) -> list:
    separators = ["\n\n", "\n", "。", "！", "？", "，", " ", ""]
    chunks = []

    def _split(s, sep_idx):
        if len(s) <= chunk_size:
            if s.strip():
                chunks.append(s.strip())
            return
        if sep_idx >= len(separators):
            # 最后手段：按字符强制切
            for i in range(0, len(s), chunk_size - overlap):
                chunk = s[i:i + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            return
        sep = separators[sep_idx]
        parts = s.split(sep) if sep else list(s)
        current = ""
        for part in parts:
            piece = (current + sep + part) if current else part
            if len(piece) <= chunk_size:
                current = piece
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(part) > chunk_size:
                    # part 本身超长，递归用下一级分隔符继续切
                    _split(part, sep_idx + 1)
                    current = ""
                else:
                    current = (current[-overlap:] + sep + part) if overlap and current else part
        if current.strip():
            chunks.append(current.strip())

    _split(text, 0)
    return chunks


def _safe_name(book_name: str) -> str:
    import hashlib
    return hashlib.md5(book_name.encode()).hexdigest()[:12]


def _books_json() -> dict:
    p = INDEX_DIR / "books.json"
    if p.exists():
        import json
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _save_books_json(mapping: dict):
    import json
    (INDEX_DIR / "books.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _resolve_book_name(book_name: str) -> str:
    """模糊匹配书名，返回精确 book_name 或原值"""
    mapping = _books_json()
    if book_name in mapping:
        return book_name
    for name in mapping:
        if book_name in name or name in book_name:
            return name
    return book_name


def _index_paths(book_name: str):
    name = _safe_name(book_name)
    return INDEX_DIR / f"{name}.faiss", INDEX_DIR / f"{name}.chunks.pkl"


def index_book(file_path: str, force: bool = False) -> str:
    INDEX_DIR.mkdir(exist_ok=True)
    path = Path(file_path)
    if not path.exists():
        return f"文件不存在: {file_path}"

    book_name = path.stem
    idx_path, chunks_path = _index_paths(book_name)
    if idx_path.exists() and chunks_path.exists() and not force:
        return f"《{book_name}》已有索引，无需重建"

    print(f"[index_book] 解析 {path.name}...")
    suffix = path.suffix.lower()
    if suffix == ".epub":
        text = _epub_to_text(str(path))
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        text = _pdf_to_text(str(path))
    elif suffix in (".docx",):
        text = _docx_to_text(str(path))
    elif suffix in (".mobi", ".azw3"):
        try:
            text = _mobi_to_text(str(path))
        except RuntimeError as e:
            return f"mobi/azw3 需要安装 Calibre: {e}"
    else:
        return f"不支持的格式 {suffix}，支持 epub / txt / md / pdf / docx / mobi / azw3"

    if not text.strip():
        return "无法从文件中提取文本"

    chunks = _split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    # 提取图片描述并追加到 chunks（epub 和 pdf 支持）
    img_chunks = []
    if suffix == ".epub":
        try:
            img_chunks = _extract_image_chunks_from_epub(str(path))
        except Exception as e:
            print(f"[index_book] 图片提取跳过: {e}")
    elif suffix == ".pdf":
        try:
            img_chunks = _extract_image_chunks_from_pdf(str(path))
        except Exception as e:
            print(f"[index_book] 图片提取跳过: {e}")
    if img_chunks:
        print(f"[index_book] 额外提取 {len(img_chunks)} 张图片描述")
        chunks.extend(img_chunks)

    print(f"[index_book] {len(chunks)} 个片段（含图片），向量化中...")

    vecs = _embed(chunks)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, str(idx_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    mapping = _books_json()
    mapping[book_name] = _safe_name(book_name)
    _save_books_json(mapping)

    return f"《{book_name}》索引完成，{len(chunks)} 段，已保存"


def _extract_top_entities(chunks: list, top_n: int = 15, min_len: int = 2) -> list[str]:
    """用 jieba 提取全书高频名词，作为实体摘要的候选"""
    import jieba.posseg as pseg
    from collections import Counter
    freq: Counter = Counter()
    # 抽样：每隔几段取一段，控制速度
    sample = chunks[::max(1, len(chunks)//200)]
    for chunk in sample:
        for word, flag in pseg.cut(chunk):
            if flag.startswith('n') and min_len <= len(word) <= 8:
                freq[word] += 1
    # 过滤停用词和太泛的词
    stopwords = {
        '一个', '他们', '我们', '什么', '这个', '那个', '一种', '一些',
        '时候', '问题', '方式', '情况', '地方', '时间', '世界', '宇宙',
        '人类', '文明', '技术', '太阳', '地球', '太空', '生命', '力量',
        '自己', '没有', '所有', '一切', '工作', '方向', '意义', '目标',
    }
    return [w for w, _ in freq.most_common(top_n * 3) if w not in stopwords][:top_n]


def _summarize_entity(entity: str, chunks: list, book_name: str) -> str:
    """收集书中所有提到该实体的段落，用 LLM 生成汇总摘要"""
    import os, httpx, time
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / "learn-claude-code-main" / ".env", override=False)
    client = Anthropic(
        base_url=os.getenv("ANTHROPIC_BASE_URL"),
        http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, connect=10.0)),
    )
    # 收集所有提到该实体的段落（最多40段）
    mentions = [c for c in chunks if entity in c][:40]
    if len(mentions) < 3:
        return ""
    # 分批摘要：每10段生成一个中间摘要，再合并
    batch_summaries = []
    for i in range(0, len(mentions), 10):
        batch = "\n\n---\n\n".join(mentions[i:i+10])
        try:
            prompt = (
                f"Book: {book_name}, Entity: {entity}\n"
                f"Summarize all key info about '{entity}' (appearance, properties, role, fate) "
                f"in 200 Chinese chars. Output summary only.\n\n{batch[:3000]}"
            )
            resp = client.messages.create(
                model=os.environ["MODEL_ID"], max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            batch_summaries.append(resp.content[0].text.strip())
            time.sleep(0.5)
        except Exception:
            continue
    if not batch_summaries:
        return ""
    if len(batch_summaries) == 1:
        return batch_summaries[0]
    # 合并多个批次摘要
    try:
        combined = "\n\n".join(batch_summaries)
        resp = client.messages.create(
            model=os.environ["MODEL_ID"], max_tokens=300,
            messages=[{"role": "user", "content":
                f"Merge these summaries about '{entity}' into one final summary (200 Chinese chars):\n\n{combined}"}],
        )
        return resp.content[0].text.strip()
    except Exception:
        return batch_summaries[0]


def build_entity_summaries(book_name: str, top_n: int = 15) -> str:
    """
    为书中高频实体生成汇总摘要，追加到 FAISS 索引中。
    调用后 ask_book 会自动命中实体摘要，解决碎片化检索问题。
    """
    book_name = _resolve_book_name(book_name)
    idx_path, chunks_path = _index_paths(book_name)
    if not idx_path.exists():
        return f"请先用 index_book 建立索引"

    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    # 过滤掉已有摘要
    orig_chunks = [c for c in chunks if not c.startswith("[实体摘要:")]
    print(f"[entity] 提取高频实体...")
    entities = _extract_top_entities(orig_chunks, top_n=top_n)
    print(f"[entity] 候选实体: {entities}")

    new_summaries = []
    for entity in entities:
        print(f"[entity] 生成摘要: {entity}")
        summary = _summarize_entity(entity, orig_chunks, book_name)
        if summary:
            new_summaries.append(f"[实体摘要: {entity}]\n{summary}")

    if not new_summaries:
        return f"未能生成有效实体摘要"

    # 追加到 chunks 并重建索引
    all_chunks = orig_chunks + new_summaries
    vecs = _embed(all_chunks)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(idx_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(all_chunks, f)

    return f"《{book_name}》实体摘要完成，新增 {len(new_summaries)} 个实体摘要（{', '.join(e.split(chr(10))[0].replace('[实体摘要: ','').replace(']','') for e in new_summaries[:5])}...），索引已更新"


def ask_book(book_name: str, question: str, top_k: int = 5, use_rerank: bool = True, use_hyde: bool = False) -> str:
    book_name = _resolve_book_name(book_name)
    idx_path, chunks_path = _index_paths(book_name)

    if not idx_path.exists():
        return f"未找到《{book_name}》的索引，请先用 index_book 工具建立索引"

    index = faiss.read_index(str(idx_path))
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    # rerank 模式多召回候选；否则直接 top_k*4
    candidate_k = min(RERANK_FETCH_K if use_rerank else top_k * 4, len(chunks))
    fetch_k = candidate_k

    # FAISS 向量检索（HyDE：用假设答案文档替换原始 query 做 embed）
    q_vec = _hyde_embed(question) if use_hyde else _embed([question])
    faiss.normalize_L2(q_vec)
    _, faiss_indices = index.search(q_vec, fetch_k)
    faiss_ids = list(faiss_indices[0])

    # BM25 关键词检索（字级分词，适合中文）
    tokenized = [list(c) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(list(question))
    bm25_ids = list(np.argsort(bm25_scores)[::-1][:fetch_k])

    # RRF 融合
    rrf_scores: dict[int, float] = {}
    for rank, doc_id in enumerate(faiss_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1 / (RRF_K + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1 / (RRF_K + rank + 1)
    hybrid_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)[:candidate_k]

    candidates = [chunks[i] for i in hybrid_ids if i < len(chunks)]

    if use_rerank and _RERANKER_PATH.exists() and len(candidates) > top_k:
        reranker = _get_reranker()
        pairs = [(question, c) for c in candidates]
        scores = reranker.predict(pairs, batch_size=64, show_progress_bar=False)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        retrieved = [c for _, c in ranked[:top_k]]
        top_score = float(ranked[0][0]) if ranked else 0.0
        tag = "rerank"
    else:
        retrieved = candidates[:top_k]
        top_score = max(rrf_scores.values()) if rrf_scores else 0.0
        tag = "hybrid"

    # 置信度低时给 Agent 提示，触发 Adaptive RAG（web_search 补充）
    LOW_CONFIDENCE = 0.3
    confidence_hint = ""
    if top_score < LOW_CONFIDENCE:
        confidence_hint = f"\n\n⚠️ [置信度低: {top_score:.2f}] 书本内容可能不足以回答此问题，建议调用 web_search 补充网络信息。"

    context = "\n\n---\n\n".join(retrieved)
    grounding_instruction = (
        "\n\n[GROUNDING] 请严格基于以上段落回答，"
        "不得补充段落中未出现的情节或细节。"
        "若问题所需信息不在以上段落中，请明确说明。"
    )

    # 检查是否已建立实体摘要层，若无则提示 Agent 向用户介绍
    has_entity_summary = any(c.startswith("[实体摘要:") for c in chunks)
    entity_hint = (
        "\n\n[DLC提示] 此书尚未建立实体摘要层。"
        "回答完问题后，请向用户介绍：可调用 build_entity_summaries 为本书构建实体摘要（约10分钟），"
        "建立后对人物/物品的全局性问题（如'水滴是什么'）会显著更准确。询问用户是否需要。"
        if not has_entity_summary else ""
    )

    return f"[{tag} 召回 {len(retrieved)} 段，置信度: {top_score:.2f}]\n\n{context}{confidence_hint}{grounding_instruction}{entity_hint}"
