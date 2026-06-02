import sys, time
import numpy as np
sys.path.insert(0, 'e:/listenBookAgent')

from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss, pickle
from rank_bm25 import BM25Okapi
from tools.rag import _index_paths

MODEL_PATH    = 'e:/listenBookAgent/models/BAAI/bge-m3'
RERANKER_PATH = 'e:/listenBookAgent/models/BAAI/bge-reranker-base'

book = '三体全集（带插图版）'
idx_path, chunks_path = _index_paths(book)
index = faiss.read_index(str(idx_path))
with open(chunks_path, 'rb') as f:
    chunks = pickle.load(f)

bm25 = BM25Okapi([list(c) for c in chunks])
questions = ['三体文明在哪里', '罗辑的面壁计划是什么', '水滴探测器的材料是什么',
             '章北海为什么叛逃', '歌者文明是谁']

def benchmark(device):
    model    = SentenceTransformer(MODEL_PATH, device=device)
    reranker = CrossEncoder(RERANKER_PATH, device=device, max_length=512)
    embed_times, rerank_times, e2e_times = [], [], []
    for q in questions:
        t0 = time.time()
        q_vec = model.encode([q], normalize_embeddings=True).reshape(1,-1).astype('float32')
        embed_times.append(time.time()-t0)

        _, fi = index.search(q_vec, 20)
        faiss_ids = list(fi[0])
        bm25_scores = bm25.get_scores(list(q))
        bm25_ids = list(np.argsort(bm25_scores)[::-1][:20])
        sc = {}
        for r,d in enumerate(faiss_ids): sc[d]=sc.get(d,0)+1/(60+r+1)
        for r,d in enumerate(bm25_ids):  sc[d]=sc.get(d,0)+1/(60+r+1)
        hybrid_ids = sorted(sc, key=sc.__getitem__, reverse=True)[:20]

        cands = [chunks[i] for i in hybrid_ids]
        t1 = time.time()
        reranker.predict([(q,c) for c in cands], batch_size=64, show_progress_bar=False)
        rerank_times.append(time.time()-t1)
        e2e_times.append(time.time()-t0)

    return np.mean(embed_times)*1000, np.mean(rerank_times)*1000, np.mean(e2e_times)*1000

print(f"{'设备':<6} {'Embedding':>12} {'Reranker':>12} {'端到端':>10}")
print('-'*44)
for device in ['cpu', 'cuda']:
    e, r, total = benchmark(device)
    print(f"{device:<6} {e:>10.0f}ms {r:>10.0f}ms {total:>8.0f}ms")
    import torch; torch.cuda.empty_cache() if device=='cuda' else None
