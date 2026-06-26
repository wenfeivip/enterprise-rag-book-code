"""步骤 4：知识检索（多路召回 + RRF 融合 + 重排）

并行执行向量召回（Milvus）与 BM25 稀疏召回，用 RRF 融合，
再用 Cross-Encoder 重排，返回 Top-N 证据。支持基于 acl 的权限前置过滤。

对应章节：第 9 章 知识检索（样章）、第 18 章 18.2-18.3
运行：python 04_retrieve.py "你的问题"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pymilvus import MilvusClient
from rank_bm25 import BM25Okapi

from common import embed_texts, settings

RRF_K = 60  # RRF 平滑常数


def _load_chunks() -> list[dict]:
    base = Path(__file__).parent
    return json.loads((base / "chunks.json").read_text(encoding="utf-8"))


def vector_recall(client: MilvusClient, query: str, acl: list[str], top_k: int = 5):
    """稠密向量召回，带 acl 权限前置过滤。"""
    qvec = embed_texts([query])[0]
    # 仅召回当前用户有权访问的内容（演示用 acl 包含 public 或用户角色）
    acl_filter = " or ".join([f'acl like "%{role}%"' for role in acl])
    res = client.search(
        collection_name=settings.MILVUS_COLLECTION,
        data=[qvec],
        limit=top_k,
        filter=acl_filter or "",
        output_fields=["chunk_id", "text", "title"],
    )
    return [(h["entity"]["chunk_id"], h["entity"]["text"]) for h in res[0]]


def bm25_recall(chunks: list[dict], query: str, top_k: int = 5):
    """BM25 稀疏召回（按字符切分演示中文 token）。"""
    corpus_tokens = [list(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(list(query))
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [(c["chunk_id"], c["text"]) for c, _ in ranked]


def rrf_fuse(*rank_lists: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Reciprocal Rank Fusion 融合多路召回结果。"""
    scores: dict[str, float] = {}
    text_map: dict[str, str] = {}
    for rank_list in rank_lists:
        for rank, (cid, text) in enumerate(rank_list):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            text_map[cid] = text
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(cid, text_map[cid]) for cid, _ in fused]


def rerank(query: str, candidates: list[tuple[str, str]], top_n: int = 3):
    """Cross-Encoder 重排。模型不可用时回退为原顺序。"""
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(settings.RERANK_MODEL)
        pairs = [[query, text] for _, text in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in ranked[:top_n]]
    except Exception as exc:  # 重排模型缺失时优雅降级
        print(f"[retrieve] 重排不可用（{exc}），回退为融合顺序。")
        return candidates[:top_n]


def retrieve(query: str, acl: list[str] | None = None, top_n: int = 3):
    acl = acl or ["public"]
    chunks = _load_chunks()
    client = MilvusClient(uri=settings.MILVUS_URI, token=settings.MILVUS_TOKEN or None)

    vec_hits = vector_recall(client, query, acl)
    bm25_hits = bm25_recall(chunks, query)
    fused = rrf_fuse(vec_hits, bm25_hits)
    evidence = rerank(query, fused, top_n=top_n)
    return evidence


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "多路召回是怎么提升效果的？"
    for i, (cid, text) in enumerate(retrieve(q), 1):
        print(f"[{i}] ({cid}) {text}")
