"""步骤 1：数据导入（Ingestion）

从 data/ 目录读取原始文档（本示例用内置语料演示，便于独立复现），
抽取正文与元数据（含权限标签），输出为统一的文档字典列表。

对应章节：第 6 章 数据导入、第 17 章 17.1
运行：python 01_ingest.py
"""
from __future__ import annotations

import json
from pathlib import Path

# 为保证可独立复现，内置一份最小演示语料。
# 真实项目中应替换为 PDF/Word/HTML/数据库连接器解析结果。
DEMO_CORPUS = [
    {
        "doc_id": "kb-001",
        "title": "Milvus 简介",
        "source": "internal-wiki",
        "acl": ["public"],  # 权限标签：随数据进入链路，用于检索前置过滤
        "text": (
            "Milvus 是一款开源的向量数据库，专为海量向量的相似度检索而设计。"
            "它支持 IVF、HNSW、DiskANN 等多种索引，适合作为企业级 RAG 系统的向量底座。"
        ),
    },
    {
        "doc_id": "kb-002",
        "title": "多路召回与重排",
        "source": "internal-wiki",
        "acl": ["public"],
        "text": (
            "多路召回通过并行使用向量检索、BM25 稀疏检索与正排过滤，提升召回的覆盖率。"
            "随后用 RRF 等方法融合多路结果，再由 Cross-Encoder 重排模型对候选精排，提升最终精度。"
        ),
    },
    {
        "doc_id": "kb-003",
        "title": "语义切片策略",
        "source": "internal-wiki",
        "acl": ["public"],
        "text": (
            "语义切片基于相邻句子的向量相似度检测语义边界，相比固定长度切片能更好地保持语义完整。"
            "结合 Small-to-Big 父子切片，可在召回小块的同时返回更完整的上下文。"
        ),
    },
]


def ingest() -> list[dict]:
    """返回标准化后的文档列表。"""
    docs = DEMO_CORPUS
    print(f"[ingest] 导入文档数：{len(docs)}")
    return docs


if __name__ == "__main__":
    docs = ingest()
    out = Path(__file__).parent / "ingested.json"
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ingest] 已写出：{out}")
