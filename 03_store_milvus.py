"""步骤 3：向量存储（Milvus）

为切片计算 Embedding，并写入 Milvus Collection（含标量字段与权限标签），
建立向量索引。

对应章节：第 8 章 数据存储、第 17 章 17.4
运行：python 03_store_milvus.py
依赖：本地或远程 Milvus（可用 docker compose 启动，见 dify/README.md）
"""
from __future__ import annotations

import json
from pathlib import Path

from pymilvus import DataType, MilvusClient

from common import embed_texts, settings


def build_collection(client: MilvusClient) -> None:
    """创建 Collection（若不存在）。Schema：主键 + 向量 + 标量字段。"""
    if client.has_collection(settings.MILVUS_COLLECTION):
        print(f"[store] Collection 已存在：{settings.MILVUS_COLLECTION}")
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=settings.EMBEDDING_DIM)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)
    schema.add_field("title", DataType.VARCHAR, max_length=512)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
    # acl 用逗号拼接的字符串存储，便于演示标量过滤（生产可用 ARRAY 类型）
    schema.add_field("acl", DataType.VARCHAR, max_length=256)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    client.create_collection(
        collection_name=settings.MILVUS_COLLECTION,
        schema=schema,
        index_params=index_params,
    )
    print(f"[store] 已创建 Collection 与 HNSW 索引：{settings.MILVUS_COLLECTION}")


def store(chunks: list[dict]) -> None:
    client = MilvusClient(uri=settings.MILVUS_URI, token=settings.MILVUS_TOKEN or None)
    build_collection(client)

    vectors = embed_texts([c["text"] for c in chunks])
    rows = [
        {
            "chunk_id": c["chunk_id"],
            "vector": vec,
            "text": c["text"],
            "title": c["title"],
            "doc_id": c["doc_id"],
            "acl": ",".join(c["acl"]),
        }
        for c, vec in zip(chunks, vectors)
    ]
    client.upsert(collection_name=settings.MILVUS_COLLECTION, data=rows)
    print(f"[store] 已写入向量条数：{len(rows)}")


if __name__ == "__main__":
    base = Path(__file__).parent
    chunks = json.loads((base / "chunks.json").read_text(encoding="utf-8"))
    store(chunks)
