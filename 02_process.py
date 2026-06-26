"""步骤 2：数据处理（Processing）

对导入的文档进行切片（本示例用按句切分 + 滑动窗口演示分片策略），
保留来源元数据与权限标签，输出可向量化的 chunk 列表。

对应章节：第 7 章 数据处理、第 17 章 17.2
运行：python 02_process.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# 切片参数（演示）：每片最多 N 句，相邻片重叠 1 句以减少语义割裂
MAX_SENTENCES_PER_CHUNK = 2
OVERLAP_SENTENCES = 1


def split_sentences(text: str) -> list[str]:
    """简单中文分句（按句末标点）。生产中可换为更鲁棒的分句器。"""
    parts = re.split(r"(?<=[。！？；])", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(doc: dict) -> list[dict]:
    """对单篇文档切片，生成带元数据的 chunk。"""
    sentences = split_sentences(doc["text"])
    chunks: list[dict] = []
    step = max(1, MAX_SENTENCES_PER_CHUNK - OVERLAP_SENTENCES)
    idx = 0
    for start in range(0, len(sentences), step):
        window = sentences[start : start + MAX_SENTENCES_PER_CHUNK]
        if not window:
            continue
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}-{idx}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "source": doc["source"],
                "acl": doc["acl"],
                "text": "".join(window),
            }
        )
        idx += 1
        if start + MAX_SENTENCES_PER_CHUNK >= len(sentences):
            break
    return chunks


def process(docs: list[dict]) -> list[dict]:
    all_chunks: list[dict] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    print(f"[process] 生成切片数：{len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    base = Path(__file__).parent
    docs = json.loads((base / "ingested.json").read_text(encoding="utf-8"))
    chunks = process(docs)
    (base / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[process] 已写出：{base / 'chunks.json'}")
