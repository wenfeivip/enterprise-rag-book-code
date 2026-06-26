"""通用配置与客户端工具。

安全约定：所有密钥与连接串均通过环境变量读取（配合 .env），
严禁在源码中写入明文密钥。
"""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

# 加载同目录下的 .env（若存在）
load_dotenv()


class Settings:
    """集中读取环境变量，提供给各脚本复用。"""

    LLM_API_KEY: str = os.environ.get("LLM_API_KEY", "")
    LLM_BASE_URL: str = os.environ.get(
        "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "qwen-plus")
    EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "text-embedding-v3")
    EMBEDDING_DIM: int = int(os.environ.get("EMBEDDING_DIM", "1024"))

    MILVUS_URI: str = os.environ.get("MILVUS_URI", "http://localhost:19530")
    MILVUS_TOKEN: str = os.environ.get("MILVUS_TOKEN", "")
    MILVUS_COLLECTION: str = os.environ.get("MILVUS_COLLECTION", "enterprise_rag_demo")

    RERANK_MODEL: str = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")


settings = Settings()


@lru_cache(maxsize=1)
def get_llm_client():
    """返回 OpenAI 兼容客户端（可对接 Qwen / GLM / Kimi）。"""
    from openai import OpenAI

    if not settings.LLM_API_KEY:
        raise RuntimeError(
            "未检测到 LLM_API_KEY，请先在 .env 中配置（参考 .env.example）。"
        )
    return OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量计算文本 Embedding。"""
    client = get_llm_client()
    resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]
