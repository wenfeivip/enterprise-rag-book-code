"""步骤 5：对话生成（带引用溯源 + 防幻觉）

将检索到的证据组装进提示模板，调用大模型（Qwen/GLM 兼容）生成答案，
要求"仅依据证据作答"，无依据则明确拒答。

对应章节：第 11 章 对话生成、第 18 章 18.4
运行：python 05_generate.py "你的问题"
"""
from __future__ import annotations

import sys

from common import get_llm_client, settings

# 提示模板：约束模型仅依据证据作答，输出引用编号（防幻觉 + 可溯源）
SYSTEM_PROMPT = (
    "你是企业知识库问答助手。请严格依据【证据】回答用户问题，"
    "在引用处标注证据编号（如[1]）。若证据不足以回答，请直接回答"
    "“根据现有资料无法回答”，不要编造。"
)


def build_prompt(query: str, evidence: list[tuple[str, str]]) -> str:
    blocks = [f"[{i}] {text}" for i, (_, text) in enumerate(evidence, 1)]
    evidence_text = "\n".join(blocks) if blocks else "（无）"
    return f"【证据】\n{evidence_text}\n\n【问题】\n{query}"


def generate(query: str, evidence: list[tuple[str, str]]) -> str:
    client = get_llm_client()
    resp = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, evidence)},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    from importlib import import_module

    retrieve = import_module("04_retrieve").retrieve  # 文件名以数字开头，动态导入

    q = sys.argv[1] if len(sys.argv) > 1 else "多路召回是怎么提升效果的？"
    ev = retrieve(q)
    print("=== 答案 ===")
    print(generate(q, ev))
    print("\n=== 引用证据 ===")
    for i, (cid, text) in enumerate(ev, 1):
        print(f"[{i}] ({cid}) {text}")
