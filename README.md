# 实战代码：端到端最小可运行 RAG 闭环

> _需求：5.1、5.2、5.3、5.4_
> 本目录提供「数据导入 → 处理 → Milvus 存储 → 检索 → 对话生成」的最小闭环，可独立复现。

## 1. 环境要求

- Python ≥ 3.10
- 一个可用的 Milvus 实例（本地用 Docker 启动，见下文）
- 一个 OpenAI 兼容的大模型/Embedding 服务（Qwen DashScope 兼容模式 / GLM 等）

## 2. 安装依赖

```bash
cd book/code
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. 配置密钥（仅走环境变量，切勿硬编码）

```bash
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY、LLM_BASE_URL、MILVUS_URI 等
```

> 安全提示：`.env` 不应提交到版本库；密钥通过 `os.environ` 读取（见 `common.py`）。

## 4. 启动 Milvus（本地）

```bash
# 见 dify/README.md 中的 docker compose 说明
docker compose -f dify/milvus-standalone.yml up -d
```

## 5. 按步骤运行

```bash
python 01_ingest.py          # 导入：生成 ingested.json
python 02_process.py         # 处理：切片，生成 chunks.json
python 03_store_milvus.py    # 入库：Embedding + 写入 Milvus + 建索引
python 04_retrieve.py "多路召回是怎么提升效果的？"   # 检索：多路召回 + RRF + 重排
python 05_generate.py "多路召回是怎么提升效果的？"   # 生成：带引用溯源的答案
```

## 6. 文件说明

| 文件 | 作用 | 对应章节 |
| --- | --- | --- |
| `common.py` | 配置与客户端（环境变量、LLM、Embedding） | 第 3 章 |
| `01_ingest.py` | 数据导入（多源接入，含权限标签） | 第 6、17 章 |
| `02_process.py` | 数据处理（切片策略） | 第 7、17 章 |
| `03_store_milvus.py` | Milvus Collection 设计与写入、HNSW 索引 | 第 8、17 章 |
| `04_retrieve.py` | 多路召回 + RRF 融合 + Cross-Encoder 重排 + 权限过滤 | 第 9、18 章 |
| `05_generate.py` | 证据组装 + 带引用生成 + 防幻觉拒答 | 第 11、18 章 |
| `dify/` | Dify 编排说明与本地基础设施 | 第 16、18 章 |

## 7. 安全与生产化说明

- 所有密钥、连接串通过环境变量注入，源码零明文。
- 检索阶段做了基于 `acl` 的权限前置过滤（AuthZ），避免越权返回。
- 网络增强检索（可选）需注意 SSRF 防护，默认不访问内网地址。
- 本示例为最小闭环；生产化请参考第四、五部分（部署、可观测、评测）。
