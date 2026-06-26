# Dify 编排说明（实战项目）

> _需求：5.1、5.2_
> 本目录说明如何用 Dify 编排 RAG 流程，并用 Python 扩展自定义节点；附本地 Milvus 启动配置。

## 1. 本地基础设施

使用 `milvus-standalone.yml` 启动单机版 Milvus（开发/复现用）：

```bash
docker compose -f milvus-standalone.yml up -d
# Milvus 默认监听 19530；对应 .env 中 MILVUS_URI=http://localhost:19530
```

Dify 推荐用官方 Docker Compose 部署（社区版）：

```bash
git clone https://github.com/langgenius/dify.git
cd dify/docker
cp .env.example .env
docker compose up -d
# 浏览器访问 http://localhost 完成初始化
```

## 2. 在 Dify 中编排 RAG 工作流

推荐工作流（Chatflow / Workflow）节点编排，对应本书第 18 章：

```
开始
  → [LLM 节点] 查询改写（第 5 章）
  → [代码节点/外部 API] 多路召回 + RRF 融合（调用 04_retrieve.py 逻辑）
  → [代码节点/重排] Cross-Encoder 重排（第 9 章）
  → [LLM 节点] 带引用生成（system 提示见 05_generate.py，第 11 章）
  → 结束（输出答案 + 引用）
```

要点：
- **模型配置**：在 Dify「模型供应商」中接入 Qwen（DashScope）或 GLM，密钥在 Dify 后台配置，不写入代码库。
- **知识库**：可直接使用 Dify 内置知识库，或通过「外部知识库 API」对接本项目的 Milvus 检索服务。
- **变量与会话**：用会话变量保存历史，配合第 12 章长记忆扩展。

## 3. 用 Python 扩展自定义节点

Dify 支持「代码执行」节点（Python3）与「自定义工具（OpenAPI）」两种扩展方式：

- **代码执行节点**：把 `04_retrieve.py` 的多路召回/重排逻辑封装为函数，在节点中调用（注意 Dify 沙箱的依赖限制，重型依赖建议走外部 API）。
- **自定义工具**：将检索/重排封装为一个 HTTP 服务（如 FastAPI），以 OpenAPI Schema 注册为 Dify 工具，由编排或 Agent 调用。

## 4. 导出与版本管理

- Dify 应用可「导出 DSL（YAML）」，将编排配置纳入版本库（不含密钥）。
- 建议将 DSL 文件放在本目录下（如 `workflow.dsl.yml`），与代码一同维护。

## 5. 安全提示

- 模型密钥、Milvus Token 仅在 Dify 后台或环境变量中配置。
- 自定义工具的外部请求需做输入校验与 SSRF 防护，禁止访问内网敏感地址。
