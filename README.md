# RAG 知识库智能问答系统

基于检索增强生成（RAG）架构的多源文档智能问答系统，支持 PDF/Word/Markdown 文档上传与解析，集成混合检索、引用溯源、RAGAS 评估三大核心能力。

## 功能特性

### 混合检索引擎
- **向量语义检索**：基于 Embedding 的语义相似度匹配，擅长理解用户意图
- **BM25 关键词检索**：精确关键词匹配，擅长专有名词、编号等精确查询
- **RRF 融合排序**：Reciprocal Rank Fusion 算法融合两路检索结果
- **Reranker 重排序**：支持 Cohere（云端）和 BGE-Reranker（本地部署）

### 引用溯源系统
- 回答中自动标注 `[citation:x]` 来源引用
- 提取文件名、页码、段落等元信息
- 支持点击查看原文段落，提升回答可信度

### RAGAS 评估模块
- **Faithfulness（忠实度）**：回答是否忠实于检索到的上下文
- **Answer Relevancy（相关性）**：回答是否切题
- **Context Precision（精确度）**：检索结果中有多少相关
- **Context Recall（召回率）**：相关文档是否都被检索到

### 用户系统
- JWT Token 认证
- 多租户数据隔离
- 聊天历史记录

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (Next.js 14)                     │
├─────────────────────────────────────────────────────────────┤
│                    Backend (FastAPI)                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              Hybrid Retrieval Engine                  │   │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────────────┐  │   │
│  │  │ Vector   │  │   BM25   │  │   Reranker        │  │   │
│  │  │ Search   │  │  Search  │  │ (BGE/Cohere)      │  │   │
│  │  └──────────┘  └──────────┘  └───────────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Citation Engine  │  RAGAS Evaluation Module          │   │
│  └──────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Storage: MySQL │ ChromaDB │ MinIO │ BM25 Index             │
└─────────────────────────────────────────────────────────────┘
```

## 项目结构

```
RAG问答系统/
├── README.md
├── docker-compose.yml
├── .env
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── api/api_v1/         # API 接口
│       ├── models/             # 数据模型
│       └── services/           # 业务逻辑
│           ├── retrieval/      # 混合检索
│           ├── citation/       # 引用溯源
│           └── evaluation/     # RAGAS 评估
│
└── frontend/
    ├── Dockerfile
    ├── package.json
    └── src/
        └── app/
            ├── login/          # 登录页
            ├── register/       # 注册页
            └── dashboard/      # Dashboard
                ├── knowledge/  # 知识库管理
                ├── chat/       # 聊天功能
                └── api-keys/   # API 密钥
```

## 快速开始

### 方式一：Docker 启动（推荐）

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的 OPENAI_API_KEY

# 2. 启动所有服务
docker compose up -d --build

# 3. 访问
# 前端: http://localhost:3000
# 后端: http://localhost:8000
# API 文档: http://localhost:8000/docs
```

### 方式二：本地开发

```bash
# 1. 启动依赖服务
docker compose up -d mysql chromadb minio

# 2. 后端开发
cd backend
pip install -r requirements.txt -r requirements_added.txt
uvicorn app.main:app --reload --port 8000

# 3. 前端开发
cd frontend
pnpm install
pnpm dev
```

## 使用流程

```
1. 注册账号 → /register
2. 登录系统 → /login
3. 创建知识库 → /dashboard/knowledge/new
4. 上传文档 → /dashboard/knowledge/[id]
5. 开始对话 → /dashboard/chat/new
6. 查看引用 → 点击回答中的 [citation:x]
```

## 核心代码示例

### 混合检索

```python
from app.services.retrieval import HybridRetriever

retriever = HybridRetriever(
    vector_store=vector_store,
    embeddings=embeddings,
    collection_name="kb_1",
    fusion_method="rrf"
)

results = retriever.retrieve("什么是 RAG？")
```

### 引用溯源

```python
from app.services.citation import CitationEngine

# 构建带编号的上下文
context_text, doc_info = CitationEngine.build_context_with_ids(results)

# LLM 生成回答后提取引用
cited_response = CitationEngine.format_cited_response(answer, doc_info)
print(cited_response.to_markdown())
```

### RAGAS 评估

```python
from app.services.evaluation import RAGASEvaluator, EvalSample

evaluator = RAGASEvaluator(judge_llm=llm)

samples = [
    EvalSample(
        question="什么是 RAG？",
        answer="RAG 是检索增强生成技术...",
        contexts=["RAG（Retrieval-Augmented Generation）..."],
        ground_truth="RAG 是检索增强生成的缩写"
    )
]

result = await evaluator.evaluate(samples)
print(result.summary())
```

## 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `vector_top_k` | 10 | 向量检索返回数量 |
| `bm25_top_k` | 10 | BM25 检索返回数量 |
| `final_top_k` | 5 | 最终返回数量 |
| `fusion_method` | rrf | 融合策略：rrf 或 weighted |
| `vector_weight` | 0.7 | 向量检索权重 |
| `bm25_weight` | 0.3 | BM25 检索权重 |

## 依赖说明

```bash
# 后端依赖
fastapi
langchain
sqlalchemy
chromadb
openai
rank-bm25>=0.2.2
jieba>=0.42.1

# 前端依赖
next@14
react@18
tailwindcss
shadcn-ui
```


## License

MIT