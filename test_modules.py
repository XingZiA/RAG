#!/usr/bin/env python3
"""
测试脚本 — 验证三大增强模块
运行方式: python test_modules.py
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

def test_bm25_store():
    """测试 BM25 检索"""
    print("=" * 50)
    print("测试 BM25Store")
    print("=" * 50)

    from app.services.retrieval.bm25_store import BM25Store
    from langchain_core.documents import Document

    # 创建临时索引
    store = BM25Store(collection_name="test", persist_dir="./test_bm25_index")

    # 添加测试文档
    docs = [
        Document(page_content="人工智能是计算机科学的一个分支，致力于创建智能系统", metadata={"source": "ai_intro.pdf"}),
        Document(page_content="机器学习是人工智能的子集，通过数据训练模型", metadata={"source": "ml_guide.pdf"}),
        Document(page_content="深度学习使用神经网络处理复杂数据", metadata={"source": "dl_basics.pdf"}),
        Document(page_content="自然语言处理让计算机理解人类语言", metadata={"source": "nlp.pdf"}),
        Document(page_content="RAG 检索增强生成结合了检索和生成能力", metadata={"source": "rag.pdf"}),
    ]
    ids = [f"doc_{i}" for i in range(len(docs))]

    store.add_documents(docs, ids)
    print(f"✅ 添加了 {store.count} 个文档")

    # 测试检索
    results = store.search("人工智能", k=3)
    print(f"✅ 搜索 '人工智能' 返回 {len(results)} 个结果:")
    for r in results:
        print(f"   - [{r['score']:.2f}] {r['content'][:50]}...")

    # 测试中文分词检索
    results = store.search("深度学习 神经网络", k=2)
    print(f"✅ 搜索 '深度学习 神经网络' 返回 {len(results)} 个结果:")
    for r in results:
        print(f"   - [{r['score']:.2f}] {r['content'][:50]}...")

    # 测试删除
    store.delete(["doc_0"])
    print(f"✅ 删除后剩余 {store.count} 个文档")

    # 清理
    store.clear()
    print("✅ BM25Store 测试完成\n")


def test_citation_engine():
    """测试引用溯源"""
    print("=" * 50)
    print("测试 CitationEngine")
    print("=" * 50)

    from app.services.citation.citation_engine import CitationEngine
    from langchain_core.documents import Document

    # 模拟检索文档
    docs = [
        Document(page_content="RAG 通过检索外部知识来增强大模型的回答能力", metadata={"source": "rag_intro.pdf", "page": 1}),
        Document(page_content="向量检索使用 embedding 相似度匹配", metadata={"source": "vector_search.pdf", "page": 5}),
        Document(page_content="BM25 是经典的关键词检索算法", metadata={"source": "bm25.pdf", "page": 3}),
    ]

    # 构建带编号的上下文
    context_text, doc_info = CitationEngine.build_context_with_ids(docs)
    print(f"✅ 构建带编号上下文:")
    print(f"   {context_text[:200]}...")

    # 模拟 LLM 回答（带引用）
    mock_answer = (
        "RAG 技术通过检索外部知识来增强回答 [citation:1]。"
        "它结合了向量检索 [citation:2] 和 BM25 关键词检索 [citation:3] 两种方式。"
    )

    # 提取引用
    cited = CitationEngine.format_cited_response(mock_answer, doc_info)
    print(f"\n✅ 提取到 {len(cited.citations)} 个引用:")
    for c in cited.citations:
        print(f"   [{c.citation_id}] {c.file_name} (p.{c.page_number}) - {c.source_text[:40]}...")

    # 生成 Markdown
    print(f"\n✅ Markdown 输出:")
    print(cited.to_markdown()[:300])

    # 测试序列化
    serialized = CitationEngine.serialize_for_stream(cited)
    print(f"\n✅ 序列化长度: {len(serialized)} 字符")

    # 清理
    print("✅ CitationEngine 测试完成\n")


def test_ragas_evaluator():
    """测试 RAGAS 评估器"""
    print("=" * 50)
    print("测试 RAGASEvaluator")
    print("=" * 50)

    from app.services.evaluation.ragas_evaluator import RAGASEvaluator, EvalSample

    # 创建评估器（无 Judge LLM，使用默认分数）
    evaluator = RAGASEvaluator(judge_llm=None)

    # 创建测试样本
    samples = [
        EvalSample(
            question="什么是 RAG？",
            answer="RAG 是检索增强生成技术，通过检索外部知识来增强大模型 [citation:1]",
            contexts=["RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术..."],
            ground_truth="RAG 是检索增强生成的缩写"
        ),
        EvalSample(
            question="BM25 是什么？",
            answer="BM25 是经典的关键词检索算法 [citation:1]",
            contexts=["BM25 是基于词频和逆文档频率的检索算法..."],
        ),
    ]

    print(f"✅ 创建了 {len(samples)} 个测试样本")

    # 注意：没有 Judge LLM 时会返回默认分数
    import asyncio
    result = asyncio.run(evaluator.evaluate(samples))

    print(f"\n{result.summary()}")
    print("✅ RAGASEvaluator 测试完成\n")


def test_hybrid_retriever_types():
    """测试混合检索器类型导入"""
    print("=" * 50)
    print("测试模块导入")
    print("=" * 50)

    try:
        from app.services.retrieval import HybridRetriever, BM25Store, Reranker
        print("✅ retrieval 模块导入成功")
    except Exception as e:
        print(f"❌ retrieval 模块导入失败: {e}")

    try:
        from app.services.citation import CitationEngine, Citation, CitedResponse
        print("✅ citation 模块导入成功")
    except Exception as e:
        print(f"❌ citation 模块导入失败: {e}")

    try:
        from app.services.evaluation import RAGASEvaluator, EvalSample, EvalResult
        print("✅ evaluation 模块导入成功")
    except Exception as e:
        print(f"❌ evaluation 模块导入失败: {e}")

    print()


if __name__ == "__main__":
    print("🚀 RAG Web UI 增强模块测试\n")

    test_hybrid_retriever_types()
    test_bm25_store()
    test_citation_engine()
    test_ragas_evaluator()

    print("=" * 50)
    print("✅ 所有测试完成！")
    print("=" * 50)
