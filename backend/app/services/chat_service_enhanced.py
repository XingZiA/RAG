"""
增强版 Chat Service
集成混合检索 + 引用溯源 + RAGAS 评估

相比原始 chat_service.py 的改动：
1. 使用 HybridRetriever 替代简单向量检索
2. 使用 CitationEngine 构建带编号的上下文
3. 修改 QA Prompt 强制要求引用
4. 流式输出时额外输出引用元数据
"""

import json
import base64
from typing import List, AsyncGenerator
from sqlalchemy.orm import Session
from langchain_openai import ChatOpenAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from app.core.config import settings
from app.models.chat import Message
from app.models.knowledge import KnowledgeBase, Document
from app.services.vector_store import VectorStoreFactory
from app.services.embedding.embedding_factory import EmbeddingsFactory
from app.services.llm.llm_factory import LLMFactory

# ── 新增导入 ──
from app.services.retrieval import HybridRetriever
from app.services.citation import CitationEngine, CitedResponse


async def generate_response(
    query: str,
    messages: dict,
    knowledge_base_ids: List[int],
    chat_id: int,
    db: Session
) -> AsyncGenerator[str, None]:
    """
    生成 RAG 回答（增强版）

    流程：
    1. 混合检索：向量 + BM25 → 融合 → Reranker
    2. 引用编号：将检索文档编号化
    3. LLM 生成：带引用要求的 Prompt
    4. 流式输出：回答文本 + 引用元数据
    """
    try:
        # ── Step 1: 创建消息记录 ──
        user_message = Message(content=query, role="user", chat_id=chat_id)
        db.add(user_message)
        db.commit()

        bot_message = Message(content="", role="assistant", chat_id=chat_id)
        db.add(bot_message)
        db.commit()

        # ── Step 2: 获取知识库 ──
        knowledge_bases = (
            db.query(KnowledgeBase)
            .filter(KnowledgeBase.id.in_(knowledge_base_ids))
            .all()
        )

        if not knowledge_bases:
            error_msg = "没有可用的知识库，请先上传文档。"
            yield f'0:"{error_msg}"\n'
            yield 'd:{"finishReason":"stop","usage":{"promptTokens":0,"completionTokens":0}}\n'
            bot_message.content = error_msg
            db.commit()
            return

        # ── Step 3: 初始化混合检索器 ──
        embeddings = EmbeddingsFactory.create()

        kb = knowledge_bases[0]  # 使用第一个知识库
        vector_store = VectorStoreFactory.create(
            store_type=settings.VECTOR_STORE_TYPE,
            collection_name=f"kb_{kb.id}",
            embedding_function=embeddings,
        )

        hybrid_retriever = HybridRetriever(
            vector_store=vector_store,
            embeddings=embeddings,
            collection_name=f"kb_{kb.id}",
            # Reranker 配置（从 settings 读取）
            reranker_provider=getattr(settings, 'RERANKER_PROVIDER', 'none'),
            cohere_api_key=getattr(settings, 'COHERE_API_KEY', ''),
            bge_api_url=getattr(settings, 'BGE_RERANKER_URL', 'http://localhost:8080/rerank'),
            # 检索参数
            vector_top_k=10,
            bm25_top_k=10,
            final_top_k=5,
            # 融合策略
            fusion_method="rrf",
            vector_weight=0.7,
            bm25_weight=0.3
        )

        # ── Step 4: 初始化 LLM ──
        llm = LLMFactory.create()

        # ── Step 5: 构建 RAG Chain ──

        # 5a. 历史感知查询重写
        contextualize_q_system_prompt = (
            "给定聊天历史和最新用户问题，"
            "如果最新问题引用了聊天历史中的上下文，请将其改写为独立问题。"
            "如果不需要改写，则直接返回原问题。不要回答问题。"
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        history_aware_retriever = create_history_aware_retriever(
            llm,
            hybrid_retriever.as_retriever(),  # 使用混合检索器
            contextualize_q_prompt
        )

        # 5b. 带引用要求的 QA Prompt
        qa_system_prompt = CitationEngine.get_citation_prompt()
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # 5c. 文档格式化（带编号）
        document_prompt = PromptTemplate.from_template(
            "[{page_content}]\n来源: {source}\n"
        )

        # 5d. QA Chain
        question_answer_chain = create_stuff_documents_chain(
            llm,
            qa_prompt,
            document_variable_name="context",
            document_prompt=document_prompt
        )

        # 5e. Retrieval Chain
        rag_chain = create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain,
        )

        # ── Step 6: 构建聊天历史 ──
        chat_history = []
        for message in messages["messages"]:
            if message["role"] == "user":
                chat_history.append(HumanMessage(content=message["content"]))
            elif message["role"] == "assistant":
                content = message["content"]
                if "__LLM_RESPONSE__" in content:
                    content = content.split("__LLM_RESPONSE__")[-1]
                chat_history.append(AIMessage(content=content))

        # ── Step 7: 流式生成回答 ──
        full_response = ""
        context_docs = []
        citation_emitted = False

        async for chunk in rag_chain.astream({
            "input": query,
            "chat_history": chat_history
        }):
            # 7a. 处理检索上下文
            if "context" in chunk and not citation_emitted:
                context_docs = chunk["context"]

                # 构建带编号的上下文（用于引用溯源）
                context_text, doc_info = CitationEngine.build_context_with_ids(context_docs)

                # 输出引用元数据
                citation_data = {
                    'docs': [
                        {
                            'id': d['doc_id'],
                            'file': d['file_name'],
                            'page': d.get('page_number'),
                            'preview': d['content'][:150]
                        }
                        for d in doc_info
                    ]
                }
                escaped = json.dumps(citation_data, ensure_ascii=False)
                base64_citation = base64.b64encode(escaped.encode()).decode()

                # 使用特殊标记传递引用信息
                yield f'0:"__CITATIONS__{base64_citation}__CITATIONS__"\n'
                full_response += f"__CITATIONS__{base64_citation}__CITATIONS__"
                citation_emitted = True

                # 同时输出原始 context（兼容前端）
                serializable_context = []
                for context in context_docs:
                    serializable_doc = {
                        "page_content": context.page_content.replace('"', '\\"'),
                        "metadata": context.metadata,
                    }
                    serializable_context.append(serializable_doc)

                escaped_context = json.dumps({"context": serializable_context})
                base64_context = base64.b64encode(escaped_context.encode()).decode()

                separator = "__LLM_RESPONSE__"
                yield f'0:"{base64_context}{separator}"\n'
                full_response += base64_context + separator

            # 7b. 处理 LLM 回答
            if "answer" in chunk:
                answer_chunk = chunk["answer"]
                full_response += answer_chunk

                escaped_chunk = (answer_chunk
                    .replace('"', '\\"')
                    .replace('\n', '\\n'))
                yield f'0:"{escaped_chunk}"\n'

        # ── Step 8: 提取引用信息 ──
        if context_docs and citation_emitted:
            # 从完整回答中提取引用
            answer_text = full_response.split("__LLM_RESPONSE__")[-1] if "__LLM_RESPONSE__" in full_response else full_response
            _, doc_info = CitationEngine.build_context_with_ids(context_docs)
            cited_response = CitationEngine.format_cited_response(answer_text, doc_info)

            # 输出结构化引用数据
            if cited_response.citations:
                citation_summary = json.dumps({
                    'type': 'citation_summary',
                    'citations': [
                        {
                            'id': c.citation_id,
                            'file': c.file_name,
                            'page': c.page_number,
                            'text': c.source_text[:200],
                            'score': round(c.relevance_score, 4)
                        }
                        for c in cited_response.citations
                    ]
                }, ensure_ascii=False)
                base64_summary = base64.b64encode(citation_summary.encode()).decode()
                yield f'0:"__CITATION_SUMMARY__{base64_summary}__CITATION_SUMMARY__"\n'

        # ── Step 9: 保存回答 ──
        bot_message.content = full_response
        db.commit()

    except Exception as e:
        error_message = f"生成回答时出错: {str(e)}"
        print(error_message)
        yield '3:{text}\n'.format(text=error_message)

        if 'bot_message' in locals():
            bot_message.content = error_message
            db.commit()
    finally:
        db.close()
