"""
混合检索引擎
向量语义检索 + BM25 关键词检索 + RRF/加权融合 + Reranker 重排序
"""

import logging
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

from .bm25_store import BM25Store
from .reranker import Reranker, RerankerFactory

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    混合检索引擎

    检索流程：
    1. 向量检索：语义相似度匹配（擅长理解意图）
    2. BM25 检索：精确关键词匹配（擅长专有名词、编号）
    3. 融合排序：RRF 或加权融合两路结果
    4. Reranker：使用交叉编码器精排（可选）
    """

    def __init__(
        self,
        vector_store,
        embeddings: Embeddings,
        collection_name: str,
        bm25_persist_dir: str = "./bm25_index",
        # Reranker 配置
        reranker_provider: str = "none",
        cohere_api_key: str = "",
        bge_api_url: str = "http://localhost:8080/rerank",
        # 检索参数
        vector_top_k: int = 10,
        bm25_top_k: int = 10,
        final_top_k: int = 5,
        # 融合策略
        fusion_method: str = "rrf",  # "rrf" | "weighted"
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
        rrf_k: int = 60
    ):
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.collection_name = collection_name

        # 初始化 BM25 索引
        self.bm25_store = BM25Store(
            collection_name=collection_name,
            persist_dir=bm25_persist_dir
        )

        # 初始化 Reranker
        self.reranker = RerankerFactory.create(
            provider=reranker_provider,
            cohere_api_key=cohere_api_key,
            bge_api_url=bge_api_url,
            top_n=final_top_k
        )

        self.vector_top_k = vector_top_k
        self.bm25_top_k = bm25_top_k
        self.final_top_k = final_top_k
        self.fusion_method = fusion_method
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

        logger.info(
            f"HybridRetriever 初始化: collection={collection_name}, "
            f"fusion={fusion_method}, reranker={reranker_provider}"
        )

    def add_documents(self, documents: List[Document], ids: List[str]):
        """
        同时添加到向量库和 BM25 索引

        Args:
            documents: 文档列表
            ids: 文档 ID 列表
        """
        # 添加到向量库
        self.vector_store.add_documents(documents)
        # 添加到 BM25 索引
        self.bm25_store.add_documents(documents, ids)
        logger.info(f"混合检索: 添加了 {len(documents)} 个文档到双索引")

    def delete(self, ids: List[str]):
        """同时从两个索引删除"""
        self.vector_store.delete(ids)
        self.bm25_store.delete(ids)
        logger.info(f"混合检索: 删除了 {len(ids)} 个文档")

    def retrieve(self, query: str) -> List[Document]:
        """
        混合检索主流程

        Args:
            query: 用户查询

        Returns:
            检索结果列表（经过融合和重排序）
        """
        # Step 1: 向量检索
        vector_docs = self._vector_search(query)

        # Step 2: BM25 检索
        bm25_docs = self._bm25_search(query)

        # Step 3: 融合排序
        if self.fusion_method == "rrf":
            fused_docs = self._rrf_fusion(vector_docs, bm25_docs)
        else:
            fused_docs = self._weighted_fusion(vector_docs, bm25_docs)

        # Step 4: Reranker 重排序
        final_docs = self.reranker.rerank(query, fused_docs)

        logger.info(
            f"混合检索完成: query='{query[:30]}...', "
            f"vector={len(vector_docs)}, bm25={len(bm25_docs)}, "
            f"fused={len(fused_docs)}, final={len(final_docs)}"
        )

        return final_docs

    def _vector_search(self, query: str) -> List[Document]:
        """向量语义检索"""
        try:
            results = self.vector_store.similarity_search_with_score(
                query, k=self.vector_top_k
            )
            docs = []
            for doc, score in results:
                doc.metadata['vector_score'] = float(score)
                docs.append(doc)
            return docs
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

    def _bm25_search(self, query: str) -> List[Document]:
        """BM25 关键词检索"""
        try:
            results = self.bm25_store.search(query, k=self.bm25_top_k)
            docs = []
            for item in results:
                doc = Document(
                    page_content=item['content'],
                    metadata={**item['metadata'], 'bm25_score': item['score']}
                )
                docs.append(doc)
            return docs
        except Exception as e:
            logger.error(f"BM25 检索失败: {e}")
            return []

    def _rrf_fusion(
        self, vector_docs: List[Document], bm25_docs: List[Document]
    ) -> List[Document]:
        """
        Reciprocal Rank Fusion (RRF) 融合

        RRF 公式: score(d) = Σ 1 / (k + rank_i(d))
        - k=60 是论文推荐的默认值
        - 对排名位置敏感，对分数尺度不敏感
        - 适合融合不同量纲的检索结果
        """
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        # 向量检索的 RRF 分数
        for rank, doc in enumerate(vector_docs):
            doc_key = self._doc_key(doc)
            rrf_score = 1.0 / (self.rrf_k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score * self.vector_weight
            doc_map[doc_key] = doc

        # BM25 检索的 RRF 分数
        for rank, doc in enumerate(bm25_docs):
            doc_key = self._doc_key(doc)
            rrf_score = 1.0 / (self.rrf_k + rank + 1)
            doc_scores[doc_key] = doc_scores.get(doc_key, 0) + rrf_score * self.bm25_weight
            if doc_key not in doc_map:
                doc_map[doc_key] = doc

        # 按融合分数排序
        sorted_keys = sorted(doc_scores.keys(), key=lambda k: doc_scores[k], reverse=True)

        result = []
        for key in sorted_keys[:self.final_top_k * 2]:  # 取多一些给 Reranker
            doc = doc_map[key]
            doc.metadata['fusion_score'] = doc_scores[key]
            result.append(doc)

        return result

    def _weighted_fusion(
        self, vector_docs: List[Document], bm25_docs: List[Document]
    ) -> List[Document]:
        """
        加权分数融合

        将两路检索的分数归一化后加权求和
        """
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        # 归一化向量分数
        if vector_docs:
            max_v = max(d.metadata.get('vector_score', 0) for d in vector_docs) or 1
            for doc in vector_docs:
                doc_key = self._doc_key(doc)
                norm_score = doc.metadata.get('vector_score', 0) / max_v
                doc_scores[doc_key] = doc_scores.get(doc_key, 0) + norm_score * self.vector_weight
                doc_map[doc_key] = doc

        # 归一化 BM25 分数
        if bm25_docs:
            max_b = max(d.metadata.get('bm25_score', 0) for d in bm25_docs) or 1
            for doc in bm25_docs:
                doc_key = self._doc_key(doc)
                norm_score = doc.metadata.get('bm25_score', 0) / max_b
                doc_scores[doc_key] = doc_scores.get(doc_key, 0) + norm_score * self.bm25_weight
                if doc_key not in doc_map:
                    doc_map[doc_key] = doc

        sorted_keys = sorted(doc_scores.keys(), key=lambda k: doc_scores[k], reverse=True)

        result = []
        for key in sorted_keys[:self.final_top_k * 2]:
            doc = doc_map[key]
            doc.metadata['fusion_score'] = doc_scores[key]
            result.append(doc)

        return result

    @staticmethod
    def _doc_key(doc: Document) -> str:
        """生成文档去重 key（用前100字符 + 文件名）"""
        file_name = doc.metadata.get('source', doc.metadata.get('file_name', ''))
        return f"{file_name}::{doc.page_content[:100]}"

    def as_retriever(self) -> BaseRetriever:
        """返回 LangChain Retriever 兼容接口"""
        parent = self

        class HybridRetrieverLC(BaseRetriever):
            """LangChain 兼容的混合检索器"""

            class Config:
                arbitrary_types_allowed = True

            def _get_relevant_documents(
                self, query: str, *, run_manager: CallbackManagerForRetrieverRun
            ) -> List[Document]:
                return parent.retrieve(query)

        return HybridRetrieverLC()
