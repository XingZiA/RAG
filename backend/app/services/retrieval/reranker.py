"""
Reranker 重排序器
支持 Cohere Reranker（云端）和 BGE-Reranker（本地部署）
"""

import logging
from typing import List, Optional
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class Reranker:
    """
    重排序器 — 对检索结果进行二次排序

    支持三种模式：
    - none: 不重排序，直接返回
    - cohere: 使用 Cohere Rerank API（云端，效果最好）
    - bge: 使用 BGE-Reranker（本地部署，免费）
    """

    def __init__(
        self,
        provider: str = "none",
        cohere_api_key: str = "",
        cohere_model: str = "rerank-v3.5",
        bge_api_url: str = "http://localhost:8080/rerank",
        bge_model: str = "BAAI/bge-reranker-v2-m3",
        top_n: int = 5
    ):
        self.provider = provider
        self.cohere_api_key = cohere_api_key
        self.cohere_model = cohere_model
        self.bge_api_url = bge_api_url
        self.bge_model = bge_model
        self.top_n = top_n

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        对检索结果重排序

        Args:
            query: 用户查询
            documents: 待重排序的文档列表

        Returns:
            重排序后的文档列表（Top-N）
        """
        if not documents:
            return []

        if self.provider == "none":
            return documents[:self.top_n]

        try:
            if self.provider == "cohere":
                return self._rerank_cohere(query, documents)
            elif self.provider == "bge":
                return self._rerank_bge(query, documents)
            else:
                logger.warning(f"未知的 Reranker provider: {self.provider}，跳过重排序")
                return documents[:self.top_n]
        except Exception as e:
            logger.error(f"Reranker 执行失败: {e}，返回原始排序")
            return documents[:self.top_n]

    def _rerank_cohere(self, query: str, documents: List[Document]) -> List[Document]:
        """
        使用 Cohere Reranker API

        注册地址: https://cohere.com/rerank
        免费额度: 100 次/月
        """
        try:
            import cohere
        except ImportError:
            logger.error("请安装 cohere: pip install cohere")
            return documents[:self.top_n]

        if not self.cohere_api_key:
            logger.warning("未配置 COHERE_API_KEY，跳过 Cohere Reranker")
            return documents[:self.top_n]

        co = cohere.Client(self.cohere_api_key)
        docs_text = [doc.page_content for doc in documents]

        results = co.rerank(
            model=self.cohere_model,
            query=query,
            documents=docs_text,
            top_n=min(self.top_n, len(documents))
        )

        reranked = []
        for result in results.results:
            doc = documents[result.index]
            # 深拷贝 metadata 避免修改原始对象
            new_metadata = {**doc.metadata, 'rerank_score': result.relevance_score}
            reranked.append(Document(
                page_content=doc.page_content,
                metadata=new_metadata
            ))

        logger.info(f"Cohere Reranker: {len(documents)} -> {len(reranked)} 个文档")
        return reranked

    def _rerank_bge(self, query: str, documents: List[Document]) -> List[Document]:
        """
        使用 BGE-Reranker（本地部署的 TEI 服务）

        部署方式：
        docker run -p 8080:80 \
          ghcr.io/huggingface/text-embeddings-inference:cpu-1.4 \
          --model-id BAAI/bge-reranker-v2-m3
        """
        import requests

        docs_text = [doc.page_content for doc in documents]

        response = requests.post(
            self.bge_api_url,
            json={
                "query": query,
                "documents": docs_text,
                "model": self.bge_model,
                "top_n": min(self.top_n, len(documents))
            },
            timeout=30
        )
        response.raise_for_status()
        results = response.json()

        reranked = []
        for item in results.get('results', []):
            doc = documents[item['index']]
            new_metadata = {**doc.metadata, 'rerank_score': item['relevance_score']}
            reranked.append(Document(
                page_content=doc.page_content,
                metadata=new_metadata
            ))

        logger.info(f"BGE Reranker: {len(documents)} -> {len(reranked)} 个文档")
        return reranked


class RerankerFactory:
    """Reranker 工厂类"""

    @staticmethod
    def create(
        provider: str = "none",
        cohere_api_key: str = "",
        bge_api_url: str = "http://localhost:8080/rerank",
        top_n: int = 5
    ) -> Reranker:
        return Reranker(
            provider=provider,
            cohere_api_key=cohere_api_key,
            bge_api_url=bge_api_url,
            top_n=top_n
        )
