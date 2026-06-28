"""
BM25 关键词检索索引
基于 rank_bm25 库实现，支持中文分词（jieba）
"""

import os
import json
import pickle
import logging
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class BM25Store:
    """BM25 关键词检索索引，支持持久化"""

    def __init__(self, collection_name: str, persist_dir: str = "./bm25_index"):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self.index_path = os.path.join(persist_dir, f"{collection_name}.pkl")
        self.docs_path = os.path.join(persist_dir, f"{collection_name}_docs.json")

        # 文档列表: [{id, content, metadata}, ...]
        self._documents: List[Dict] = []
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []

        # 延迟加载 jieba（首次使用时初始化）
        self._jieba = None

        self._load()

    def _get_jieba(self):
        """延迟加载 jieba 分词器"""
        if self._jieba is None:
            try:
                import jieba
                self._jieba = jieba
                # 预热，避免首次分词慢
                self._jieba.initialize()
            except ImportError:
                logger.warning("jieba 未安装，使用简单字符分割。请运行: pip install jieba")
                self._jieba = False
        return self._jieba

    def _tokenize(self, text: str) -> List[str]:
        """
        中文分词
        - 优先使用 jieba 分词
        - 回退到简单字符分割
        - 过滤单字符和空白 token
        """
        jieba = self._get_jieba()
        if jieba:
            tokens = list(jieba.cut(text))
        else:
            # 简单回退：按字符分割
            tokens = list(text)

        # 过滤：去除空白和单字符（保留有意义的单字如"AI"）
        return [t.strip().lower() for t in tokens if len(t.strip()) > 1]

    def _load(self):
        """从磁盘加载索引"""
        try:
            if os.path.exists(self.docs_path):
                with open(self.docs_path, 'r', encoding='utf-8') as f:
                    self._documents = json.load(f)
                logger.info(f"BM25: 加载了 {len(self._documents)} 个文档 ({self.collection_name})")
                self._rebuild_index()
        except Exception as e:
            logger.error(f"BM25 加载失败: {e}")
            self._documents = []

    def _save(self):
        """持久化到磁盘"""
        try:
            os.makedirs(self.persist_dir, exist_ok=True)
            with open(self.docs_path, 'w', encoding='utf-8') as f:
                json.dump(self._documents, f, ensure_ascii=False, indent=2)
            with open(self.index_path, 'wb') as f:
                pickle.dump({
                    'tokenized_corpus': self._tokenized_corpus,
                }, f)
            logger.debug(f"BM25: 索引已保存 ({self.collection_name})")
        except Exception as e:
            logger.error(f"BM25 保存失败: {e}")

    def _rebuild_index(self):
        """重建 BM25 索引"""
        self._tokenized_corpus = [
            self._tokenize(doc['content']) for doc in self._documents
        ]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def add_documents(self, documents: List[Document], ids: List[str]):
        """
        添加文档到 BM25 索引

        Args:
            documents: LangChain Document 列表
            ids: 对应的文档 ID 列表
        """
        for doc, doc_id in zip(documents, ids):
            # 去重：如果已存在相同 ID，先删除
            self._documents = [d for d in self._documents if d['id'] != doc_id]

            self._documents.append({
                'id': doc_id,
                'content': doc.page_content,
                'metadata': doc.metadata
            })

        self._rebuild_index()
        self._save()
        logger.info(f"BM25: 添加了 {len(documents)} 个文档，当前共 {len(self._documents)} 个")

    def delete(self, ids: List[str]):
        """
        删除指定 ID 的文档

        Args:
            ids: 要删除的文档 ID 列表
        """
        id_set = set(ids)
        before_count = len(self._documents)
        self._documents = [d for d in self._documents if d['id'] not in id_set]
        after_count = len(self._documents)

        self._rebuild_index()
        self._save()
        logger.info(f"BM25: 删除了 {before_count - after_count} 个文档")

    def search(self, query: str, k: int = 10) -> List[Dict]:
        """
        BM25 关键词检索

        Args:
            query: 查询文本
            k: 返回结果数量

        Returns:
            检索结果列表，每项包含 {id, content, metadata, score}
        """
        if not self._bm25 or not self._documents:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)

        # 按分数排序取 Top-K
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有匹配的结果
                results.append({
                    'id': self._documents[idx]['id'],
                    'content': self._documents[idx]['content'],
                    'metadata': self._documents[idx]['metadata'],
                    'score': float(scores[idx])
                })

        return results

    def clear(self):
        """清空索引"""
        self._documents = []
        self._tokenized_corpus = []
        self._bm25 = None

        if os.path.exists(self.index_path):
            os.remove(self.index_path)
        if os.path.exists(self.docs_path):
            os.remove(self.docs_path)

        logger.info(f"BM25: 索引已清空 ({self.collection_name})")

    @property
    def count(self) -> int:
        """返回索引中的文档数量"""
        return len(self._documents)
