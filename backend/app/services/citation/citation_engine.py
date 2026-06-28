"""
引用溯源引擎
从 LLM 回答中提取 [citation:x] 引用，匹配到原始检索文档
"""

import re
import json
import base64
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field, asdict
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """单条引用"""
    citation_id: int                # 引用编号 [citation:x]
    source_text: str                # 原始文本片段
    file_name: str                  # 来源文件名
    page_number: Optional[int]      # 页码（PDF）
    chunk_index: int                # chunk 序号
    relevance_score: float          # 相关性分数
    metadata: Dict = field(default_factory=dict)


@dataclass
class CitedResponse:
    """带引用的回答"""
    answer: str                     # 最终回答文本
    citations: List[Citation]       # 引用列表
    context_docs: List[Dict]        # 原始检索文档

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_markdown(self) -> str:
        """输出带引用的 Markdown 格式"""
        lines = [self.answer, "", "---", "### 📚 引用来源", ""]
        for c in self.citations:
            page_info = f" (第{c.page_number}页)" if c.page_number else ""
            lines.append(
                f"**[{c.citation_id}]** `{c.file_name}`{page_info}\n"
                f"> {c.source_text[:200]}{'...' if len(c.source_text) > 200 else ''}"
            )
            lines.append("")
        return "\n".join(lines)


class CitationEngine:
    """
    引用溯源引擎

    工作流程：
    1. 检索阶段：将检索到的文档编号化 [1], [2], [3]...
    2. 生成阶段：LLM 在回答中使用 [citation:1], [citation:2] 格式引用
    3. 解析阶段：从回答中提取所有引用，匹配到原始文档
    4. 展示阶段：前端展示引用来源，支持点击跳转
    """

    # 匹配 [citation:1] [citation:2] 等格式
    CITATION_PATTERN = re.compile(r'\[citation:(\d+)\]')

    @staticmethod
    def build_context_with_ids(documents: List[Document]) -> Tuple[str, List[Dict]]:
        """
        将检索文档编号化，构建带编号的上下文

        输入: [Document("xxx"), Document("yyy")]
        输出: ("[1] xxx\n\n[2] yyy", [{doc_id: 1, content: "xxx", ...}, ...])
        """
        context_parts = []
        doc_info = []

        for i, doc in enumerate(documents):
            doc_id = i + 1  # 从 1 开始编号

            # 构建带编号的上下文
            context_parts.append(f"[{doc_id}] {doc.page_content}")

            # 提取文件名（兼容不同 metadata 格式）
            file_name = (
                doc.metadata.get('source')
                or doc.metadata.get('file_name')
                or doc.metadata.get('filename')
                or '未知来源'
            )

            # 提取页码
            page_number = doc.metadata.get('page') or doc.metadata.get('page_number')

            # 记录文档元信息
            doc_info.append({
                'doc_id': doc_id,
                'content': doc.page_content,
                'file_name': file_name,
                'page_number': page_number,
                'chunk_index': doc.metadata.get('chunk_index', i),
                'metadata': doc.metadata
            })

        context_text = "\n\n".join(context_parts)
        return context_text, doc_info

    @staticmethod
    def extract_citations(
        answer: str,
        context_docs: List[Dict]
    ) -> List[Citation]:
        """
        从回答中提取引用，匹配到原始文档

        Args:
            answer: LLM 生成的回答（包含 [citation:x] 标记）
            context_docs: 编号化的文档信息列表

        Returns:
            引用列表
        """
        citations = []
        found_ids = set()

        for match in CitationEngine.CITATION_PATTERN.finditer(answer):
            doc_id = int(match.group(1))

            if doc_id in found_ids:
                continue  # 去重
            found_ids.add(doc_id)

            # 查找对应文档
            doc_info = next(
                (d for d in context_docs if d['doc_id'] == doc_id),
                None
            )

            if doc_info:
                citations.append(Citation(
                    citation_id=doc_id,
                    source_text=doc_info['content'],
                    file_name=doc_info['file_name'],
                    page_number=doc_info.get('page_number'),
                    chunk_index=doc_info.get('chunk_index', 0),
                    relevance_score=doc_info['metadata'].get(
                        'rerank_score',
                        doc_info['metadata'].get('fusion_score', 0.0)
                    ),
                    metadata=doc_info['metadata']
                ))
            else:
                logger.warning(f"引用 [citation:{doc_id}] 未找到对应文档")

        return citations

    @staticmethod
    def format_cited_response(
        answer: str,
        context_docs: List[Dict]
    ) -> CitedResponse:
        """构建完整的引用回答"""
        citations = CitationEngine.extract_citations(answer, context_docs)
        return CitedResponse(
            answer=answer,
            citations=citations,
            context_docs=context_docs
        )

    @staticmethod
    def serialize_for_stream(cited_response: CitedResponse) -> str:
        """
        序列化为前端可解析的格式（base64 编码）

        前端通过解析 __CITATIONS__xxx__CITATIONS__ 标记提取引用信息
        """
        data = {
            'citations': [
                {
                    'id': c.citation_id,
                    'text': c.source_text[:500],  # 截断避免过长
                    'file': c.file_name,
                    'page': c.page_number,
                    'score': round(c.relevance_score, 4)
                }
                for c in cited_response.citations
            ],
            'doc_count': len(cited_response.context_docs)
        }
        json_str = json.dumps(data, ensure_ascii=False)
        return base64.b64encode(json_str.encode()).decode()

    @staticmethod
    def get_citation_prompt() -> str:
        """
        获取带引用要求的系统提示词

        用于替换原始 QA prompt
        """
        return (
            "你是一个专业的知识库问答助手。根据给定的上下文回答用户问题。\n\n"
            "## 引用规则（必须遵守）\n"
            "1. 每个事实性陈述必须标注来源，格式为 [citation:编号]\n"
            "2. 编号对应上下文中文档的编号（如 [1] 对应 [citation:1]）\n"
            "3. 如果多个来源支持同一观点，列出所有引用：[citation:1][citation:2]\n"
            "4. 如果上下文没有相关信息，明确说明「根据现有知识库，未找到相关信息」\n"
            "5. 不要编造不在上下文中的信息\n\n"
            "## 上下文\n{context}\n\n"
            "## 回答要求\n"
            "- 准确、简洁、专业\n"
            "- 保留原文关键数据和术语\n"
            "- 使用中文回答（除非问题使用其他语言）\n"
            "- 回答长度控制在 500 字以内"
        )
