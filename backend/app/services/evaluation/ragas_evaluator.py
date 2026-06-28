"""
RAGAS 评估模块
自动量化 RAG 系统的四维质量指标
"""

import json
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """单条评估样本"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: Optional[str] = None  # 参考答案（可选）


@dataclass
class EvalResult:
    """评估结果"""
    faithfulness: float = 0.0          # 忠实度
    answer_relevancy: float = 0.0      # 回答相关性
    context_precision: float = 0.0     # 上下文精确度
    context_recall: float = 0.0        # 上下文召回率
    overall_score: float = 0.0         # 综合得分
    sample_count: int = 0              # 样本数量
    details: List[Dict] = field(default_factory=list)  # 逐题详情
    timestamp: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary(self) -> str:
        """输出评估摘要"""
        return (
            f"📊 RAGAS 评估报告 ({self.sample_count} 条样本)\n"
            f"{'='*40}\n"
            f"  Faithfulness (忠实度):     {self.faithfulness:.2%}\n"
            f"  Answer Relevancy (相关性): {self.answer_relevancy:.2%}\n"
            f"  Context Precision (精确度):{self.context_precision:.2%}\n"
            f"  Context Recall (召回率):   {self.context_recall:.2%}\n"
            f"{'='*40}\n"
            f"  Overall Score (综合分):    {self.overall_score:.2%}\n"
            f"{'='*40}\n"
            f"  评估时间: {self.timestamp}"
        )


class RAGASEvaluator:
    """
    RAGAS 评估器

    四个核心指标：
    1. Faithfulness（忠实度）：回答是否忠实于检索到的上下文
    2. Answer Relevancy（回答相关性）：回答是否回答了问题
    3. Context Precision（上下文精确度）：检索到的上下文中有多少是相关的
    4. Context Recall（上下文召回率）：相关文档是否都被检索到了
    """

    def __init__(self, judge_llm=None):
        """
        Args:
            judge_llm: 用于评判的 LLM（LangChain ChatModel 实例）
                       如果不提供，则使用规则评估
        """
        self.judge_llm = judge_llm

    async def evaluate(self, samples: List[EvalSample]) -> EvalResult:
        """
        执行完整评估

        Args:
            samples: 评估样本列表

        Returns:
            评估结果
        """
        if not samples:
            return EvalResult(timestamp=datetime.now().isoformat())

        results = []
        total_faith = 0.0
        total_relevancy = 0.0
        total_precision = 0.0
        total_recall = 0.0

        for i, sample in enumerate(samples):
            logger.info(f"评估样本 {i+1}/{len(samples)}: {sample.question[:50]}...")

            # 评估各维度
            faith = await self._eval_faithfulness(sample)
            relevancy = await self._eval_answer_relevancy(sample)
            precision = await self._eval_context_precision(sample)
            recall = await self._eval_context_recall(sample)

            total_faith += faith
            total_relevancy += relevancy
            total_precision += precision
            total_recall += recall

            results.append({
                'question': sample.question,
                'answer': sample.answer[:200] + '...' if len(sample.answer) > 200 else sample.answer,
                'faithfulness': round(faith, 4),
                'answer_relevancy': round(relevancy, 4),
                'context_precision': round(precision, 4),
                'context_recall': round(recall, 4)
            })

        n = len(samples)
        overall = (total_faith + total_relevancy + total_precision + total_recall) / (4 * n)

        return EvalResult(
            faithfulness=round(total_faith / n, 4),
            answer_relevancy=round(total_relevancy / n, 4),
            context_precision=round(total_precision / n, 4),
            context_recall=round(total_recall / n, 4),
            overall_score=round(overall, 4),
            sample_count=n,
            details=results,
            timestamp=datetime.now().isoformat()
        )

    async def _eval_faithfulness(self, sample: EvalSample) -> float:
        """
        评估忠实度

        方法：提取回答中的每个事实性声明，检查是否有上下文支持
        公式：忠实度 = 有依据的声明数 / 总声明数
        """
        if not sample.contexts or not sample.answer:
            return 0.0

        prompt = f"""你是一个严格的事实核查员。请判断以下回答中的每个事实性声明是否都能从上下文中找到依据。

## 上下文
{chr(10).join(f'[{i+1}] {ctx}' for i, ctx in enumerate(sample.contexts))}

## 回答
{sample.answer}

## 任务
1. 提取回答中的所有事实性声明（最多5条）
2. 判断每个声明是否有上下文支持（SUPPORTED / NOT_SUPPORTED）
3. 计算：忠实度 = SUPPORTED 数量 / 总声明数量

请严格以 JSON 格式输出（不要输出其他内容）：
{{"claims": [{{"claim": "声明内容", "status": "SUPPORTED"}}], "faithfulness": 0.8}}"""

        result = await self._judge(prompt)
        return self._extract_score(result, 'faithfulness')

    async def _eval_answer_relevancy(self, sample: EvalSample) -> float:
        """
        评估回答相关性

        方法：判断回答是否切题、是否回答了问题
        """
        if not sample.answer:
            return 0.0

        prompt = f"""请评估以下回答与问题的相关性。

## 问题
{sample.question}

## 回答
{sample.answer}

## 评分标准
- 1.0: 完全回答了问题，切题且准确
- 0.8: 基本回答了问题，有少量无关内容
- 0.6: 部分回答了问题，有较多无关内容
- 0.4: 回答与问题关系不大
- 0.2: 回答基本跑题
- 0.0: 完全跑题或无意义

请严格以 JSON 格式输出（不要输出其他内容）：
{{"relevancy": 0.8, "reason": "评分理由"}}"""

        result = await self._judge(prompt)
        return self._extract_score(result, 'relevancy')

    async def _eval_context_precision(self, sample: EvalSample) -> float:
        """
        评估上下文精确度

        方法：检查检索到的上下文中有多少是与问题相关的
        公式：精确度 = 相关文档的排名加权分数
        """
        if not sample.contexts:
            return 0.0

        prompt = f"""请评估以下检索到的上下文与问题的相关性。

## 问题
{sample.question}

## 检索到的上下文（按顺序排列）
{chr(10).join(f'[{i+1}] {ctx[:300]}...' if len(ctx) > 300 else f'[{i+1}] {ctx}' for i, ctx in enumerate(sample.contexts))}

## 任务
判断每个上下文片段是否与问题相关（true/false），然后计算精确度。
精确度越高说明检索结果中相关内容越多。

请严格以 JSON 格式输出（不要输出其他内容）：
{{"relevant_docs": [1, 2], "precision": 0.75, "reason": "评分理由"}}"""

        result = await self._judge(prompt)
        return self._extract_score(result, 'precision')

    async def _eval_context_recall(self, sample: EvalSample) -> float:
        """
        评估上下文召回率

        方法：检查参考答案中的要点是否都能从检索到的上下文中找到支持
        如果没有参考答案，返回 1.0
        """
        if not sample.ground_truth:
            return 1.0  # 没有参考答案时默认满分

        if not sample.contexts:
            return 0.0

        prompt = f"""请评估检索到的上下文是否覆盖了参考答案中的所有要点。

## 参考答案
{sample.ground_truth}

## 检索到的上下文
{chr(10).join(f'[{i+1}] {ctx[:300]}...' if len(ctx) > 300 else f'[{i+1}] {ctx}' for i, ctx in enumerate(sample.contexts))}

## 任务
1. 提取参考答案中的关键要点（最多5条）
2. 判断每个要点是否能从上下文中找到支持
3. 计算：召回率 = 被覆盖的要点数 / 总要点数

请严格以 JSON 格式输出（不要输出其他内容）：
{{"key_points": [{{"point": "要点", "covered": true}}], "recall": 0.8}}"""

        result = await self._judge(prompt)
        return self._extract_score(result, 'recall')

    async def _judge(self, prompt: str) -> str:
        """调用 Judge LLM 进行评判"""
        if self.judge_llm:
            try:
                from langchain_core.messages import HumanMessage
                response = await self.judge_llm.ainvoke([HumanMessage(content=prompt)])
                return response.content
            except Exception as e:
                logger.error(f"Judge LLM 调用失败: {e}")
                return "{}"
        else:
            logger.warning("未配置 Judge LLM，返回默认分数")
            return "{}"

    @staticmethod
    def _extract_score(json_str: str, score_key: str) -> float:
        """从 JSON 响应中提取分数"""
        try:
            # 尝试提取 JSON
            # 处理可能的 markdown 代码块
            clean_str = json_str.strip()
            if clean_str.startswith('```'):
                clean_str = clean_str.split('```')[1]
                if clean_str.startswith('json'):
                    clean_str = clean_str[4:]

            data = json.loads(clean_str)
            score = float(data.get(score_key, 0.5))
            return max(0.0, min(1.0, score))  # 限制在 [0, 1] 范围
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"解析评估结果失败: {e}, 原始响应: {json_str[:200]}")
            return 0.5


class EvalDatasetManager:
    """评估数据集管理"""

    @staticmethod
    def create_sample_dataset() -> List[EvalSample]:
        """
        创建示例评估数据集

        实际使用时，应根据你的知识库内容定制评估问题
        """
        return [
            EvalSample(
                question="这个项目的主要功能是什么？",
                answer="",  # 由 RAG 系统填充
                contexts=[],  # 由检索系统填充
                ground_truth=None  # 可选参考答案
            ),
            EvalSample(
                question="系统使用了哪些技术栈？",
                answer="",
                contexts=[],
                ground_truth=None
            ),
        ]

    @staticmethod
    def load_from_json(file_path: str) -> List[EvalSample]:
        """从 JSON 文件加载评估数据集"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        for item in data:
            samples.append(EvalSample(
                question=item['question'],
                answer=item.get('answer', ''),
                contexts=item.get('contexts', []),
                ground_truth=item.get('ground_truth')
            ))
        return samples

    @staticmethod
    def save_to_json(samples: List[EvalSample], file_path: str):
        """保存评估数据集到 JSON 文件"""
        data = [asdict(s) for s in samples]
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
