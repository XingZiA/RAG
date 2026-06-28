"""
RAGAS 评估 API 端点
提供评估运行和历史查询接口
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel

from app.db.session import SessionLocal
from app.services.evaluation.ragas_evaluator import RAGASEvaluator, EvalSample, EvalResult

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


# ── 请求/响应模型 ──

class EvalSampleRequest(BaseModel):
    question: str
    ground_truth: Optional[str] = None


class EvalRequest(BaseModel):
    knowledge_base_id: int
    samples: List[EvalSampleRequest]
    judge_model: str = "gpt-4"


class EvalResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    overall_score: float
    sample_count: int
    details: List[dict]
    timestamp: str


class EvalHistoryItem(BaseModel):
    id: int
    knowledge_base_id: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    overall_score: float
    sample_count: int
    created_at: str


# ── API 端点 ──

@router.post("/run", response_model=EvalResponse)
async def run_evaluation(request: EvalRequest, db: Session = Depends(SessionLocal)):
    """
    运行 RAGAS 评估

    流程：
    1. 对每个问题调用 RAG 系统获取回答和检索上下文
    2. 使用 Judge LLM 评估四维指标
    3. 返回评估结果
    """
    try:
        from langchain_openai import ChatOpenAI
        from app.core.config import settings
        from app.services.chat_service_enhanced import generate_response
        from app.models.knowledge import KnowledgeBase

        # 验证知识库存在
        kb = db.query(KnowledgeBase).filter(KnowledgeBase.id == request.knowledge_base_id).first()
        if not kb:
            raise HTTPException(status_code=404, detail="知识库不存在")

        # 初始化 Judge LLM
        judge_llm = ChatOpenAI(
            model=request.judge_model,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_API_BASE,
            temperature=0
        )

        # 初始化评估器
        evaluator = RAGASEvaluator(judge_llm=judge_llm)

        # 对每个问题生成回答
        eval_samples = []
        for sample_req in request.samples:
            # 调用 RAG 链路获取回答和上下文
            answer = ""
            contexts = []

            messages = {"messages": []}
            async for chunk in generate_response(
                query=sample_req.question,
                messages=messages,
                knowledge_base_ids=[request.knowledge_base_id],
                chat_id=0,  # 评估用，不保存到数据库
                db=db
            ):
                # 解析流式输出
                if "__CITATIONS__" in chunk:
                    # 提取上下文信息
                    import json
                    import base64
                    try:
                        parts = chunk.split("__CITATIONS__")
                        if len(parts) >= 2:
                            citation_data = json.loads(base64.b64decode(parts[1]).decode())
                            contexts = [d.get('preview', '') for d in citation_data.get('docs', [])]
                    except:
                        pass

                if "__LLM_RESPONSE__" in chunk:
                    parts = chunk.split("__LLM_RESPONSE__")
                    if len(parts) >= 2:
                        answer = parts[-1].replace('\\n', '\n').replace('\\"', '"')

            eval_samples.append(EvalSample(
                question=sample_req.question,
                answer=answer,
                contexts=contexts,
                ground_truth=sample_req.ground_truth
            ))

        # 执行评估
        result = await evaluator.evaluate(eval_samples)

        # TODO: 保存评估结果到数据库
        # save_eval_result(db, request.knowledge_base_id, result)

        return EvalResponse(**result.to_dict())

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"评估失败: {str(e)}")


@router.get("/history")
async def get_eval_history(
    knowledge_base_id: int,
    limit: int = 10,
    db: Session = Depends(SessionLocal)
):
    """获取评估历史"""
    # TODO: 从数据库查询历史评估记录
    return {
        "knowledge_base_id": knowledge_base_id,
        "history": [],
        "message": "评估历史功能待实现"
    }


@router.get("/metrics")
async def get_metric_definitions():
    """获取评估指标说明"""
    return {
        "metrics": [
            {
                "name": "faithfulness",
                "display_name": "忠实度",
                "description": "回答中的事实性声明是否有检索到的上下文支持",
                "target": 0.85,
                "formula": "有依据的声明数 / 总声明数"
            },
            {
                "name": "answer_relevancy",
                "display_name": "回答相关性",
                "description": "回答与用户问题的相关程度",
                "target": 0.80,
                "formula": "由 Judge LLM 评分（0-1）"
            },
            {
                "name": "context_precision",
                "display_name": "上下文精确度",
                "description": "检索到的上下文中有多少是真正相关的",
                "target": 0.75,
                "formula": "相关文档的排名加权分数"
            },
            {
                "name": "context_recall",
                "display_name": "上下文召回率",
                "description": "参考答案中的要点是否都被检索到了",
                "target": 0.70,
                "formula": "被覆盖的要点数 / 总要点数"
            }
        ]
    }
