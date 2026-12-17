# -*- coding: utf-8 -*-
"""P5 quiz router：next / submit / wrong-book 3 API + 额外 3 个辅助（复习模式抽题、单题详情、题型列表）。"""
from __future__ import annotations
from uuid import UUID

from app.auth.dependencies import CurrentUser, get_current_user
from fastapi import APIRouter, Depends, Query

from app.domains.video_learning import diagnosis as bloom_diagnosis
from app.domains.video_learning.bloom_schemas import BloomLevel
from app.domains.video_learning.diagnosis import (
    BloomAttemptDiagnosisResponse,
    BloomAttemptRequest,
    BloomQuestionListResponse,
    VariantAgents,
    VariantAttemptRequest,
    VariantAttemptResponse,
    VariantResponse,
    get_variant_agents,
)
from app.interactive.quiz import service
from app.interactive.quiz.schemas import (
    Question, SubmitAnswer, SubmitResult, WrongBookList,
)

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.get("/banks", summary="当前学生可练习的正式题库")
async def quiz_banks(current_user: CurrentUser = Depends(get_current_user)):
    return await service.available_banks(current_user.user_id)


@router.get("/next", response_model=Question, summary="下一道互动习题（优先到期错题，否则按薄弱知识点/学科/题型抽）")
async def quiz_next(
    current_user: CurrentUser = Depends(get_current_user),
    subject_code: str | None = Query(default=None, max_length=32, description="english / math / programming"),
    question_type: str | None = Query(default=None, max_length=16, description="SINGLE/MULTI/JUDGE/FILL/DRAG_SORT/MATCH"),
    course_id: int | None = Query(default=None, gt=0, description="当前课程模块 ID；本课学习轮次必须指定"),
    bank_id: int | None = Query(default=None, gt=0, description="从可用题库选择；不改变课程权限"),
    learning_loop_id: UUID | None = Query(default=None, description="本课学习轮次：服务端选取本课正式视频题库"),
) -> Question:
    return await service.next_question(current_user.user_id, subject_code=subject_code,
                                       question_type=question_type, course_id=course_id, bank_id=bank_id,
                                       **({'learning_loop_id':str(learning_loop_id)} if learning_loop_id else {}))


@router.post("/submit", response_model=SubmitResult, summary="提交作答：即时判分+解析，并写入错题本")
async def quiz_submit(
    payload: SubmitAnswer,
    current_user: CurrentUser = Depends(get_current_user),
) -> SubmitResult:
    return await service.submit(current_user.user_id, payload)


@router.get("/wrong-book", response_model=WrongBookList, summary="错题本列表：分页 + status 过滤 + 到期复习过滤")
async def quiz_wrong_book(
    current_user: CurrentUser = Depends(get_current_user),
    status: str = Query(default="ACTIVE", pattern=r"^(ACTIVE|MASTERED|ARCHIVED|ALL)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    subject_code: str | None = Query(default=None, max_length=32),
    only_due: bool = Query(default=False),
) -> WrongBookList:
    return await service.wrong_book_list(current_user.user_id, status=status, page=page, page_size=page_size,
                                          subject_code=subject_code, only_due=only_due)


@router.get("/wrong-next", response_model=Question, summary="错题复习模式：取一道到期错题（=复习模式的「下一道」）")
async def quiz_wrong_next(
    current_user: CurrentUser = Depends(get_current_user),
    subject_code: str | None = Query(default=None, max_length=32),
) -> Question:
    return await service.pick_wrong(current_user.user_id, subject_code=subject_code)


@router.get("/types", summary="支持题型枚举清单（给前端 Tab/筛选用）")
async def quiz_types() -> dict[str, str]:
    return {
        "SINGLE": "单选题",
        "MULTI": "多选题",
        "JUDGE": "判断题",
        "FILL": "填空题（含多空）",
        "DRAG_SORT": "拖拽排序",
        "MATCH": "连线匹配",
    }


@router.get("/question/{custom_code}", response_model=Question, summary="按 custom_code 取题目详情（打靶/自测用）")
async def quiz_question_detail(custom_code: str,
                               current_user: CurrentUser = Depends(get_current_user)) -> Question:
    q = await service.question_for_user(current_user.user_id, code=custom_code)
    if q is None:
        from app.common.exceptions import AppException as BizError
        raise BizError(404005, f"未找到 custom_code={custom_code}")
    return q


@router.get("/question-id/{question_id}", response_model=Question, summary="按正式题目 ID 精确读取（错题重做）")
async def quiz_question_detail_by_id(question_id: int,
                                     current_user: CurrentUser = Depends(get_current_user)) -> Question:
    q = await service.question_for_user(current_user.user_id, qid=question_id)
    if q is None:
        from app.common.exceptions import AppException as BizError
        raise BizError(404005, f"未找到已发布且具备 KP 关联的题目 id={question_id}")
    return q


@router.get("/bloom/questions", response_model=BloomQuestionListResponse, summary="查询当前学生可练的已发布 V2 布鲁姆视频题")
async def bloom_questions(
    current_user: CurrentUser = Depends(get_current_user),
    bloom_level: BloomLevel | None = Query(default=None),
    video_id: int | None = Query(default=None, gt=0),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> BloomQuestionListResponse:
    return await bloom_diagnosis.list_bloom_questions(
        current_user.user_id,
        bloom_level=bloom_level,
        video_id=video_id,
        page=page,
        page_size=page_size,
    )


@router.post("/bloom/attempts", response_model=BloomAttemptDiagnosisResponse, summary="提交 V2 布鲁姆题作答并执行 O(1) 实时错因归因")
async def bloom_attempt_submit(
    payload: BloomAttemptRequest,
    current_user: CurrentUser = Depends(get_current_user),
) -> BloomAttemptDiagnosisResponse:
    return await bloom_diagnosis.submit_bloom_attempt(current_user.user_id, payload)


@router.post("/diagnosis/{diagnosis_id}/variant", response_model=VariantResponse, summary="获取复用池变式题或生成同构变式题（带优雅降级）")
async def diagnosis_variant(
    diagnosis_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    agents: VariantAgents = Depends(get_variant_agents),
) -> VariantResponse:
    return await bloom_diagnosis.get_or_create_variant(current_user.user_id, diagnosis_id, agents)


@router.post("/variants/{variant_id}/attempts", response_model=VariantAttemptResponse, summary="提交变式巩固题作答并判分")
async def variant_attempt_submit(
    variant_id: int,
    payload: VariantAttemptRequest,
    current_user: CurrentUser = Depends(get_current_user),
) -> VariantAttemptResponse:
    return await bloom_diagnosis.submit_variant_attempt(current_user.user_id, variant_id, payload)
