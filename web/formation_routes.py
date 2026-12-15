"""无需持久化状态的编队编辑与分析入口。"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from fl_space.formation import (
    FormationPlan,
    analyze_formation,
    analyze_formation_period,
    communication_profiles,
    optimize_formation,
    run_joint_config,
)

WEB_DIR = Path(__file__).resolve().parent
MAX_PLAN_BODY_BYTES = 64 * 1024
router = APIRouter()
_optimization_lock = Lock()


@router.get("/formation", include_in_schema=False)
async def formation_page() -> FileResponse:
    return FileResponse(WEB_DIR / "formation.html", media_type="text/html")


@router.get("/api/formation/default")
async def formation_default() -> dict[str, Any]:
    return FormationPlan.default().to_dict()


@router.get("/api/formation/profiles")
async def formation_profiles() -> dict[str, Any]:
    """返回可编辑的论文参数与缩比编队。"""
    return {"profiles": communication_profiles()}


async def _read_object(request: Request) -> dict[str, Any]:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_PLAN_BODY_BYTES:
            raise HTTPException(413, "编队方案数据过大")
        body.extend(chunk)

    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise HTTPException(422, "编队方案需为有效的 JSON 对象") from error
    if not isinstance(data, dict):
        raise HTTPException(422, "编队参数需为 JSON 对象")
    return data


async def _read_plan(request: Request) -> FormationPlan:
    try:
        return FormationPlan.from_dict(await _read_object(request))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.post("/api/formation/analyze")
async def formation_analysis(request: Request) -> dict[str, Any]:
    return await run_in_threadpool(analyze_formation, await _read_plan(request))


@router.post("/api/formation/period")
async def formation_period(
    request: Request,
    minimum_separation_km: float = Query(default=1.0, ge=0, le=20_000),
) -> dict[str, Any]:
    """评估一个共同轨道周期的全星对近接与链路可用性。"""
    plan = await _read_plan(request)
    return await run_in_threadpool(
        analyze_formation_period, plan, minimum_separation_km=minimum_separation_km
    )


def _run_optimization(data: dict[str, Any], joint: bool = False) -> dict[str, Any]:
    if not joint and (
        data.keys() - {"plan", "settings"} or not isinstance(data.get("settings", {}), dict)
    ):
        raise HTTPException(422, "请提交 plan 与可选的 settings 配置对象")
    if not _optimization_lock.acquire(blocking=False):
        raise HTTPException(429, "正在计算其他优化实验，请稍后重试")
    try:
        if joint:
            return run_joint_config(data, interactive=True)
        return optimize_formation(FormationPlan.from_dict(data.get("plan")), data.get("settings"))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        _optimization_lock.release()


@router.post("/api/formation/optimize")
async def formation_optimize(request: Request) -> dict[str, Any]:
    """在固定轨道与硬件条件下优化一圈内的链路部署，独立于训练会话。"""
    return await run_in_threadpool(_run_optimization, await _read_object(request))


@router.post("/api/formation/joint")
async def formation_joint(request: Request) -> dict[str, Any]:
    """只运行受限的业务回放，不读取文件、不启动训练、不修改 Session。"""
    return await run_in_threadpool(_run_optimization, await _read_object(request), True)
