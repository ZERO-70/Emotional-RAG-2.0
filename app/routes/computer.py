"""Endpoints for the Windows computer-use worker and the Telegram bot.

All behind one bearer token (COMPUTER_TOKEN). With the feature off or no
token set, every endpoint answers 503 so nothing can queue or claim work.
See app/services/computer_tasks.py for the flow.
"""
import hmac
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.services import computer_tasks

router = APIRouter(prefix="/computer")


def _auth(authorization: Optional[str]) -> None:
    if not computer_tasks.is_enabled():
        raise HTTPException(status_code=503, detail="computer tool disabled")
    expected = f"Bearer {settings.computer_token}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="bad token")


class TaskResult(BaseModel):
    id: int
    ok: bool
    summary: str = ""
    screenshot_b64: Optional[str] = None


@router.get("/next")
async def next_task(authorization: Optional[str] = Header(None)):
    _auth(authorization)
    return {"task": computer_tasks.claim_next()}


@router.post("/result")
async def post_result(body: TaskResult, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    if not computer_tasks.save_result(body.id, body.ok, body.summary, body.screenshot_b64):
        raise HTTPException(status_code=404, detail="no such running task")
    return {"saved": True}


@router.get("/done")
async def done_tasks(authorization: Optional[str] = Header(None)):
    _auth(authorization)
    return {"results": computer_tasks.undelivered()}


@router.post("/ack/{task_id}")
async def ack_task(task_id: int, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    return {"acked": computer_tasks.ack(task_id)}


@router.get("/status")
async def status(authorization: Optional[str] = Header(None)):
    _auth(authorization)
    return {"worker_online": computer_tasks.worker_online()}
