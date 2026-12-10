#
# Copyright (c) 2024-2026, Daily
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Daily errors that Daily reports while it holds its room lock.

``DailyTransportClient`` is real, so its room lock is real. Its join and leave calls
are stubbed, so no live Daily/Anam connection is used.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import TIMEOUT_SECS, _make_transport, _wait_until
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import StartFrame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.transports.daily.transport import DailyTransportClient
from pipecat.utils.asyncio.task_manager import TaskManager

from pipecat_anam import AnamTransport

ROOM_URL = "https://example.daily.co/test"


def _anam_client_cls() -> MagicMock:
    anam_client_cls = MagicMock()
    anam_client_cls.return_value.start_session = AsyncMock(
        return_value=SimpleNamespace(session_id="session-1", region=None)
    )
    anam_client_cls.return_value.stop_session = AsyncMock()
    return anam_client_cls


@asynccontextmanager
async def _transport(reported: list[str]) -> AsyncIterator[AnamTransport]:
    """An AnamTransport with a real Daily client. Its ``on_error`` appends to ``reported``."""
    transport = _make_transport()

    @transport.event_handler("on_error")
    async def on_error(_transport: AnamTransport, error: str) -> None:
        reported.append(error)

    await transport._client.setup(
        FrameProcessorSetup(
            clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=MagicMock()
        )
    )
    try:
        yield transport
    finally:
        # Release the Daily client without stop(), which hangs if this regresses.
        await transport._client._daily_client.cleanup()


async def _wait_for_error_reports(transport: AnamTransport) -> None:
    """Wait for the tasks that report Daily errors."""
    task_manager = transport._client._task_manager
    assert task_manager is not None
    tasks = [t for t in task_manager.current_tasks() if t.get_name().endswith("report_daily_error")]
    await asyncio.wait_for(asyncio.gather(*tasks), TIMEOUT_SECS)


@pytest.mark.asyncio
async def test_daily_join_error_fails_start() -> None:
    """A Daily join error is reported once, and start() stops the session and returns."""
    anam_client_cls = _anam_client_cls()
    reported: list[str] = []

    async def join_error(_daily: DailyTransportClient) -> tuple[None, str]:
        return None, "boom"

    with (
        patch("pipecat_anam.transport.AnamClient", anam_client_cls),
        patch.object(DailyTransportClient, "_join", join_error),
    ):
        async with _transport(reported) as transport:
            await asyncio.wait_for(transport._client.start(StartFrame()), TIMEOUT_SECS)
            await _wait_until(lambda: bool(reported))

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("session-1")
    assert reported == [f"Error joining {ROOM_URL}: boom"]


@pytest.mark.asyncio
async def test_daily_leave_error_during_stop_is_not_reported() -> None:
    """A Daily leave error during stop() is not reported, and stop() returns."""
    anam_client_cls = _anam_client_cls()
    reported: list[str] = []

    async def join_ok(_daily: DailyTransportClient) -> tuple[dict[str, Any], None]:
        return {"participants": {"local": {"id": "bot"}}}, None

    leave_error = AsyncMock(return_value="boom")

    with (
        patch("pipecat_anam.transport.AnamClient", anam_client_cls),
        patch.object(DailyTransportClient, "_join", join_ok),
        patch.object(DailyTransportClient, "_leave", leave_error),
        patch.object(DailyTransportClient, "update_subscriptions", AsyncMock()),
    ):
        async with _transport(reported) as transport:
            client = transport._client
            await client._anam_connect()
            await client._daily_start_join()
            await asyncio.wait_for(client.stop(), TIMEOUT_SECS)
            await _wait_for_error_reports(transport)

    leave_error.assert_awaited_once()
    anam_client_cls.return_value.stop_session.assert_awaited_once_with("session-1")
    assert reported == []


@pytest.mark.asyncio
async def test_daily_error_is_not_reported_once_stop_has_begun() -> None:
    """A Daily error that stop() overtakes before it is reported is only logged."""
    reported: list[str] = []
    async with _transport(reported) as transport:
        client = transport._client
        # stop() has begun before Daily reports the error. The scheduled report
        # task sees this when it runs, and only logs.
        client._stop_called = True
        await client._on_daily_error("boom")
        await _wait_for_error_reports(transport)
        await asyncio.wait_for(client.stop(), TIMEOUT_SECS)
    assert reported == []
