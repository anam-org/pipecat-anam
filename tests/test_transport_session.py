#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for how :class:`AnamTransportClient` starts and stops the Anam session.

``AnamClient`` is replaced by a mock, so no request leaves the process.
"""

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from anam import ClientOptions, PersonaConfig, SessionOptions
from conftest import make_client
from pipecat.frames.frames import StartFrame
from pipecat.utils.asyncio.task_manager import TaskManager


@pytest.fixture
def anam_client_cls() -> Iterator[MagicMock]:
    with patch("pipecat_anam.transport.AnamClient") as cls:
        cls.return_value.start_session = AsyncMock(
            return_value=SimpleNamespace(session_id="sess-1", region=None)
        )
        cls.return_value.stop_session = AsyncMock()
        yield cls


@pytest.mark.asyncio
async def test_session_starts_through_the_sdk_with_the_daily_app_message_protocol(
    anam_client_cls: MagicMock,
) -> None:
    persona = PersonaConfig(enable_audio_passthrough=True)
    client = make_client(
        persona_config=persona,
        daily_avatar_user_name="avatar",
        api_base_url="https://api.example",
        api_version="v9",
        region="eu",
        region_policy="strict",
    )

    await client._anam_connect()

    kwargs = anam_client_cls.call_args.kwargs
    assert kwargs["api_key"] == "test-api-key"
    assert kwargs["persona_config"] is persona
    options: ClientOptions = kwargs["options"]
    assert options.api_base_url == "https://api.example"
    assert options.api_version == "v9"
    assert options.client_label == "Pipecat:AnamTransport"

    [session_options] = anam_client_cls.return_value.start_session.await_args.args
    assert isinstance(session_options, SessionOptions)
    body = session_options.to_dict()
    assert body["egress"]["daily"] == {
        "roomUrl": "https://example.daily.co/test",
        "userName": "avatar",
        "protocol": "daily_app_message",
    }
    assert body["sessionReplay"] == {"enableSessionReplay": False}
    assert body["region"] == "eu"
    assert body["regionPolicy"] == "strict"
    assert client._session_id == "sess-1"


@pytest.mark.asyncio
async def test_stop_stops_the_session_before_leaving_daily(anam_client_cls: MagicMock) -> None:
    client = make_client()
    calls: list[str] = []
    anam_client_cls.return_value.stop_session.side_effect = lambda _: calls.append("stop_session")
    client._daily_client = MagicMock()
    client._daily_client.leave = AsyncMock(side_effect=lambda: calls.append("leave"))
    await client._anam_connect()

    await client.stop()
    await client.stop()

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    assert calls == ["stop_session", "leave"]
    assert client._session_id is None


@pytest.mark.asyncio
async def test_stop_leaves_daily_when_stopping_the_session_fails(
    anam_client_cls: MagicMock,
) -> None:
    client = make_client()
    anam_client_cls.return_value.stop_session.side_effect = RuntimeError("boom")
    client._daily_client = MagicMock()
    client._daily_client.leave = AsyncMock()
    await client._anam_connect()

    await client.stop()

    client._daily_client.leave.assert_awaited_once()
    assert client._session_id is None


@pytest.mark.asyncio
async def test_cancelling_one_stop_caller_does_not_skip_the_daily_leave(
    anam_client_cls: MagicMock,
) -> None:
    # On an EndFrame both transports call stop(). Pipeline cleanup can cancel the
    # input transport's call while it waits for stop_session.
    release = asyncio.Event()

    async def stop_session(_session_id: str) -> None:
        await release.wait()

    anam_client_cls.return_value.stop_session = AsyncMock(side_effect=stop_session)
    client = make_client()
    client._daily_client = MagicMock(leave=AsyncMock())
    await client._anam_connect()

    first = asyncio.create_task(client.stop())
    await asyncio.wait_for(_session_stopped(anam_client_cls), timeout=1)
    second = asyncio.create_task(client.stop())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not second.done()

    first.cancel()
    release.set()
    await second
    with pytest.raises(asyncio.CancelledError):
        await first

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    client._daily_client.leave.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_cancelled_while_the_send_task_cancels_still_stops_the_session(
    anam_client_cls: MagicMock,
) -> None:
    # The stop() caller is cancelled before start_session has returned the session id.
    release = _slow_start_session(anam_client_cls)
    client = make_client()
    client._daily_client = MagicMock(join=asyncio.Event().wait, leave=AsyncMock())
    send_cancelling = asyncio.Event()

    async def send() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            send_cancelling.set()
            await asyncio.Event().wait()

    client._task_manager = TaskManager()
    client._send_task = asyncio.create_task(send())
    start = asyncio.create_task(client.start(StartFrame()))
    await asyncio.sleep(0)
    stopper = asyncio.create_task(client.stop())
    await send_cancelling.wait()

    stopper.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopper
    release.set()
    assert client._stop_task is not None
    await asyncio.wait_for(asyncio.shield(client._stop_task), timeout=1)

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    client._daily_client.leave.assert_awaited_once()
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start


@pytest.mark.asyncio
async def test_stop_without_a_session_does_not_call_the_sdk(anam_client_cls: MagicMock) -> None:
    await make_client().stop()

    anam_client_cls.assert_not_called()


def _slow_start_session(anam_client_cls: MagicMock) -> asyncio.Event:
    """Hold start_session until the returned event is set, then return session sess-1."""
    release = asyncio.Event()

    async def start_session(_options: SessionOptions) -> SimpleNamespace:
        await release.wait()
        return SimpleNamespace(session_id="sess-1", region=None)

    anam_client_cls.return_value.start_session = AsyncMock(side_effect=start_session)
    return release


@pytest.mark.asyncio
async def test_failed_daily_join_still_stops_the_session_started_in_parallel(
    anam_client_cls: MagicMock,
) -> None:
    release = _slow_start_session(anam_client_cls)
    client = make_client()
    client._daily_client = MagicMock(join=AsyncMock(), leave=AsyncMock())

    start = asyncio.create_task(client.start(StartFrame()))
    await asyncio.sleep(0)
    assert not start.done()
    release.set()
    await start

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    client._on_error.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_during_start_waits_for_the_session_id_and_stops_the_session(
    anam_client_cls: MagicMock,
) -> None:
    release = _slow_start_session(anam_client_cls)
    client = make_client()
    client._daily_client = MagicMock(join=asyncio.Event().wait, leave=AsyncMock())
    client._task_manager = TaskManager()

    start = asyncio.create_task(client.start(StartFrame()))
    await asyncio.sleep(0)
    start.cancel()
    stop = asyncio.create_task(client.stop())
    await asyncio.sleep(0)
    assert not stop.done()
    release.set()
    await stop
    with pytest.raises(asyncio.CancelledError):
        await start

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    client._daily_client.leave.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelling_start_stops_the_session_without_a_later_stop(
    anam_client_cls: MagicMock,
) -> None:
    release = _slow_start_session(anam_client_cls)
    client = make_client()
    client._daily_client = MagicMock(join=asyncio.Event().wait, leave=AsyncMock())
    client._task_manager = TaskManager()

    start = asyncio.create_task(client.start(StartFrame()))
    await asyncio.sleep(0)
    start.cancel()
    # The shielded POST is still in flight. Release it, then let cancellation
    # finish and the detached stop() call stop_session.
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await start
    await asyncio.wait_for(_session_stopped(anam_client_cls), timeout=1)

    anam_client_cls.return_value.stop_session.assert_awaited_once_with("sess-1")
    client._daily_client.leave.assert_awaited_once()


async def _session_stopped(anam_client_cls: MagicMock) -> None:
    while anam_client_cls.return_value.stop_session.await_count == 0:
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_start_after_stop_does_not_create_a_session(anam_client_cls: MagicMock) -> None:
    client = make_client()
    client._daily_client = MagicMock()
    await client.stop()

    await client.start(StartFrame())

    anam_client_cls.assert_not_called()
