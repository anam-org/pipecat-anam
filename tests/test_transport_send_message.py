#
# Copyright (c) 2024-2026, Daily
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for :meth:`AnamOutputTransport.send_message` and
:meth:`AnamTransportClient.send_message`.

These exercise the delegation added so that ``transport.output().send_message(frame)``
actually reaches the Daily app-message channel on :class:`AnamTransport` sessions,
mirroring ``DailyOutputTransport.send_message``. No live Daily/Anam connection is used;
constructor arguments that would normally reach Daily/Anam (tokens, callbacks) are
dummy values or mocks.
"""

from unittest.mock import AsyncMock, MagicMock, call

import pytest
from conftest import make_client
from loguru import logger
from pipecat.frames.frames import OutputTransportMessageUrgentFrame

from pipecat_anam.transport import AnamOutputTransport, AnamParams


@pytest.mark.asyncio
async def test_output_transport_send_message_delegates_to_client() -> None:
    """AnamOutputTransport.send_message awaits self._client.send_message with the frame."""
    frame = OutputTransportMessageUrgentFrame(message={"kind": "chat", "body": "hi"})
    transport = AnamOutputTransport(client=MagicMock(send_message=AsyncMock()), params=AnamParams())
    transport._client.send_message.return_value = None
    transport.push_error = AsyncMock()

    await transport.send_message(frame)

    transport._client.send_message.assert_awaited_once_with(frame)
    transport.push_error.assert_not_awaited()


@pytest.mark.asyncio
async def test_output_transport_send_message_pushes_error_on_failure() -> None:
    """A truthy error from the client triggers push_error; no exception is raised."""
    frame = OutputTransportMessageUrgentFrame(message={"kind": "chat", "body": "hi"})
    transport = AnamOutputTransport(client=MagicMock(send_message=AsyncMock()), params=AnamParams())
    transport._client.send_message.return_value = "boom"
    transport.push_error = AsyncMock()

    await transport.send_message(frame)

    transport.push_error.assert_awaited_once()
    (error_message,), _ = transport.push_error.call_args
    assert "boom" in error_message


@pytest.mark.asyncio
async def test_client_send_message_raises_before_setup() -> None:
    """AnamTransportClient.send_message raises RuntimeError when setup() hasn't run yet."""
    client = make_client()

    with pytest.raises(RuntimeError, match="send_message called before setup"):
        await client.send_message(OutputTransportMessageUrgentFrame(message="hi"))


@pytest.mark.asyncio
async def test_client_send_message_delegates_to_daily_client() -> None:
    """AnamTransportClient.send_message delegates to the underlying DailyTransportClient."""
    frame = OutputTransportMessageUrgentFrame(message="hi")
    client = make_client()
    client._daily_client = AsyncMock()
    client._daily_client.send_message.return_value = None

    result = await client.send_message(frame)

    client._daily_client.send_message.assert_awaited_once_with(frame)
    assert result is None


@pytest.mark.asyncio
async def test_failed_sends_to_the_avatar_push_the_first_failure_in_a_row() -> None:
    client = make_client()
    client._daily_client = AsyncMock()
    client._daily_client.send_message.side_effect = ["boom", "boom", None, "boom"]
    client.signal_avatar_connected("avatar")
    transport = AnamOutputTransport(client=client, params=AnamParams())
    transport.push_error = AsyncMock()
    client.on_send_error = transport.push_error

    for _ in range(4):
        await client.send_interrupt_message()

    assert (
        transport.push_error.await_args_list
        == [call("AnamTransport: failed to send agent.interrupt: boom")] * 2
    )


@pytest.mark.asyncio
async def test_failed_sends_to_the_avatar_log_the_first_failure_in_a_row() -> None:
    """Without an output transport, the failure is only logged."""
    client = make_client()
    client._daily_client = AsyncMock()
    client._daily_client.send_message.side_effect = ["boom", "boom", None, "boom"]
    client.signal_avatar_connected("avatar")
    errors: list[str] = []
    sink = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
    try:
        for _ in range(4):
            await client.send_interrupt_message()
    finally:
        logger.remove(sink)

    assert errors == ["AnamTransport: failed to send agent.interrupt: boom"] * 2
