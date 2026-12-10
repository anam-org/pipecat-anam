#
# Copyright (c) 2024-2026, Daily
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for how :class:`AnamTransportClient` wires up and joins Daily.

``DailyTransportClient`` is mocked, so no live Daily/Anam connection is used.
"""

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from anam import PersonaConfig
from conftest import make_client
from pipecat.frames.frames import StartFrame
from pipecat.transports.daily.transport import DailyCallbacks

from pipecat_anam import AnamTransport
from pipecat_anam.transport import (
    _OPT_IN_SUBSCRIPTION_PROFILE,
    ANAM_AVATAR_USER_NAME,
    _token_user_id,
)


def _mock_daily_client(client, *, joined: bool) -> MagicMock:
    daily = MagicMock(leave=AsyncMock())

    async def join() -> None:
        if joined:
            await client._on_joined({})

    daily.join = AsyncMock(side_effect=join)
    return daily


@pytest.mark.asyncio
async def test_setup_builds_daily_callbacks_with_all_fields() -> None:
    """setup() passes a complete DailyCallbacks and builds the Daily client only once."""
    client = make_client()
    setup = MagicMock(audio_out_sample_rate=24000)

    with patch("pipecat_anam.transport.DailyTransportClient") as daily_cls:
        daily_cls.return_value.setup = AsyncMock()
        await client.setup(setup)
        await client.setup(setup)

    daily_cls.assert_called_once()
    callbacks = daily_cls.call_args.args[4]
    assert isinstance(callbacks, DailyCallbacks)
    # Catches callbacks that a later Pipecat version makes required.
    for name in DailyCallbacks.model_fields:
        callback = getattr(callbacks, name)
        assert callback is not None, name
        assert callable(callback), name
    assert callbacks.on_left == client._on_left
    assert callbacks.on_error == client._on_daily_error
    assert callbacks.on_participant_left is client._on_participant_disconnected
    assert callbacks.on_app_message == client._on_app_message
    status_callback = callbacks.on_network_connection_status_updated
    assert status_callback.args == ("on_network_connection_status_updated",)
    await status_callback({"status": "x"})
    daily_cls.return_value.setup.assert_awaited_once_with(setup)


@pytest.mark.asyncio
async def test_daily_join_without_on_joined_fails_start() -> None:
    """A Daily join that never fires on_joined fails start() and stops the client."""
    client = make_client()
    daily = _mock_daily_client(client, joined=False)
    client._daily_client = daily
    client._anam_connect = AsyncMock()
    client.update_subscriptions = AsyncMock()

    await client.start(StartFrame())

    client._on_error.assert_awaited_once()
    [message] = client._on_error.await_args.args
    assert message.startswith(
        "AnamTransport failed to start: Failed to join Daily room https://example.daily.co/test"
    )
    client.update_subscriptions.assert_not_awaited()
    daily.leave.assert_awaited_once()
    assert client.stop_called is True


@pytest.mark.asyncio
async def test_daily_join_on_joined_updates_subscriptions() -> None:
    """A successful Daily join applies the opt-in subscription profile."""
    client = make_client()
    daily = _mock_daily_client(client, joined=True)
    client._daily_client = daily
    client.update_subscriptions = AsyncMock()

    await client._daily_start_join()

    daily.join.assert_awaited_once()
    client.update_subscriptions.assert_awaited_once_with(
        profile_settings=_OPT_IN_SUBSCRIPTION_PROFILE
    )


_AVATAR = {"id": "avatar-1", "info": {"userName": ANAM_AVATAR_USER_NAME}}


@pytest.mark.asyncio
async def test_avatar_participant_joined_connects_the_avatar() -> None:
    transport = AnamTransport(
        api_key="test-api-key",
        persona_config=PersonaConfig(avatar_id="avatar-1", enable_audio_passthrough=True),
        daily_room_url="https://example.daily.co/test",
    )
    events = AsyncMock()
    transport._call_event_handler = events  # type: ignore[method-assign]

    await transport._on_participant_connected(_AVATAR)

    assert transport._client._avatar_participant_id == "avatar-1"
    assert transport._client._avatar_connected_event.is_set()
    events.assert_awaited_once_with("on_avatar_connected", _AVATAR)


@pytest.mark.asyncio
async def test_later_participant_with_avatar_name_does_not_replace_the_avatar() -> None:
    transport = AnamTransport(
        api_key="test-api-key",
        persona_config=PersonaConfig(avatar_id="avatar-1", enable_audio_passthrough=True),
        daily_room_url="https://example.daily.co/test",
    )
    events = AsyncMock()
    transport._call_event_handler = events  # type: ignore[method-assign]
    other = {"id": "other", "info": {"userName": ANAM_AVATAR_USER_NAME}}

    await transport._on_participant_connected(_AVATAR)
    await transport._on_participant_connected(other)

    assert transport._client.avatar_participant_id == "avatar-1"
    events.assert_awaited_once_with("on_avatar_connected", _AVATAR)


@pytest.mark.asyncio
async def test_signal_avatar_connected_pins_the_first_participant() -> None:
    client = make_client()

    assert client.signal_avatar_connected("avatar-1") is True
    assert client.signal_avatar_connected("avatar-1") is True
    assert client.signal_avatar_connected("other") is False
    assert client.avatar_participant_id == "avatar-1"


def _token(claims: dict) -> str:
    """An unsigned Daily-style meeting token. The transport never checks the signature."""

    def part(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'HS256', 'typ': 'JWT'})}.{part(claims)}.signature"


def test_token_user_id_reads_the_ud_claim() -> None:
    assert _token_user_id(_token({"r": "room", "u": "anam-avatar", "ud": "avatar-7f3a"})) == (
        "avatar-7f3a"
    )
    assert _token_user_id(_token({"r": "room", "u": "anam-avatar"})) is None
    assert _token_user_id(_token({"ud": ""})) is None
    assert _token_user_id(_token({"ud": 42})) is None
    assert _token_user_id(None) is None
    assert _token_user_id("") is None
    assert _token_user_id("not-a-token") is None
    assert _token_user_id("a.!!!.c") is None


def _transport_with_avatar_token(token: str | None) -> tuple[AnamTransport, AsyncMock]:
    transport = AnamTransport(
        api_key="test-api-key",
        persona_config=PersonaConfig(avatar_id="avatar-1", enable_audio_passthrough=True),
        daily_room_url="https://example.daily.co/test",
        daily_avatar_token=token,
    )
    events = AsyncMock()
    transport._call_event_handler = events  # type: ignore[method-assign]
    return transport, events


@pytest.mark.asyncio
async def test_avatar_token_user_id_identifies_the_avatar_instead_of_its_name() -> None:
    transport, events = _transport_with_avatar_token(
        _token({"u": ANAM_AVATAR_USER_NAME, "ud": "avatar-7f3a"})
    )
    same_name = {"id": "human-1", "info": {"userName": ANAM_AVATAR_USER_NAME, "userId": None}}
    avatar = {"id": "avatar-1", "info": {"userName": "renamed", "userId": "avatar-7f3a"}}

    await transport._on_participant_connected(same_name)

    assert not transport._client._avatar_connected_event.is_set()
    events.assert_awaited_once_with("on_client_connected", same_name)

    await transport._on_participant_connected(avatar)

    assert transport._client._avatar_participant_id == "avatar-1"
    events.assert_awaited_with("on_avatar_connected", avatar)


@pytest.mark.asyncio
async def test_avatar_token_without_user_id_identifies_the_avatar_by_name() -> None:
    transport, events = _transport_with_avatar_token(_token({"u": ANAM_AVATAR_USER_NAME}))

    await transport._on_participant_connected(_AVATAR)

    assert transport._client._avatar_participant_id == "avatar-1"
    events.assert_awaited_once_with("on_avatar_connected", _AVATAR)
