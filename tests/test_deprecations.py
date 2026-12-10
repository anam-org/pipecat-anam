#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Deprecated :class:`AnamTransport` arguments and methods warn and do nothing."""

import warnings
from unittest.mock import AsyncMock

import pytest
from anam import PersonaConfig
from conftest import _deprecations, _make_transport
from pipecat.utils import deprecation

from pipecat_anam import AnamTransport


@pytest.fixture(autouse=True)
def _reset_warned_sites(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pipecat warns once per call site per process. Use an empty registry for each test
    # and restore Pipecat's afterwards.
    monkeypatch.setattr(deprecation, "_warned_sites", set())


def test_ice_servers_warns_and_is_ignored() -> None:
    with pytest.warns(DeprecationWarning, match=r"ice_servers=\.\.\.\)` is deprecated"):
        transport = AnamTransport(
            api_key="test-api-key",
            persona_config=PersonaConfig(avatar_id="avatar-1", enable_audio_passthrough=True),
            daily_room_url="https://example.daily.co/test",
            ice_servers=[{"urls": "stun:stun.example.com"}],
        )
    assert not hasattr(transport._client, "_ice_servers")


def test_no_ice_servers_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _make_transport()
    assert _deprecations(caught) == []


@pytest.mark.asyncio
async def test_send_director_note_cue_warns_and_sends_nothing() -> None:
    transport = _make_transport()
    transport._client.send_message = AsyncMock()  # type: ignore[method-assign]
    transport._client.send_director_note = AsyncMock()  # type: ignore[method-assign]

    with pytest.warns(DeprecationWarning, match="director_note_cues_enabled=True"):
        await transport.send_director_note_cue("laughter", at_seconds=0.0)

    transport._client.send_message.assert_not_awaited()
    transport._client.send_director_note.assert_not_awaited()
