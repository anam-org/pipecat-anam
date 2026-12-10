#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for how :class:`AnamOutputTransport` and :class:`AnamTransportClient` talk to the
avatar over Daily app messages.

The Daily client is replaced by a fake that records the messages sent to the avatar.
"""

import asyncio
import base64
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import make_client
from loguru import logger
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.daily.transport import DailyOutputTransportMessageUrgentFrame
from pipecat.utils.asyncio.task_manager import TaskManager

import pipecat_anam.transport as anam_transport
from pipecat_anam.transport import (
    END_OF_UTTERANCE_TIMEOUT,
    AnamInputTransport,
    AnamOutputTransport,
    AnamParams,
    AnamTransportClient,
)

# 50 ms of 24 kHz PCM16 mono.
_FRAME_BYTES = 2400
_SESSION_ID = "session-1"
_AUDIO_KEYS = {"event_type", "session_id", "audio", "sample_rate", "end_sequence", "context_id"}
_AVATAR_ID = "avatar-participant"
_INTERRUPT = {"event_type": "agent.interrupt"}


class _FakeDaily:
    """Stands in for ``DailyTransportClient``: records app messages sent to the avatar."""

    def __init__(self, *, block_first_audio: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self.sent_at: list[float] = []
        self._block_first_audio = block_first_audio

    async def send_message(self, frame: DailyOutputTransportMessageUrgentFrame) -> None:
        assert frame.participant_id == _AVATAR_ID
        self.sent.append(frame.message)
        self.sent_at.append(time.monotonic())
        if self._block_first_audio and frame.message.get("event_type") == "agent.audio":
            self._block_first_audio = False
            await asyncio.Event().wait()

    async def leave(self) -> None:
        pass

    async def cleanup(self) -> None:
        pass

    def audio(self) -> list[dict[str, Any]]:
        return [m for m in self.sent if m.get("event_type") == "agent.audio"]


def _client(daily: _FakeDaily, *, session_ready: bool = True) -> AnamTransportClient:
    client = make_client()
    client._daily_client = daily  # type: ignore[assignment]
    client._session_id = _SESSION_ID
    client.signal_avatar_connected(_AVATAR_ID)
    if session_ready:
        client._session_ready_event.set()
    return client


async def _speaking(
    client: AnamTransportClient, started: bool, context_ids: list[str] | None = None
) -> None:
    event_type = "system.BotStartedSpeaking" if started else "system.BotStoppedSpeaking"
    message: dict[str, Any] = {"event_type": event_type}
    if context_ids is not None:
        message["context_ids"] = context_ids
    await client._on_app_message(message, _AVATAR_ID)


def _tts(context_id: str | None, frames: int, sample_rate: int = 24000) -> list[Frame]:
    """``frames`` frames of 50 ms each."""
    return [
        TTSAudioRawFrame(
            audio=b"\x01\x00" * (sample_rate // 20),
            sample_rate=sample_rate,
            num_channels=1,
            context_id=context_id,
        )
        for _ in range(frames)
    ]


async def _wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0.01)


def _sentence(context_id: str | None, delivery: list[str] | None) -> TTSTextFrame:
    """A sentence from a TTS service without word timestamps, which has no PTS."""
    return TTSTextFrame("Hello.", text_type="sentence", context_id=context_id, delivery=delivery)


def _director_notes(daily: _FakeDaily) -> list[dict[str, Any]]:
    return [m for m in daily.sent if m.get("event_type") == "agent.director_note"]


def _sizes(messages: list[dict[str, Any]]) -> list[int]:
    return [len(base64.b64decode(m["audio"])) for m in messages]


_DIRECTOR_NOTES = AnamParams(director_note_cues_enabled=True)


@asynccontextmanager
async def _output_transport(client: AnamTransportClient) -> AsyncIterator[AnamOutputTransport]:
    """An output transport set up as a pipeline would, for tests that call process_frame()."""
    transport = AnamOutputTransport(client=client, params=AnamParams())
    await transport.setup(
        FrameProcessorSetup(
            clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=MagicMock()
        )
    )
    try:
        yield transport
    finally:
        await transport.cleanup()


async def _run(
    client: AnamTransportClient,
    frames: list[Frame],
    audio_out_sample_rate: int = 24000,
    params: AnamParams | None = None,
) -> list[Frame]:
    transport = AnamOutputTransport(client=client, params=params or AnamParams())
    down, _ = await run_test(
        transport,
        frames_to_send=[*frames, SleepFrame(END_OF_UTTERANCE_TIMEOUT + 0.15)],
        pipeline_params=PipelineParams(audio_out_sample_rate=audio_out_sample_rate),
    )
    return list(down)


@pytest.mark.parametrize("sample_rate", [24000, 16000, 44100])
@pytest.mark.asyncio
async def test_tts_audio_is_cut_into_100ms_segments(sample_rate: int) -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            TTSStartedFrame(context_id="c1"),
            *_tts("c1", 21, sample_rate),
            TTSStoppedFrame(context_id="c1"),
        ],
        audio_out_sample_rate=sample_rate,
    )

    audio = daily.audio()
    segment = sample_rate * 2 // 10
    assert _sizes(audio) == [segment] * 10 + [sample_rate // 10]
    assert [m["end_sequence"] for m in audio] == [False] * (len(audio) - 1) + [True]
    assert all(m["sample_rate"] == sample_rate for m in audio)
    assert all(set(m) == _AUDIO_KEYS for m in audio)


@pytest.mark.asyncio
async def test_audio_without_tts_started_opens_an_utterance() -> None:
    daily = _FakeDaily()

    await _run(_client(daily), [*_tts("c1", 3), TTSStoppedFrame(context_id="c1")])

    audio = daily.audio()
    assert _sizes(audio) == [4800, _FRAME_BYTES]
    assert [m["end_sequence"] for m in audio] == [False, True]


@pytest.mark.asyncio
async def test_tts_started_of_a_new_context_ends_the_open_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            TTSStartedFrame(context_id="c1"),
            *_tts("c1", 1),
            TTSStartedFrame(context_id="c1"),
            *_tts("c1", 1),
            TTSStartedFrame(context_id="c2"),
            *_tts("c2", 1),
            TTSStoppedFrame(context_id="c2"),
        ],
    )

    audio = daily.audio()
    assert _sizes(audio) == [4800, 0, _FRAME_BYTES]
    assert [m["end_sequence"] for m in audio] == [False, True, True]
    # The empty message that ends c1 still names c1.
    assert [m["context_id"] for m in audio] == ["c1", "c1", "c2"]


@pytest.mark.asyncio
async def test_audio_without_a_tts_context_id_sends_no_context_id() -> None:
    daily = _FakeDaily()

    await _run(_client(daily), [*_tts(None, 3), TTSStoppedFrame()])

    audio = daily.audio()
    assert [m["end_sequence"] for m in audio] == [False, True]
    assert all("context_id" not in m for m in audio)


@pytest.mark.asyncio
async def test_an_utterance_without_audio_sends_nothing() -> None:
    daily = _FakeDaily()

    await _run(_client(daily), [TTSStartedFrame(context_id="c1"), TTSStoppedFrame(context_id="c1")])

    assert daily.sent == []


@pytest.mark.asyncio
async def test_each_tts_context_is_its_own_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts("c1", 1),
            TTSStoppedFrame(context_id="c1"),
            *_tts("c2", 1),
            TTSStoppedFrame(context_id="c2"),
        ],
    )

    audio = daily.audio()
    assert [m["end_sequence"] for m in audio] == [True, True]


@pytest.mark.asyncio
async def test_interrupt_is_sent_without_waiting_behind_queued_audio() -> None:
    daily = _FakeDaily(block_first_audio=True)

    await _run(
        _client(daily),
        [
            *_tts("c1", 10),
            SleepFrame(0.05),
            InterruptionFrame(),
            SleepFrame(0.05),
            *_tts("c1", 4),
            TTSStoppedFrame(context_id="c1"),
            *_tts("c2", 4),
            TTSStoppedFrame(context_id="c2"),
        ],
    )

    first, interrupt, *rest = daily.sent
    assert first["event_type"] == "agent.audio"
    assert interrupt == _INTERRUPT
    assert sum(_sizes(m for m in rest if m.get("event_type") == "agent.audio")) == 4 * _FRAME_BYTES


@pytest.mark.asyncio
async def test_interrupt_is_sent_even_when_the_avatar_has_nothing_to_play() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            InterruptionFrame(),
            SleepFrame(0.05),
            InterruptionFrame(),
        ],
    )

    assert daily.sent == [_INTERRUPT, _INTERRUPT]


@pytest.mark.asyncio
async def test_avatar_speaking_events_become_bot_speaking_frames() -> None:
    daily = _FakeDaily()
    client = _client(daily)

    async def report_speaking() -> None:
        await _wait_until(lambda: bool(daily.audio()))
        await _speaking(client, True)
        await _speaking(client, False)

    down, _ = await asyncio.gather(
        _run(client, [*_tts("c1", 2), TTSStoppedFrame(context_id="c1"), SleepFrame(0.1)]),
        report_speaking(),
    )

    speaking = [f for f in down if isinstance(f, BotStartedSpeakingFrame | BotStoppedSpeakingFrame)]
    assert [type(f) for f in speaking] == [BotStartedSpeakingFrame, BotStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_bot_speaking_stops_when_the_avatar_reports_the_interrupt() -> None:
    daily = _FakeDaily()
    client = _client(daily)
    async with _output_transport(client) as transport:
        await transport.process_frame(_tts("c1", 1)[0], FrameDirection.DOWNSTREAM)
        await _speaking(client, True, ["c1"])

        await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        assert daily.sent[-1] == _INTERRUPT
        assert transport._bot_speaking is True
        await _speaking(client, False, ["c1"])
        assert transport._bot_speaking is False


@pytest.mark.asyncio
async def test_audio_after_tts_stopped_reopens_the_context_until_it_goes_silent() -> None:
    """Pipecat reuses a turn's context id after a long TTS pause, with no new stop frame."""
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts("c1", 1),
            TTSStoppedFrame(context_id="c1"),
            SleepFrame(END_OF_UTTERANCE_TIMEOUT + 0.15),
            *_tts("c1", 1),
            SleepFrame(0.1),
            *_tts("c1", 1),
        ],
    )

    audio = daily.audio()
    assert _sizes(audio) == [_FRAME_BYTES, 4800, 0]
    assert [m["end_sequence"] for m in audio] == [True, False, True]
    assert {m["context_id"] for m in audio} == {"c1"}


@pytest.mark.asyncio
async def test_avatar_starts_of_interrupted_contexts_are_ignored() -> None:
    """A start sent before the avatar got the interrupt doesn't restart speaking."""
    daily = _FakeDaily()
    client = _client(daily)
    async with _output_transport(client) as transport:
        await transport.process_frame(_tts("c1", 1)[0], FrameDirection.DOWNSTREAM)
        await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        await _speaking(client, True, ["c1"])
        assert transport._bot_speaking is False

        await _speaking(client, True, ["c1", "c2"])
        assert transport._bot_speaking is True
        await _speaking(client, False, [])
        assert transport._bot_speaking is False
        await _speaking(client, True)
        assert transport._bot_speaking is True


@pytest.mark.asyncio
async def test_every_context_sent_before_an_interrupt_stays_interrupted() -> None:
    daily = _FakeDaily()
    client = _client(daily)
    async with _output_transport(client) as transport:
        for ctx in ("c1", "c2"):
            await transport.process_frame(_tts(ctx, 1)[0], FrameDirection.DOWNSTREAM)
        await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await transport.process_frame(_tts("c3", 1)[0], FrameDirection.DOWNSTREAM)
        await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        for ctx in ("c1", "c2", "c3"):
            await transport.process_frame(_tts(ctx, 1)[0], FrameDirection.DOWNSTREAM)
            assert not transport._sent_tts_contexts
            await _speaking(client, True, [ctx])
            assert transport._bot_speaking is False


@pytest.mark.asyncio
async def test_none_context_audio_is_one_continuous_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            TTSStartedFrame(context_id=None),
            *_tts(None, 1),
            TTSStartedFrame(context_id=None),
            *_tts(None, 1),
            TTSStoppedFrame(context_id=None),
        ],
    )

    audio = daily.audio()
    assert _sizes(audio) == [4800, 0]
    assert [m["end_sequence"] for m in audio] == [False, True]


@pytest.mark.asyncio
async def test_none_context_audio_after_tts_stopped_starts_a_new_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts(None, 1),
            TTSStoppedFrame(context_id=None),
            SleepFrame(END_OF_UTTERANCE_TIMEOUT + 0.15),
            *_tts(None, 1),
            TTSStoppedFrame(context_id=None),
        ],
    )

    audio = daily.audio()
    assert _sizes(audio) == [_FRAME_BYTES, _FRAME_BYTES]
    assert [m["end_sequence"] for m in audio] == [True, True]


@pytest.mark.asyncio
async def test_none_context_audio_still_plays_after_an_interrupt() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts(None, 1),
            SleepFrame(0.05),
            InterruptionFrame(),
            SleepFrame(0.05),
            *_tts(None, 1),
            TTSStoppedFrame(context_id=None),
        ],
    )

    *_, interrupt, last = daily.sent
    assert interrupt == _INTERRUPT
    assert last["end_sequence"] is True
    assert _sizes([last]) == [_FRAME_BYTES]


@pytest.mark.asyncio
async def test_explicit_context_after_none_context_starts_a_new_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [*_tts(None, 1), *_tts("c1", 1), TTSStoppedFrame(context_id="c1")],
    )

    audio = daily.audio()
    assert _sizes(audio) == [_FRAME_BYTES, _FRAME_BYTES]
    assert [m["end_sequence"] for m in audio] == [True, True]


@pytest.mark.asyncio
async def test_late_audio_inside_the_grace_period_stays_in_the_utterance() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts("c1", 1),
            TTSStoppedFrame(context_id="c1"),
            *_tts("c1", 1),
        ],
    )

    audio = daily.audio()
    assert _sizes(audio) == [4800, 0]
    assert [m["end_sequence"] for m in audio] == [False, True]


@pytest.mark.asyncio
async def test_tts_stopped_waits_out_the_grace_period() -> None:
    daily = _FakeDaily()

    await _run(_client(daily), [*_tts("c1", 2), TTSStoppedFrame(context_id="c1")])

    assert [m["end_sequence"] for m in daily.audio()] == [False, True]
    gap = daily.sent_at[1] - daily.sent_at[0]
    assert END_OF_UTTERANCE_TIMEOUT - 0.05 < gap < END_OF_UTTERANCE_TIMEOUT + 0.15


@pytest.mark.asyncio
async def test_an_utterance_without_tts_stopped_ends_after_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A TTS service that fails mid-utterance may never send TTSStoppedFrame."""
    monkeypatch.setattr(anam_transport, "TTS_STOPPED_FALLBACK_TIMEOUT", 0.2)
    daily = _FakeDaily()

    await _run(_client(daily), _tts("c1", 3))

    audio = daily.audio()
    assert _sizes(audio) == [4800, _FRAME_BYTES]
    assert [m["end_sequence"] for m in audio] == [False, True]
    assert {m["context_id"] for m in audio} == {"c1"}
    gap = daily.sent_at[1] - daily.sent_at[0]
    assert 0.15 < gap < 0.35


@pytest.mark.asyncio
async def test_a_director_note_does_not_postpone_the_end_of_an_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(anam_transport, "TTS_STOPPED_FALLBACK_TIMEOUT", 0.4)
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [*_tts("c1", 1), SleepFrame(0.3), _sentence("c1", ["warm"])],
        params=_DIRECTOR_NOTES,
    )

    note, end = daily.sent
    assert note["event_type"] == "agent.director_note"
    assert end["end_sequence"] is True
    gap = daily.sent_at[1] - daily.sent_at[0]
    assert gap < 0.25


@pytest.mark.parametrize("end_frame", [EndFrame, CancelFrame])
@pytest.mark.asyncio
async def test_stopping_cancels_the_send_task_and_stops_the_client(
    end_frame: type[EndFrame | CancelFrame],
) -> None:
    daily = _FakeDaily(block_first_audio=True)
    client = _client(daily)

    await run_test(
        AnamOutputTransport(client=client, params=AnamParams()),
        frames_to_send=[
            *_tts("c1", 4),
            TTSStoppedFrame(context_id="c1"),
            SleepFrame(0.05),
            end_frame(),
        ],
        send_end_frame=False,
    )

    assert client.stop_called is True
    assert client._send_task is None


@pytest.mark.asyncio
async def test_client_stop_cancels_a_send_task_restarted_after_an_earlier_stop() -> None:
    client = _client(_FakeDaily())
    client._audio_out_sample_rate = 24000
    task_manager = MagicMock()
    task_manager.create_task.side_effect = lambda coro, _name: asyncio.create_task(coro)

    async def cancel_task(task: asyncio.Task) -> None:
        task.cancel()
        await asyncio.wait({task})

    task_manager.cancel_task.side_effect = cancel_task
    client._task_manager = task_manager
    await client.stop()
    # An interruption after a fatal error restarts the send task.
    await client.start_send_task()
    assert client._send_task is not None

    await client.stop()

    assert client._send_task is None


@pytest.mark.asyncio
async def test_audio_stays_queued_until_session_ready() -> None:
    daily = _FakeDaily()
    client = _client(daily, session_ready=False)

    async def release_when_queued() -> None:
        await _wait_until(
            lambda: client._audio_queue is not None and not client._audio_queue.empty()
        )
        assert daily.audio() == []
        await client._on_app_message({"event_type": "session.ready"}, _AVATAR_ID)

    await asyncio.gather(
        _run(client, [*_tts("c1", 3), TTSStoppedFrame(context_id="c1")]),
        release_when_queued(),
    )

    assert daily.audio()


@pytest.mark.asyncio
async def test_session_ready_is_ignored_unless_it_is_from_this_avatar() -> None:
    client = make_client()
    client._session_id = _SESSION_ID
    client._avatar_participant_id = _AVATAR_ID

    await client._on_app_message({"event_type": "session.ready"}, "someone-else")
    assert not client._session_ready_event.is_set()

    await client._on_app_message({"event_type": "session.ready"}, _AVATAR_ID)
    assert client._session_ready_event.is_set()


@pytest.mark.asyncio
async def test_user_audio_is_dropped_until_the_avatar_is_ready() -> None:
    client = _client(_FakeDaily(), session_ready=False)
    transport = AnamInputTransport(client=client, params=AnamParams())
    transport.push_audio_frame = AsyncMock()  # type: ignore[method-assign]
    audio = SimpleNamespace(audio_frames=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)

    await transport._on_participant_audio_data("user", audio, "microphone")  # type: ignore[arg-type]
    transport.push_audio_frame.assert_not_called()

    client._session_ready_event.set()
    await transport._on_participant_audio_data("user", audio, "microphone")  # type: ignore[arg-type]
    transport.push_audio_frame.assert_called_once()


@pytest.mark.asyncio
async def test_session_warning_from_the_avatar_is_logged() -> None:
    client = make_client()
    client._avatar_participant_id = _AVATAR_ID
    records: list[str] = []
    sink_id = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    try:
        warning = {"event_type": "session.warning", "message": "sample rate out of band"}
        await client._on_app_message(warning, "someone-else")
        assert records == []

        await client._on_app_message(warning, _AVATAR_ID)
    finally:
        logger.remove(sink_id)

    assert records == ["Anam session warning: sample rate out of band"]


@pytest.mark.asyncio
async def test_delivery_changes_are_sent_as_director_notes() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            TTSStartedFrame(context_id="c1"),
            *_tts("c1", 2),
            _sentence("c1", ["warm"]),
            *_tts("c1", 2),
            _sentence("c1", ["warm"]),
            *_tts("c1", 2),
            _sentence("c1", ["warm", "sad"]),
            *_tts("c1", 2),
            _sentence("c1", None),
            TTSStoppedFrame(context_id="c1"),
        ],
        params=_DIRECTOR_NOTES,
    )

    assert _director_notes(daily) == [
        {
            "event_type": "agent.director_note",
            "session_id": _SESSION_ID,
            "context_id": "c1",
            "at_seconds": at_seconds,
            "delivery": delivery,
        }
        for at_seconds, delivery in [(0.0, ["warm"]), (0.2, ["warm", "sad"])]
    ]
    assert sum(_sizes(daily.audio())) == 8 * _FRAME_BYTES


@pytest.mark.asyncio
async def test_text_without_a_delivery_sends_no_director_note() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [*_tts("c1", 2), _sentence("c1", None), TTSStoppedFrame(context_id="c1")],
        params=_DIRECTOR_NOTES,
    )

    assert _director_notes(daily) == []


@pytest.mark.asyncio
async def test_director_notes_are_off_by_default() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [*_tts("c1", 2), _sentence("c1", ["warm"]), TTSStoppedFrame(context_id="c1")],
    )

    assert _director_notes(daily) == []
    assert sum(_sizes(daily.audio())) == 2 * _FRAME_BYTES


@pytest.mark.asyncio
async def test_text_of_an_interrupted_context_sends_no_director_note() -> None:
    daily = _FakeDaily()

    await _run(
        _client(daily),
        [
            *_tts("c1", 2),
            SleepFrame(0.05),
            InterruptionFrame(),
            SleepFrame(0.05),
            _sentence("c1", ["warm"]),
            *_tts("c2", 2),
            _sentence("c2", ["sad"]),
            TTSStoppedFrame(context_id="c2"),
        ],
        params=_DIRECTOR_NOTES,
    )

    assert [(m["context_id"], m["at_seconds"], m["delivery"]) for m in _director_notes(daily)] == [
        ("c2", 0.0, ["sad"])
    ]


@pytest.mark.asyncio
async def test_hello_is_resent_until_the_avatar_says_session_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pipecat_anam.transport._HELLO_INTERVAL", 0.02)
    daily = _FakeDaily()
    client = _client(daily, session_ready=False)
    hello = {"event_type": "agent.hello", "session_id": _SESSION_ID}

    waiting = asyncio.create_task(client._wait_for_session_ready())
    await _wait_until(lambda: daily.sent.count(hello) >= 3)
    await client._on_app_message({"event_type": "session.ready"}, _AVATAR_ID)
    await asyncio.wait_for(waiting, 1)

    sent = len(daily.sent)
    await asyncio.sleep(0.1)
    assert len(daily.sent) == sent
    assert set(map(str, daily.sent)) == {str(hello)}


@pytest.mark.asyncio
async def test_hello_waits_for_the_avatar_and_only_goes_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The hello carries the session id, so it must never reach anyone but the avatar.
    monkeypatch.setattr("pipecat_anam.transport._HELLO_INTERVAL", 0.02)
    daily = _FakeDaily()  # Fails on any send not addressed to the avatar.
    client = make_client()
    client._daily_client = daily  # type: ignore[assignment]
    client._session_id = _SESSION_ID

    waiting = asyncio.create_task(client._wait_for_session_ready())
    await asyncio.sleep(0.1)
    assert daily.sent == []

    client.signal_avatar_connected(_AVATAR_ID)
    await _wait_until(lambda: bool(daily.sent))
    await client._on_app_message({"event_type": "session.ready"}, _AVATAR_ID)
    await asyncio.wait_for(waiting, 1)


@pytest.mark.asyncio
async def test_no_session_ready_fails_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pipecat_anam.transport._HELLO_INTERVAL", 0.02)
    monkeypatch.setattr("pipecat_anam.transport.SESSION_READY_TIMEOUT", 0.1)
    client = _client(_FakeDaily(), session_ready=False)

    with pytest.raises(TimeoutError, match="did not send session.ready"):
        await client._wait_for_session_ready()


@pytest.mark.asyncio
async def test_stop_ends_the_hello_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pipecat_anam.transport._HELLO_INTERVAL", 0.02)
    daily = _FakeDaily()
    client = _client(daily, session_ready=False)

    waiting = asyncio.create_task(client._wait_for_session_ready())
    await _wait_until(lambda: bool(daily.sent))
    await client.stop()
    await asyncio.wait_for(waiting, 1)
