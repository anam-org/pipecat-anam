#
# Copyright (c) 2024-2026, Daily
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Anam transport for Pipecat with direct egress into a customer-supplied Daily room.

:class:`AnamTransport` joins a Daily room as the Pipecat bot, tells Anam to publish an avatar
into the same room, and sends TTS + interrupts to the avatar as Daily app messages.

The caller brings the Daily room URL and meeting tokens; the transport does not mint either.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import replace
from functools import partial
from typing import Any, Literal

from anam import (
    AnamClient,
    ClientOptions,
    EgressDailyOptions,
    EgressOptions,
    PersonaConfig,
    SessionOptions,
)
from daily.daily import AudioData
from loguru import logger
from pipecat.frames.frames import (
    BotConnectedFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import (
    CallClientError,
    DailyCallbacks,
    DailyOutputTransportMessageUrgentFrame,
    DailyParams,
    DailyTransportClient,
)
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.deprecation import warn_deprecated

from pipecat_anam.director_notes import DeliveryCueTimer, DirectorNote

# Default display name the Anam avatar joins Daily with.
ANAM_AVATAR_USER_NAME = "anam-avatar"

# Default Pipecat bot display name in the Daily room.
PIPECAT_BOT_NAME = "Pipecat"

# Opt-in subscription policy: don't subscribe to any remote tracks by default.
# capture_participant_audio() then explicitly subscribes to end-user mics only.
_OPT_IN_SUBSCRIPTION_PROFILE = {
    "base": {
        "media": {
            "camera": "unsubscribed",
            "screenVideo": "unsubscribed",
            "microphone": "unsubscribed",
        }
    }
}

# Daily app-message event types exchanged with the avatar.
_AGENT_AUDIO = "agent.audio"
_AGENT_DIRECTOR_NOTE = "agent.director_note"
_AGENT_HELLO = "agent.hello"
_AGENT_INTERRUPT = "agent.interrupt"
_BOT_STARTED_SPEAKING = "system.BotStartedSpeaking"
_BOT_STOPPED_SPEAKING = "system.BotStoppedSpeaking"
_SESSION_READY = "session.ready"
_SESSION_WARNING = "session.warning"

# Silence after TTSStoppedFrame before we send `end_sequence`: TTSStoppedFrame can arrive
# before the final audio chunks. Also ends a context whose audio resumed after it ended.
END_OF_UTTERANCE_TIMEOUT = 0.35  # seconds

# Silence that ends an utterance whose TTSStoppedFrame never arrives.
TTS_STOPPED_FALLBACK_TIMEOUT = 3.0  # seconds

# Hard ceiling for detecting the avatar joined the Daily room.
AVATAR_CONNECT_TIMEOUT = 30.0  # seconds

# Hard ceiling for the avatar to answer ``agent.hello`` with ``session.ready``.
SESSION_READY_TIMEOUT = 30.0  # seconds

# How often ``agent.hello`` is sent until the avatar answers.
_HELLO_INTERVAL = 1.0  # seconds

# How many TTS context ids are remembered per set.
_MAX_TRACKED_TTS_CONTEXTS = 32

_NO_TTS_CONTEXT = "_no_context"


def _normalize_tts_context_id(context_id: str | None) -> str:
    """Map ``None`` context_ids (TTS services that don't emit one) to a sentinel."""
    return context_id if context_id is not None else _NO_TTS_CONTEXT


def _remember(contexts: dict[str, None], context_id: str) -> None:
    """Add a context id to an insertion-ordered set, dropping the oldest past the cap.

    ``_no_context`` is never added: it can't be told apart from the next utterance.
    """
    if context_id == _NO_TTS_CONTEXT:
        return
    contexts.pop(context_id, None)
    contexts[context_id] = None
    while len(contexts) > _MAX_TRACKED_TTS_CONTEXTS:
        del contexts[next(iter(contexts))]


def _token_user_id(token: str | None) -> str | None:
    """Return the ``user_id`` (``ud``) claim of a Daily meeting token, or ``None``.

    The signature is not checked here; Daily checks it when the avatar joins.
    """
    if not token:
        return None
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return None
    user_id = claims.get("ud") if isinstance(claims, dict) else None
    return user_id if isinstance(user_id, str) and user_id else None


class AnamParams(DailyParams):
    """Configuration parameters for the Anam transport.

    Remote microphones are never subscribed by default. User mics are
    subscribed only when audio capture starts for the input track.
    """

    audio_in_enabled: bool = True
    # Per-participant renderers are required for selective user-mic capture.
    audio_in_user_tracks: bool = True
    # Disables BaseOutputTransport as we send TTS to the avatar as Daily app messages.
    audio_out_enabled: bool = False
    # Anam publishes the avatar's A/V; Pipecat must not compete on those tracks.
    microphone_out_enabled: bool = False
    camera_out_enabled: bool = False
    # Send the delivery of the bot's words (Pipecat expressive tags) as director notes.
    director_note_cues_enabled: bool = False


_DEFAULT_ANAM_PARAMS = AnamParams()


class AnamTransportClient:
    """Owns one Daily room participant + one Anam session.

    - :meth:`setup` wires up the Daily client.
    - :meth:`start` starts the Anam session, joins the Daily room in parallel, then waits for
      the avatar.
    - :meth:`stop` stops the Anam session and leaves Daily.
    """

    def __init__(
        self,
        *,
        bot_name: str,
        daily_room_url: str,
        daily_bot_token: str | None,
        daily_avatar_token: str | None,
        daily_avatar_user_name: str | None,
        api_key: str,
        persona_config: PersonaConfig,
        api_base_url: str,
        api_version: str,
        video_width: int | None,
        video_height: int | None,
        show_ai_avatar_disclosure: bool | None,
        region: str | None,
        region_policy: Literal["preferred", "strict"] | None,
        params: AnamParams,
        on_connected: Callable[[Mapping[str, Any]], Awaitable[None]],
        on_participant_connected: Callable[[Mapping[str, Any]], Awaitable[None]],
        on_participant_disconnected: Callable[[Mapping[str, Any], str], Awaitable[None]],
        on_error: Callable[[str], Awaitable[None]],
    ) -> None:
        self._bot_name = bot_name
        self._daily_room_url = daily_room_url
        self._daily_bot_token = daily_bot_token
        self._daily_avatar_token = daily_avatar_token
        self._daily_avatar_user_name = daily_avatar_user_name or ANAM_AVATAR_USER_NAME
        self._api_key = api_key
        self._persona_config = persona_config
        self._api_base_url = api_base_url
        self._api_version = api_version
        self._video_width = video_width
        self._video_height = video_height
        self._show_ai_avatar_disclosure = show_ai_avatar_disclosure
        self._region = region
        self._region_policy = region_policy
        self._params = params
        self._on_connected = on_connected
        self._on_participant_connected = on_participant_connected
        self._on_participant_disconnected = on_participant_disconnected
        self._on_error = on_error
        # Set by the output transport. Receives started/stopped and the TTS context ids of
        # the speech (empty when the avatar sends none).
        self.on_bot_speaking: Callable[[bool, list[str]], Awaitable[None]] | None = None
        # Set by the output transport. Receives the error of a failed send to the avatar.
        self.on_send_error: Callable[[str], Awaitable[None]] | None = None

        self._daily_client: DailyTransportClient | None = None
        self._task_manager: BaseTaskManager | None = None
        self._audio_out_sample_rate: int | None = None
        self._anam_client: AnamClient | None = None
        self._session_id: str | None = None
        # The start_session request. stop() waits for it, so a session it creates is stopped.
        self._start_session_task: asyncio.Task[None] | None = None
        # Set when the avatar participant joins Daily (name match).
        self._avatar_connected_event = asyncio.Event()
        # Set when the avatar says the session can take TTS. Audio stays queued until then.
        self._session_ready_event = asyncio.Event()
        self._avatar_participant_id: str | None = None
        # Distinguishes intentional shutdown from an unexpected disconnect.
        self._stop_called: bool = False
        self._stop_task: asyncio.Task[None] | None = None
        # Set in :meth:`_on_joined` when Daily reports a successful bot join.
        self._bot_joined_daily: bool = False

        self._audio_queue: (
            asyncio.Queue[TTSAudioRawFrame | TTSStoppedFrame | DirectorNote] | None
        ) = None
        self._send_task: asyncio.Task | None = None
        # Set after a failed send to the avatar, so only the first failure in a row is logged.
        self._avatar_send_failed = False

    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Wire up the Daily client."""
        self._task_manager = setup.task_manager
        self._audio_out_sample_rate = setup.audio_out_sample_rate
        if self._daily_client is not None:
            return
        logger.debug("AnamTransportClient: setting up Daily client")
        daily_callbacks = DailyCallbacks(
            on_active_speaker_changed=partial(
                self._on_handle_callback, "on_active_speaker_changed"
            ),
            on_joined=self._on_joined,
            on_left=self._on_left,
            on_before_leave=partial(self._on_handle_callback, "on_before_leave"),
            on_error=self._on_daily_error,
            on_app_message=self._on_app_message,
            on_call_state_updated=partial(self._on_handle_callback, "on_call_state_updated"),
            on_client_connected=partial(self._on_handle_callback, "on_client_connected"),
            on_client_disconnected=partial(self._on_handle_callback, "on_client_disconnected"),
            on_dialin_connected=partial(self._on_handle_callback, "on_dialin_connected"),
            on_dialin_ready=partial(self._on_handle_callback, "on_dialin_ready"),
            on_dialin_stopped=partial(self._on_handle_callback, "on_dialin_stopped"),
            on_dialin_error=partial(self._on_handle_callback, "on_dialin_error"),
            on_dialin_warning=partial(self._on_handle_callback, "on_dialin_warning"),
            on_dialout_answered=partial(self._on_handle_callback, "on_dialout_answered"),
            on_dialout_connected=partial(self._on_handle_callback, "on_dialout_connected"),
            on_dialout_stopped=partial(self._on_handle_callback, "on_dialout_stopped"),
            on_dialout_error=partial(self._on_handle_callback, "on_dialout_error"),
            on_dialout_warning=partial(self._on_handle_callback, "on_dialout_warning"),
            on_dtmf_event=partial(self._on_handle_callback, "on_dtmf_event"),
            on_network_connection_status_updated=partial(
                self._on_handle_callback, "on_network_connection_status_updated"
            ),
            on_participant_joined=self._on_participant_connected,
            on_participant_left=self._on_participant_disconnected,
            on_participant_updated=partial(self._on_handle_callback, "on_participant_updated"),
            on_transcription_message=partial(self._on_handle_callback, "on_transcription_message"),
            on_recording_started=partial(self._on_handle_callback, "on_recording_started"),
            on_recording_stopped=partial(self._on_handle_callback, "on_recording_stopped"),
            on_recording_error=partial(self._on_handle_callback, "on_recording_error"),
            on_transcription_stopped=partial(self._on_handle_callback, "on_transcription_stopped"),
            on_transcription_error=partial(self._on_handle_callback, "on_transcription_error"),
        )
        self._daily_client = DailyTransportClient(
            self._daily_room_url,
            self._daily_bot_token,
            self._bot_name,
            self._params,
            daily_callbacks,
            "AnamPipecat",
        )
        await self._daily_client.setup(setup)

    async def cleanup(self) -> None:
        """Tear down the Anam session lifecycle and the Daily client. Idempotent."""
        await self.stop()
        if self._daily_client is not None:
            try:
                await self._daily_client.cleanup()
            except Exception as exc:
                logger.error(f"AnamTransportClient: error during Daily cleanup: {exc}")

    async def start(self, frame: StartFrame) -> None:
        """Start the Anam session, join Daily in parallel, then wait for the avatar."""
        if self._daily_client is None:
            raise RuntimeError("AnamTransportClient not initialized. Call setup() first.")
        # stop() may have run first. A later start() must not create a session that
        # the early return in stop() would then leave running.
        if self._stop_called:
            logger.debug("AnamTransportClient: start() ignored because stop() was already called")
            return
        logger.debug("AnamTransportClient: Starting Anam session")
        anam_task = self._start_session_task = asyncio.create_task(self._anam_connect())
        daily_task = asyncio.create_task(self._daily_start_join())
        try:
            try:
                # The request is shielded: the server may already have created the session,
                # and stop() needs its id from the response to stop it.
                await asyncio.gather(asyncio.shield(anam_task), daily_task)
            except BaseException:
                daily_task.cancel()
                await asyncio.wait({anam_task, daily_task})
                raise
            try:
                await asyncio.wait_for(
                    self._avatar_connected_event.wait(),
                    timeout=AVATAR_CONNECT_TIMEOUT,
                )
            except TimeoutError as exc:
                raise TimeoutError(
                    f"AnamTransport: avatar did not join Daily within {AVATAR_CONNECT_TIMEOUT:.0f}s"
                ) from exc
            await self._wait_for_session_ready()
        except Exception as exc:
            await self.stop()
            await self._on_error(f"AnamTransport failed to start: {exc}")
            return
        except BaseException:
            # CancelledError is not an Exception. Pipecat's cancel path calls stop();
            # a bare cancel of this task does not, so stop on a task that outlives us.
            self._spawn(self.stop(), "stop")
            raise

    async def _wait_for_session_ready(self) -> None:
        """Send ``agent.hello`` until the avatar answers with ``session.ready``.

        The avatar answers every hello, so a lost message is covered by the next one.
        Returns early when :meth:`stop` is called.
        """
        try:
            async with asyncio.timeout(SESSION_READY_TIMEOUT):
                while not self._session_ready_event.is_set() and not self._stop_called:
                    await self._send_hello()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._session_ready_event.wait(), _HELLO_INTERVAL)
        except TimeoutError as exc:
            raise TimeoutError(
                "AnamTransport: avatar did not send session.ready within "
                f"{SESSION_READY_TIMEOUT:.0f}s"
            ) from exc

    async def _send_hello(self) -> None:
        if self._avatar_participant_id is None or self._session_id is None:
            return
        await self._send_to_avatar({"event_type": _AGENT_HELLO, "session_id": self._session_id})

    async def _anam_connect(self) -> None:
        """Start the Anam session. The avatar then joins the Daily room on its own."""
        self._anam_client = AnamClient(
            api_key=self._api_key,
            persona_config=self._persona_config,
            options=ClientOptions(
                api_base_url=self._api_base_url,
                api_version=self._api_version,
                client_label="Pipecat:AnamTransport",
            ),
        )
        # Session replay is not supported for AnamTransport avatars.
        session_options_kwargs: dict[str, Any] = {
            "enable_session_replay": False,
            "egress": EgressOptions(
                mode="daily",
                daily=EgressDailyOptions(
                    room_url=self._daily_room_url,
                    token=self._daily_avatar_token,
                    user_name=self._daily_avatar_user_name,
                    protocol="daily_app_message",
                ),
            ),
        }
        if self._video_width is not None and self._video_height is not None:
            session_options_kwargs["video_width"] = self._video_width
            session_options_kwargs["video_height"] = self._video_height

        if self._show_ai_avatar_disclosure is not None:
            session_options_kwargs["show_ai_avatar_disclosure"] = self._show_ai_avatar_disclosure

        if self._region is not None:
            session_options_kwargs["region"] = self._region
        if self._region_policy is not None:
            session_options_kwargs["region_policy"] = self._region_policy
        session_options = SessionOptions(**session_options_kwargs)
        session_info = await self._anam_client.start_session(session_options)
        self._session_id = session_info.session_id
        logger.info(f"AnamTransportClient: Anam session {self._session_id} started")
        self._log_served_region(session_info.region)

    def _log_served_region(self, served_region: str | None) -> None:
        """Log which region served the session, warning loudly on a cross-region fallback."""
        if served_region is None:
            return
        if self._region is not None and served_region != self._region:
            logger.warning(
                f"Anam session requested region {self._region!r} but was served by "
                f"{served_region!r}. Pass region_policy='strict' to fail the connection "
                "instead of falling back to another region."
            )
        else:
            logger.debug(f"Anam session served by region {served_region}")

    async def _daily_start_join(self) -> None:
        """Join the Daily room. (Pipecat 1.8.0+ initializes DailyTransportClient in setup())"""
        if self._daily_client is None:
            raise RuntimeError("AnamTransportClient not initialized. Call setup() first.")
        await self._daily_client.join()
        # DailyTransportClient.join() invokes on_joined before returning on success.
        # We need a hard raise to prevent returning "successful" while the bot is not in the room.
        if not self._bot_joined_daily:
            raise RuntimeError(f"Failed to join Daily room {self._daily_room_url}")
        await self.update_subscriptions(profile_settings=_OPT_IN_SUBSCRIPTION_PROFILE)

    @property
    def stop_called(self) -> bool:
        """Whether :meth:`stop` has been entered."""
        return self._stop_called

    @property
    def session_ready(self) -> bool:
        """Whether the avatar has sent ``session.ready``."""
        return self._session_ready_event.is_set()

    @property
    def avatar_participant_id(self) -> str | None:
        """Daily participant id of the avatar, pinned by :meth:`signal_avatar_connected`."""
        return self._avatar_participant_id

    async def stop(self) -> None:
        """Stop sending audio, stop the Anam session and leave Daily. Idempotent."""
        # Created before the first await, so a cancelled caller cannot skip the shutdown.
        if self._stop_task is None:
            self._stop_called = True
            self._avatar_connected_event.clear()
            self._stop_task = asyncio.create_task(self._shutdown())
        # On every call: an interruption after a fatal error restarts the send task.
        await self.cancel_send_task()
        # Every caller waits for the same shutdown. The shield keeps a cancelled caller,
        # such as the input transport during pipeline cleanup, from aborting it.
        await asyncio.shield(self._stop_task)

    async def _shutdown(self) -> None:
        if self._start_session_task is not None:
            # A start_session still in flight returns the id of the session to stop.
            await asyncio.wait({self._start_session_task})
        if self._anam_client is not None and self._session_id is not None:
            try:
                await self._anam_client.stop_session(self._session_id)
            except Exception as exc:
                logger.error(f"AnamTransportClient: error stopping Anam session: {exc}")
        if self._daily_client is not None:
            try:
                await self._daily_client.leave()
            except Exception as exc:
                logger.error(f"AnamTransportClient: error leaving Daily: {exc}")
        self._session_id = None
        self._bot_joined_daily = False

    async def _on_joined(self, data: Mapping[str, Any]) -> None:
        self._bot_joined_daily = True
        await self._on_connected(data)

    async def _on_left(self) -> None:
        # Pipecat only invokes on_left from leave(); we call leave() from stop()
        # after setting _stop_called. Unexpected room loss is reported via Daily on_error.
        logger.debug("AnamTransportClient: Daily client left the room")

    async def _on_daily_error(self, error: str) -> None:
        # Daily can call this while it holds its room lock, and the fatal error
        # path calls leave(), which needs that lock. Report from a separate task.
        self._spawn(self._report_daily_error(error), "report_daily_error")

    async def _report_daily_error(self, error: str) -> None:
        # Checked here, not when Daily reports it: stop() may begin in between.
        if self._stop_called:
            logger.debug(f"AnamTransportClient: Daily error while stopping: {error}")
            return
        await self._on_error(error)

    def _spawn(self, coro: Coroutine[Any, Any, None], name: str) -> asyncio.Task[None]:
        # Pipecat's task manager keeps a reference to the task and logs its exceptions.
        assert self._task_manager is not None
        return self._task_manager.create_task(coro, f"AnamTransportClient::{name}")

    async def _on_handle_callback(self, event_name: str, *args: Any, **kwargs: Any) -> None:
        logger.trace(
            f"AnamTransportClient[Daily callback] {event_name} args={args} kwargs={kwargs}"
        )

    def signal_avatar_connected(self, participant_id: str) -> bool:
        """Pin the avatar participant and unblock :meth:`start`. False if another is pinned."""
        if self._avatar_participant_id not in (None, participant_id):
            return False
        self._avatar_participant_id = participant_id
        self._avatar_connected_event.set()
        return True

    # --- Avatar app messages ----------------------------------------------------------

    async def _on_app_message(self, message: Any, sender: str) -> None:
        if sender != self._avatar_participant_id or not isinstance(message, dict):
            return
        event_type = message.get("event_type")
        if event_type == _SESSION_READY:
            if not self._session_ready_event.is_set():
                logger.info(f"Anam session ready (session_id={self._session_id})")
            self._session_ready_event.set()
            return
        if event_type == _SESSION_WARNING:
            logger.warning(f"Anam session warning: {message.get('message')}")
            return
        if event_type not in (_BOT_STARTED_SPEAKING, _BOT_STOPPED_SPEAKING):
            return
        context_ids = message.get("context_ids")
        if not isinstance(context_ids, list):
            context_ids = []
        context_ids = [c for c in context_ids if isinstance(c, str)]
        if self.on_bot_speaking is not None:
            await self.on_bot_speaking(event_type == _BOT_STARTED_SPEAKING, context_ids)

    async def send_interrupt_message(self) -> None:
        """Tell the avatar to stop speaking."""
        if self._avatar_participant_id is None:
            return
        await self._send_to_avatar({"event_type": _AGENT_INTERRUPT})

    async def encode_audio_and_send(
        self,
        audio: bytes,
        end_sequence: bool,
        sample_rate: int,
        context_id: str | None = None,
    ) -> None:
        """Base64-encode audio bytes and send them to the avatar as ``agent.audio``.

        Args:
            audio: Raw 16-bit mono PCM.
            end_sequence: True on the last message of the utterance.
            sample_rate: Sample rate of the PCM in ``audio``.
            context_id: The TTS context id of the utterance. Left out when the TTS service
                sets none.
        """
        if self._avatar_participant_id is None or self._session_id is None:
            return
        message: dict[str, Any] = {
            "event_type": _AGENT_AUDIO,
            "session_id": self._session_id,
            "audio": base64.b64encode(audio).decode("utf-8"),
            "sample_rate": sample_rate,
            "end_sequence": end_sequence,
        }
        if context_id is not None:
            message["context_id"] = context_id
        await self._send_to_avatar(message)

    async def send_director_note(self, note: DirectorNote) -> None:
        """Send a delivery change to the avatar as ``agent.director_note``."""
        if self._avatar_participant_id is None or self._session_id is None:
            return
        logger.debug(f"Anam director note: {note}")
        await self._send_to_avatar(
            {
                "event_type": _AGENT_DIRECTOR_NOTE,
                "session_id": self._session_id,
                "context_id": note.context_id,
                "at_seconds": note.at_seconds,
                "delivery": note.delivery,
            }
        )

    async def _send_to_avatar(self, message: dict[str, Any]) -> None:
        """Send an app message to the avatar. Reports the first failure in a row."""
        assert self._avatar_participant_id is not None
        error = await self.send_message(
            DailyOutputTransportMessageUrgentFrame(
                message=message, participant_id=self._avatar_participant_id
            )
        )
        if not error:
            self._avatar_send_failed = False
        elif not self._avatar_send_failed:
            self._avatar_send_failed = True
            error_msg = f"AnamTransport: failed to send {message['event_type']}: {error}"
            if self.on_send_error is not None:
                await self.on_send_error(error_msg)
            else:
                logger.error(error_msg)

    async def start_send_task(self) -> None:
        """Start the audio accumulation and send task."""
        if not self._task_manager:
            return
        if not self._send_task:
            self._audio_queue = asyncio.Queue()
            self._send_task = self._task_manager.create_task(
                self._send_task_handler(), "AnamTransportClient::send_task"
            )

    async def cancel_send_task(self) -> None:
        """Cancel the send task and discard any buffered audio."""
        if self._send_task and self._task_manager:
            await self._task_manager.cancel_task(self._send_task)
            self._send_task = None
            self._audio_queue = None

    async def queue_tts_frame(
        self, frame: TTSAudioRawFrame | TTSStoppedFrame | DirectorNote
    ) -> None:
        """Add an audio frame, end-of-utterance signal or director note to the send queue.

        Dropped when the send task is not running.
        """
        if self._audio_queue is not None:
            await self._audio_queue.put(frame)

    async def _send_task_handler(self) -> None:
        """Accumulate audio into 100 ms segments and send them to the avatar as app messages.

        Audio stays on this queue until the avatar has joined and sent ``session.ready``.
        Each message carries the TTS context id of the audio in the buffer.
        Audio of another context, or silence, ends the utterance with ``end_sequence``.
        Director notes are sent in queue order, without waiting for the buffered audio: the
        avatar holds a note until the audio of its context arrives.
        """
        # start_send_task() creates the queue before launching this task.
        assert self._audio_queue is not None
        assert self._audio_out_sample_rate is not None
        await self._avatar_connected_event.wait()
        await self._session_ready_event.wait()
        sample_rate = self._audio_out_sample_rate
        audio_chunk_bytes = sample_rate * 2 // 10  # 100 ms, 16-bit mono
        audio_buffer = bytearray()
        # The open utterance's context id, as sent and normalized. None when none is open.
        context_id: str | None = None
        open_context: str | None = None
        # Its TTSStoppedFrame arrived, or its context had ended before.
        ending = False
        ended_contexts: dict[str, None] = {}
        # Loop time at which the open utterance ends. Only its audio and stop move it.
        deadline: float | None = None
        loop = asyncio.get_running_loop()
        while True:
            try:
                async with asyncio.timeout_at(deadline):
                    frame = await self._audio_queue.get()
            except TimeoutError:
                assert open_context is not None
                await self.encode_audio_and_send(bytes(audio_buffer), True, sample_rate, context_id)
                audio_buffer.clear()
                _remember(ended_contexts, open_context)
                open_context = None
                deadline = None
                continue
            if isinstance(frame, DirectorNote):
                await self.send_director_note(frame)
            elif isinstance(frame, TTSStoppedFrame):
                if _normalize_tts_context_id(frame.context_id) == open_context:
                    ending = True
                    deadline = loop.time() + END_OF_UTTERANCE_TIMEOUT
            else:
                ctx = _normalize_tts_context_id(frame.context_id)
                if ctx != open_context:
                    if open_context is not None:
                        # Audio of another context ends the open utterance now.
                        await self.encode_audio_and_send(
                            bytes(audio_buffer), True, sample_rate, context_id
                        )
                        audio_buffer.clear()
                        _remember(ended_contexts, open_context)
                    context_id = frame.context_id
                    open_context = ctx
                    # No TTSStoppedFrame follows audio of a context that already ended.
                    ending = ctx in ended_contexts
                audio_buffer.extend(frame.audio)
                silence = END_OF_UTTERANCE_TIMEOUT if ending else TTS_STOPPED_FALLBACK_TIMEOUT
                deadline = loop.time() + silence
                while len(audio_buffer) >= audio_chunk_bytes:
                    chunk = bytes(audio_buffer[:audio_chunk_bytes])
                    del audio_buffer[:audio_chunk_bytes]
                    await self.encode_audio_and_send(chunk, False, sample_rate, context_id)
            self._audio_queue.task_done()

    # --- Daily-side helpers exposed to input/output transports ----------------------

    async def capture_participant_audio(
        self,
        participant_id: str,
        callback: Callable[[str, AudioData, str], Awaitable[None]],
        audio_source: str = "microphone",
        sample_rate: int | None = None,
        callback_interval_ms: int = 20,
    ) -> None:
        if self._daily_client is None:
            raise RuntimeError("capture_participant_audio called before setup() completed.")
        await self._daily_client.capture_participant_audio(
            participant_id,
            callback,
            audio_source,
            sample_rate or self._daily_client.in_sample_rate,
            callback_interval_ms,
        )

    async def update_subscriptions(
        self,
        participant_settings: Mapping[str, Any] | None = None,
        profile_settings: Mapping[str, Any] | None = None,
    ) -> None:
        if self._daily_client is None:
            raise RuntimeError("update_subscriptions called before setup() completed.")
        await self._daily_client.update_subscriptions(
            participant_settings=participant_settings,
            profile_settings=profile_settings,
        )

    async def send_message(
        self,
        frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame,
    ) -> CallClientError | None:
        if self._daily_client is None:
            raise RuntimeError("send_message called before setup() completed.")
        return await self._daily_client.send_message(frame)

    @property
    def in_sample_rate(self) -> int:
        if self._daily_client is None:
            raise RuntimeError("AnamTransportClient not initialized. Call setup() first.")
        return self._daily_client.in_sample_rate

    @property
    def out_sample_rate(self) -> int:
        if self._daily_client is None:
            raise RuntimeError("AnamTransportClient not initialized. Call setup() first.")
        return self._daily_client.out_sample_rate


class AnamInputTransport(BaseInputTransport):
    """Receives end-user microphone from the Daily room and pushes ``InputAudioRawFrame``."""

    def __init__(
        self,
        client: AnamTransportClient,
        params: TransportParams,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, **kwargs)
        self._client = client
        self._initialized = False

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        await self._client.setup(setup)

    async def cleanup(self) -> None:
        await super().cleanup()
        await self._client.cleanup()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._initialized:
            return
        self._initialized = True
        # setup BaseInputTransport._audio_in_queue before audio callbacks can fire.
        await self.set_transport_ready(frame)
        await self._client.start(frame)

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        await self._client.stop()

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        await self._client.stop()

    async def start_capturing_audio(self, participant: Mapping[str, Any]) -> None:
        if not self._params.audio_in_enabled:
            return
        participant_id = participant["id"]
        logger.debug(f"AnamInputTransport: capturing audio for participant {participant_id}")
        await self._client.capture_participant_audio(
            participant_id=participant_id,
            callback=self._on_participant_audio_data,
            sample_rate=self._client.in_sample_rate,
        )

    async def _on_participant_audio_data(
        self, participant_id: str, audio: AudioData, audio_source: str
    ) -> None:
        # Gate the user's audio until the avatar is ready, so the bot does not accumulate
        # a stale conversation history.
        if not self._client.session_ready:
            return
        frame = InputAudioRawFrame(
            audio=audio.audio_frames,
            sample_rate=audio.sample_rate,
            num_channels=audio.num_channels,
        )
        frame.transport_source = audio_source
        await self.push_audio_frame(frame)


class AnamOutputTransport(BaseOutputTransport):
    """Routes outbound TTS audio + interrupts to the avatar as Daily app messages.

    We bypass ``BaseOutputTransport``'s audio path: TTS audio is queued for the client's send
    task, which pushes it onto the Daily app-message channel.

    The send task also gets each ``TTSStoppedFrame`` and decides when an utterance ends.

    TTS audio is sent at the pipeline's ``audio_out_sample_rate``, as on the Anam SDK path.

    Interrupts: cancels the send task (dropping queued audio), sends ``agent.interrupt``,
    restarts the send task and drops late chunks of every context sent before it.

    ``BotStartedSpeakingFrame`` and ``BotStoppedSpeakingFrame`` are aligned with the avatar's
    speech.

    Director notes: with ``AnamParams.director_note_cues_enabled``, each change of
    ``TTSTextFrame.delivery`` is sent as ``agent.director_note``.
    """

    def __init__(
        self,
        client: AnamTransportClient,
        params: TransportParams,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, **kwargs)
        self._client = client
        self._initialized = False
        # Insertion-ordered sets of context ids, capped at _MAX_TRACKED_TTS_CONTEXTS.
        self._sent_tts_contexts: dict[str, None] = {}
        self._interrupted_tts_contexts: dict[str, None] = {}
        self._delivery_cues = (
            DeliveryCueTimer() if getattr(params, "director_note_cues_enabled", False) else None
        )
        # We emit Bot{Started,Stopped}SpeakingFrame manually because we
        # bypassed BaseOutputTransport's audio path (audio_out_enabled=False).
        self._bot_speaking: bool = False
        client.on_bot_speaking = self._on_avatar_speaking
        client.on_send_error = self.push_error

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        await self._client.setup(setup)

    async def cleanup(self) -> None:
        await super().cleanup()
        await self._client.cleanup()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._initialized:
            return
        self._initialized = True
        await self._client.start_send_task()
        await self.set_transport_ready(frame)

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        await self._client.stop()

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        await self._client.stop()

    async def send_message(
        self,
        frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame,
    ) -> None:
        error = await self._client.send_message(frame)
        if error:
            await self.push_error(f"Unable to send message: {error}")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # TTSAudioRawFrame is swallowed to prevent BaseOutputTransport from sending it outbound.
        # Lifecycle frames still flow through super() so downstream aggregators / metrics see them.
        if isinstance(frame, TTSAudioRawFrame):
            await self._on_tts_audio(frame)
            return
        if isinstance(frame, TTSStoppedFrame):
            await self._on_tts_stopped(frame)
        elif isinstance(frame, TTSTextFrame):
            await self._on_tts_text(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._on_interruption()

        await super().process_frame(frame, direction)

    # --- TTS state machine ------------------------------------------------------

    async def _on_tts_audio(self, frame: TTSAudioRawFrame) -> None:
        if self._is_interrupted(frame.context_id):
            return
        if not frame.audio:
            return
        _remember(self._sent_tts_contexts, _normalize_tts_context_id(frame.context_id))
        await self._client.queue_tts_frame(frame)
        if self._delivery_cues is not None:
            self._delivery_cues.on_audio(frame)

    async def _on_tts_text(self, frame: TTSTextFrame) -> None:
        if self._delivery_cues is None or self._is_interrupted(frame.context_id):
            return
        note = self._delivery_cues.on_text(frame)
        if note is not None:
            await self._client.queue_tts_frame(note)

    async def _on_tts_stopped(self, frame: TTSStoppedFrame) -> None:
        if not self._is_interrupted(frame.context_id):
            await self._client.queue_tts_frame(frame)

    async def _on_interruption(self) -> None:
        # Every context sent so far may still be playing or queued on the avatar.
        # ``_remember`` skips ``_no_context``: marking it would mute that service for good.
        for ctx in self._sent_tts_contexts:
            _remember(self._interrupted_tts_contexts, ctx)
        self._sent_tts_contexts.clear()
        if self._delivery_cues is not None:
            self._delivery_cues.on_interruption()
        await self._client.cancel_send_task()
        await self._client.send_interrupt_message()
        await self._client.start_send_task()

    def _is_interrupted(self, context_id: str | None) -> bool:
        return _normalize_tts_context_id(context_id) in self._interrupted_tts_contexts

    async def _on_avatar_speaking(self, speaking: bool, context_ids: list[str]) -> None:
        # A start sent before the avatar received the interrupt is stale. Stops always apply.
        if (
            speaking
            and context_ids
            and all(c in self._interrupted_tts_contexts for c in context_ids)
        ):
            logger.debug(f"Ignoring avatar start for interrupted {context_ids}")
            return
        await self._set_bot_speaking(speaking)

    async def _set_bot_speaking(self, speaking: bool) -> None:
        if speaking == self._bot_speaking:
            return
        self._bot_speaking = speaking
        await self.broadcast_frame(BotStartedSpeakingFrame if speaking else BotStoppedSpeakingFrame)


class AnamTransport(BaseTransport):
    """Pipecat transport that owns one Daily room and one Anam avatar session.

    Drop-in replacement for ``DailyTransport`` that has Anam publish the avatar
    directly into the Daily room.

    Event handlers:

    - ``on_connected(transport, data)`` — Pipecat bot joined the Daily room.
    - ``on_client_connected(transport, participant)`` / ``on_client_disconnected(...)`` —
      a non-Anam participant joined / left.
    - ``on_avatar_connected(transport, participant)`` / ``on_avatar_disconnected(transport, participant, reason)`` —
      the Anam egress participant joined / left (like LemonSlice's avatar events).
      On an unexpected avatar leave the transport closes the Anam session and leaves
      Daily, then raises ``on_error``; it does not cancel the worker.
    - ``on_error(transport, error)`` — unrecoverable transport error. The
      transport first closes the Anam session and leaves the Daily room, then
      pushes an ``ErrorFrame`` that marks it unusable; the
      ``PipelineWorker`` applies its ``processor_unusable_policy`` (default:
      ``CONTINUE``).
    """

    def __init__(
        self,
        *,
        api_key: str,
        persona_config: PersonaConfig,
        daily_room_url: str,
        daily_avatar_token: str | None = None,
        daily_bot_token: str | None = None,
        daily_avatar_user_name: str | None = None,
        bot_name: str = PIPECAT_BOT_NAME,
        params: AnamParams = _DEFAULT_ANAM_PARAMS,
        api_base_url: str = "https://api.anam.ai",
        api_version: str = "v1",
        ice_servers: list[dict] | None = None,
        video_width: int | None = None,
        video_height: int | None = None,
        show_ai_avatar_disclosure: bool | None = None,
        region: str | None = None,
        region_policy: Literal["preferred", "strict"] | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
    ) -> None:
        """Initialize the Anam transport.

        Args:
            api_key: Anam API key.
            persona_config: Avatar persona configuration. ``enable_audio_passthrough`` must be True.
            daily_room_url: Customer-supplied Daily room URL that both the Anam
                avatar and the Pipecat bot will join.
            daily_avatar_token: Daily meeting token for the Anam avatar; omit for
                public rooms. The ``user_id`` guarantees truthful identification
                between backend and bot.
            daily_bot_token: Daily meeting token for the Pipecat bot; omit for
                public rooms.
            daily_avatar_user_name: Display name the avatar joins Daily with;
                must match the ``user_name`` claim of ``daily_avatar_token`` (if any).
                Used to identify the avatar when ``daily_avatar_token`` has no
                ``user_id`` claim.
            bot_name: Display name for the Pipecat bot in the Daily room.
            params: Transport parameters. The default :class:`AnamParams` keeps the
                Pipecat bot publish-disabled so it doesn't compete with the avatar.
            api_base_url, api_version: Pass-through to the Anam SDK.
            ice_servers: Deprecated and ignored.
            video_width, video_height: Optional output dimensions (both required together).
                Cara-4 portrait is ``768`` x ``1152``; landscape is ``1152`` x ``768``.
            show_ai_avatar_disclosure: Use this when you want to disclose to the user
                that they're talking to an AI avatar via a watermark. Optional
                pass-through to the Anam SDK's session options. Anam default is ``False``.
            region: Requested region for the avatar session. See
                https://docs.anam.ai/personas/session/regions for available regions;
                additional regions may be introduced over time. Enterprise plans only.
                Only the Anam session is pinned; the Daily room is yours, so its own
                media routing is unaffected — pin the Daily room separately if the whole
                call has to stay in one region.
            region_policy: ``"preferred"`` or ``"strict"``. See
                https://docs.anam.ai/personas/session/regions.
            input_name, output_name: Optional Pipecat transport names.

        Raises:
            ValueError: if ``persona_config.enable_audio_passthrough`` is not True, if
                ``region_policy`` is not ``"preferred"`` or ``"strict"``, or if
                ``region_policy="strict"`` is set without a ``region``.
        """
        if ice_servers is not None:
            warn_deprecated(
                "`AnamTransport(ice_servers=...)` is deprecated and has no effect. "
                "It will be removed in a future release.",
                stacklevel=2,
            )
        # ``enable_audio_passthrough`` must be true for the avatar to be driven by your TTS.
        if not persona_config.enable_audio_passthrough:
            raise ValueError("AnamTransport requires PersonaConfig(enable_audio_passthrough=True).")
        if (video_width is None) != (video_height is None):
            raise ValueError("video_width and video_height must be provided together")
        # Validate here as well as in the Anam SDK's SessionOptions so a bad value fails
        # at construction rather than at StartFrame, deep inside pipeline startup.
        if region_policy is not None and region_policy not in ("preferred", "strict"):
            raise ValueError('region_policy must be either "preferred" or "strict"')
        if region_policy == "strict" and region is None:
            raise ValueError('region_policy="strict" requires region to be set')
        super().__init__(input_name=input_name, output_name=output_name)
        self._params = params
        self._daily_avatar_user_name = daily_avatar_user_name or ANAM_AVATAR_USER_NAME
        self._daily_avatar_user_id = _token_user_id(daily_avatar_token)

        self._client = AnamTransportClient(
            bot_name=bot_name,
            daily_room_url=daily_room_url,
            daily_bot_token=daily_bot_token,
            daily_avatar_token=daily_avatar_token,
            daily_avatar_user_name=self._daily_avatar_user_name,
            api_key=api_key,
            persona_config=replace(persona_config, enable_audio_passthrough=True),
            api_base_url=api_base_url,
            api_version=api_version,
            video_width=video_width,
            video_height=video_height,
            show_ai_avatar_disclosure=show_ai_avatar_disclosure,
            region=region,
            region_policy=region_policy,
            params=params,
            on_connected=self._on_connected,
            on_participant_connected=self._on_participant_connected,
            on_participant_disconnected=self._on_participant_disconnected,
            on_error=self._on_fatal_error,
        )
        self._input: AnamInputTransport | None = None
        self._output: AnamOutputTransport | None = None
        # Several sources (Daily error, avatar leave) can report the same failure.
        self._unrecoverable_error_reported: bool = False

        self._register_event_handler("on_connected")
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")
        self._register_event_handler("on_avatar_connected")
        self._register_event_handler("on_avatar_disconnected")
        self._register_event_handler("on_error")

    def input(self) -> FrameProcessor:
        if self._input is None:
            self._input = AnamInputTransport(client=self._client, params=self._params)
        return self._input

    def output(self) -> FrameProcessor:
        if self._output is None:
            self._output = AnamOutputTransport(client=self._client, params=self._params)
        return self._output

    async def update_subscriptions(
        self,
        participant_settings: Mapping[str, Any] | None = None,
        profile_settings: Mapping[str, Any] | None = None,
    ) -> None:
        await self._client.update_subscriptions(
            participant_settings=participant_settings,
            profile_settings=profile_settings,
        )

    async def send_director_note_cue(
        self,
        tag: str,
        *,
        at_seconds: float | None = None,
        in_seconds: float | None = None,
    ) -> None:
        """Deprecated: does nothing.

        Set ``AnamParams(director_note_cues_enabled=True)`` and
        ``PipelineParams(enable_expressive_conversation=True)``, and the transport sends
        director note cues from the ``<<name>>`` tags in the LLM output.
        """
        warn_deprecated(
            "`AnamTransport.send_director_note_cue()` is deprecated and has no effect. "
            "It will be removed in a future release. "
            "Use `AnamParams(director_note_cues_enabled=True)` and "
            "`PipelineParams(enable_expressive_conversation=True)` instead.",
            stacklevel=2,
        )

    async def _on_fatal_error(self, error: str) -> None:
        """Propagate an unrecoverable transport error into the pipeline. Reported once.

        Releases the Anam session and leaves the Daily room, then marks the
        transport unusable. This does not cancel the ``PipelineWorker``; the
        worker acts according to its ``processor_unusable_policy``.
        """
        if self._unrecoverable_error_reported:
            return
        self._unrecoverable_error_reported = True
        await self._client.stop()
        await self._call_event_handler("on_error", error)
        if self._input is not None:
            await self._input.push_error(error_msg=error, force_treat_as_permanent=True)
        elif self._output is not None:
            await self._output.push_error(error_msg=error, force_treat_as_permanent=True)
        else:
            logger.error(f"AnamTransport - fatal error: {error}")

    async def _on_connected(self, data: Mapping[str, Any]) -> None:
        await self._call_event_handler("on_connected", data)
        if self._input is not None:
            await self._input.push_frame(BotConnectedFrame())

    def _is_avatar_participant(self, participant: Mapping[str, Any]) -> bool:
        """Return True if the participant has the avatar's user id, fallback to user name when missing."""
        info = participant.get("info") or {}
        if self._daily_avatar_user_id is not None:
            return info.get("userId") == self._daily_avatar_user_id
        user_name = info.get("userName") or ""
        return user_name == self._daily_avatar_user_name

    async def _on_participant_connected(self, participant: Mapping[str, Any]) -> None:
        if self._is_avatar_participant(participant):
            if self._client.signal_avatar_connected(participant["id"]):
                await self._call_event_handler("on_avatar_connected", participant)
            return

        await self._call_event_handler("on_client_connected", participant)
        if self._input is not None:
            await self._input.push_frame(ClientConnectedFrame())
            await self._input.start_capturing_audio(participant)

    async def _on_participant_disconnected(
        self, participant: Mapping[str, Any], reason: str
    ) -> None:
        avatar_id = self._client.avatar_participant_id
        if avatar_id is not None and participant.get("id") == avatar_id:
            await self._call_event_handler("on_avatar_disconnected", participant, reason)
            if not self._client.stop_called:
                # Release SDK + Daily first, then surface one unrecoverable error (deduped).
                await self._on_fatal_error(
                    f"Anam avatar participant left Daily room unexpectedly: {reason}"
                )
            return
        if self._is_avatar_participant(participant):
            # Ignored when it joined: another participant is the avatar.
            return
        await self._call_event_handler("on_client_disconnected", participant)
