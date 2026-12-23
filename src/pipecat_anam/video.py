#
# Copyright (c) 2024-2026, Daily
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Anam video service implementation for Pipecat.

This module provides integration with Anam.ai for creating interactive avatars
through Anam's Python SDK. It uses audio input and provides realistic avatars
as synchronized raw audio/video frames.
"""

import asyncio
from typing import Literal

from anam import (
    AgentAudioInputConfig,
    AgentAudioInputStream,
    AnamClient,
    AnamEvent,
    ClientOptions,
    ConnectionClosedCode,
    PersonaConfig,
    Session,
    SessionEndedError,
    SessionOptions,
)
from av.audio.resampler import AudioResampler
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    OutputImageRawFrame,
    OutputTransportReadyFrame,
    SpeechOutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.ai_service import AIService
from pipecat.services.settings import ServiceSettings

# Wait briefly for late TTSAudioRawFrames after TTSStoppedFrame before closing the sequence.
TTS_TIMEOUT = 0.35  # seconds


class AnamVideoService(AIService):
    """Anam.ai's Video service that generates real-time interactive avatars from audio.

    This service uses Anam's Python SDK to manage sessions and communication with Anam's backend.
    It consumes audio and user interactions and receives synchronized audio/video frames. The SDK
    provides decoded WebRTC audio and video frames as PyAV objects. Ingested audio is passed through
    without resampling, but has been resampled to 48kHz stereo for webRTC delivery to the SDK.


    The service supports:

    - Real-time avatar animation based on audio input
    - Voice activity detection for natural interactions
    - Interrupt handling for more natural conversations
    - Automatic session management
    """

    def __init__(
        self,
        *,
        api_key: str,
        persona_config: PersonaConfig,
        ice_servers: list[dict] | None = None,
        api_base_url: str | None = None,
        api_version: str | None = None,
        enable_session_replay: bool = True,
        video_width: int | None = None,
        video_height: int | None = None,
        show_ai_avatar_disclosure: bool | None = None,
        region: str | None = None,
        region_policy: Literal["preferred", "strict"] | None = None,
        **kwargs,
    ) -> None:
        """Initialize the Anam video service.

        Args:
            api_key: Anam API key for authentication.
            persona_config: Full persona configuration.
            ice_servers: Custom ICE servers for WebRTC (optional).
            api_base_url: Base URL for the Anam API.
            api_version: API version to use. Defaults to ``"v1"``.
            enable_session_replay: Whether to enable session recording on Anam's backend.
            video_width: Requested avatar output width. Must be provided with ``video_height``.
            video_height: Requested avatar output height. Must be provided with ``video_width``.
            show_ai_avatar_disclosure: Use this when you want to disclose to the user
                that they're talking to an AI avatar via a watermark. Optional
                pass-through to the Anam SDK's session options. Anam default is ``False``.
            region: Requested region for the avatar session. See
                https://docs.anam.ai/personas/session/regions for available regions;
                additional regions may be introduced over time. Enterprise plans only.
            region_policy: ``"preferred"`` or ``"strict"``. See
                https://docs.anam.ai/personas/session/regions.
            **kwargs: Additional arguments passed to parent AIService.

        Raises:
            ValueError: if only one of ``video_width`` / ``video_height`` is provided,
                if ``region_policy`` is not ``"preferred"`` or ``"strict"``, or if
                ``region_policy="strict"`` is set without a ``region``.
        """
        if (video_width is None) != (video_height is None):
            raise ValueError("video_width and video_height must be provided together")
        # Validate here as well as in the Anam SDK's SessionOptions so a bad value fails
        # at construction rather than at StartFrame, deep inside pipeline startup.
        if region_policy is not None and region_policy not in ("preferred", "strict"):
            raise ValueError('region_policy must be either "preferred" or "strict"')
        if region_policy == "strict" and region is None:
            raise ValueError('region_policy="strict" requires region to be set')
        super().__init__(settings=ServiceSettings(model=None), **kwargs)
        self._api_key = api_key
        self._persona_config = persona_config
        self._ice_servers = ice_servers
        self._api_base_url = api_base_url
        self._api_version = api_version
        self._enable_session_replay = enable_session_replay
        self._video_width = video_width
        self._video_height = video_height
        self._show_ai_avatar_disclosure = show_ai_avatar_disclosure
        self._region = region
        self._region_policy = region_policy

        self._client: AnamClient | None = None
        self._anam_session: Session | None = None
        self._agent_audio_stream: AgentAudioInputStream | None = None
        self._send_task: asyncio.Task | None = None
        self._video_task: asyncio.Task | None = None
        self._audio_task: asyncio.Task | None = None
        self._connect_task: asyncio.Task | None = None
        self._queue: asyncio.Queue[TTSStartedFrame | TTSAudioRawFrame | TTSStoppedFrame] = (
            asyncio.Queue()
        )
        # avoids race when TTSStartedFrame arrives during interrupt
        self._send_state_lock: asyncio.Lock = asyncio.Lock()
        self._anam_resampler = AudioResampler("s16", "mono", 48000)
        self._transport_ready = False
        self._session_ready_event = asyncio.Event()
        self._backend_ready: bool = False
        self._audio_out_sample_rate: int | None = None
        # Several sources (connect, frame consumers, connection close) can report the same failure.
        self._unrecoverable_error_reported: bool = False

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the Anam video service with necessary configuration.

        Initializes the Anam client and prepares the service for audio/video
        processing. Sets up audio/video streams and registers event handlers.

        Args:
            setup: Configuration parameters for the frame processor.
        """
        await super().setup(setup)
        self._audio_out_sample_rate = setup.audio_out_sample_rate

        # Initialize Anam client
        self._client = AnamClient(
            api_key=self._api_key,
            persona_config=self._persona_config,
            options=ClientOptions(
                api_base_url=self._api_base_url or "https://api.anam.ai",
                ice_servers=self._ice_servers,
                api_version=self._api_version if self._api_version is not None else "v1",
                client_label="Pipecat:AnamVideoService",
            ),
        )

        # Register event handlers
        self._client.add_listener(AnamEvent.SESSION_READY, self._on_session_ready)
        self._client.add_listener(AnamEvent.CONNECTION_CLOSED, self._on_connection_closed)

    async def cleanup(self):
        """Clean up the service and release resources."""
        await super().cleanup()
        await self._shutdown_client()

    def _detach_client_listeners(self, client: AnamClient | None = None) -> None:
        """Remove registered client listeners if the client is still available."""
        client = client or self._client
        if client is None:
            return

        client.remove_listener(AnamEvent.SESSION_READY, self._on_session_ready)
        client.remove_listener(AnamEvent.CONNECTION_CLOSED, self._on_connection_closed)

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

    async def _shutdown_client(self) -> None:
        """Detach listeners, close the session, and clean up local resources."""
        client = self._client
        self._detach_client_listeners(client)
        await self._close_session()
        await self._cleanup()

    async def start(self, frame: StartFrame):
        """Start the Anam video service and initialize the avatar session.

        Args:
            frame: The start frame containing initialization parameters.
        """
        if not self._client:
            raise RuntimeError("Anam client not initialized. Call setup() first.")
        await super().start(frame)

        self._session_ready_event.clear()
        self._backend_ready = False
        if self._audio_out_sample_rate is None:
            raise RuntimeError(
                "AnamVideoService audio_out_sample_rate not set. Call setup() first."
            )
        self._anam_resampler = AudioResampler("s16", "mono", self._audio_out_sample_rate)

        # Non-blocking connect.
        self._connect_task = self.create_task(self._connect_session())
        # Start the send task to buffer TTS frames while avatar backend is warming up.
        await self._create_send_task()

    async def _connect_session(self) -> None:
        """Establish the Anam session and prepare audio/video tasks."""
        if self._audio_out_sample_rate is None:
            raise RuntimeError(
                "AnamVideoService audio_out_sample_rate not set. Call setup() first."
            )
        try:
            logger.debug("Connecting to Anam Avatar service")
            session_options_kwargs: dict = {
                "enable_session_replay": self._enable_session_replay,
            }
            if self._video_width is not None and self._video_height is not None:
                session_options_kwargs["video_width"] = self._video_width
                session_options_kwargs["video_height"] = self._video_height
            if self._show_ai_avatar_disclosure is not None:
                session_options_kwargs["show_ai_avatar_disclosure"] = (
                    self._show_ai_avatar_disclosure
                )
            if self._region is not None:
                session_options_kwargs["region"] = self._region
            if self._region_policy is not None:
                session_options_kwargs["region_policy"] = self._region_policy
            self._anam_session = await self._client.connect_async(
                session_options=SessionOptions(**session_options_kwargs)
            )
            self._log_served_region(self._anam_session.region)
            audio_config = AgentAudioInputConfig(
                encoding="pcm_s16le",
                sample_rate=self._audio_out_sample_rate,
                channels=1,
            )
            self._agent_audio_stream = self._anam_session.create_agent_audio_input_stream(
                audio_config
            )
            self._release_send_task()
            self._video_task = self.create_task(self._consume_video_frames())
            self._audio_task = self.create_task(self._consume_audio_frames())
            # Watchdog: surface an unrecoverable error if the avatar backend never signals readiness.
            await asyncio.wait_for(self._session_ready_event.wait(), timeout=30)
        except Exception as e:
            if isinstance(e, asyncio.TimeoutError):
                error_msg = "Anam session connection timed out."
            else:
                error_msg = f"Error connecting to Anam: {e}"
            await self._report_unrecoverable_error(error_msg, exception=e)
            return

    async def stop(self, frame: EndFrame):
        """Stop the Anam video service gracefully.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._shutdown_client()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Anam video service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._shutdown_client()

    async def _cleanup(self):
        """Clean up resources: end conversation and cancel all tasks."""
        await self._cancel_connect_task()
        await self._cancel_video_task()
        await self._cancel_audio_task()
        await self._cancel_send_task()
        self._agent_audio_stream = None
        self._transport_ready = False
        self._client = None
        self._anam_session = None

    async def send_director_note_cue(
        self,
        tag: str,
        *,
        at_seconds: float | None = None,
        in_seconds: float | None = None,
    ) -> None:
        """Send a director-note cue on the active Anam session."""
        session = self._anam_session
        if session is None or not session.is_active:
            raise RuntimeError("send_director_note_cue called before Anam session is active.")
        await session.send_director_note_cue(
            tag=tag,
            at_seconds=at_seconds,
            in_seconds=in_seconds,
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and coordinate avatar behavior.

        Handles different types of frames to manage avatar interactions:

        - TTSStartedFrame: Opens or refreshes the active TTS sequence
        - TTSAudioRawFrame: Queues audio for ordered delivery to Anam (not pushed downstream)
        - TTSStoppedFrame: Starts the late-audio grace period before closing the sequence
        - InterruptionFrame: Handles interruptions
        - OutputTransportReadyFrame: Sets transport ready flag
        - BotStartedSpeakingFrame: Stops TTFB metrics
        - Other frames: Forwards them through the pipeline

        Args:
            frame: The frame to be processed.
            direction: The direction of frame processing (input/output).
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)):
            async with self._send_state_lock:
                if self._send_task:
                    await self._queue.put(frame)
            if isinstance(frame, TTSAudioRawFrame):
                return  # Do not forward TTS audio downstream; Anam syncs TTS with video

        if isinstance(frame, InterruptionFrame):
            await self._handle_interruption()
        if isinstance(frame, OutputTransportReadyFrame):
            self._transport_ready = True
        if isinstance(frame, BotStartedSpeakingFrame):
            await self.stop_ttfb_metrics()

        await self.push_frame(frame, direction)

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    def _normalize_tts_context_id(self, context_id: str | None) -> str:
        """Normalize optional Pipecat TTS context IDs for local tracking."""
        return context_id if context_id is not None else "__legacy__"

    async def _consume_video_frames(self) -> None:
        """Consume video frames from Anam iterator and push them downstream."""
        if not self._anam_session:
            return

        try:
            async for video_frame in self._anam_session.video_frames():
                if not self._transport_ready:
                    continue

                frame = OutputImageRawFrame(
                    image=video_frame.to_ndarray(format="rgb24").tobytes(),
                    size=(video_frame.width, video_frame.height),
                    format="RGB",
                )

                await self.push_frame(frame)
        except Exception as e:
            await self._report_unrecoverable_error(
                f"Anam error consuming video frames: {e}", exception=e
            )

    async def _consume_audio_frames(self) -> None:
        """Consume audio frames from Anam iterator and push them downstream.

        Audio frames are decoded WebRTC OPUS: 16 bit 48kHz stereo PCM samples.
        """
        if not self._anam_session:
            return

        try:
            async for audio_frame in self._anam_session.audio_frames():
                if not self._transport_ready:
                    continue

                # Resample to mono as some downstream transports cannot handle stereo audio.
                resampled_audio = self._anam_resampler.resample(audio_frame)
                for resampled_frame in resampled_audio:
                    frame = SpeechOutputAudioRawFrame(
                        audio=resampled_frame.to_ndarray().tobytes(),
                        sample_rate=self._anam_resampler.rate,
                        num_channels=self._anam_resampler.layout.nb_channels,
                    )
                    await self.push_frame(frame)

        except Exception as e:
            await self._report_unrecoverable_error(
                f"Anam error consuming audio frames: {e}", exception=e
            )

    async def _cancel_video_task(self):
        """Cancel the video frame consumption task if it exists."""
        if self._video_task:
            await self.cancel_task(self._video_task)
            self._video_task = None

    async def _cancel_audio_task(self):
        """Cancel the audio frame consumption task if it exists."""
        if self._audio_task:
            await self.cancel_task(self._audio_task)
            self._audio_task = None

    async def _cancel_connect_task(self):
        """Cancel the background connect task if it exists."""
        if self._connect_task:
            await self.cancel_task(self._connect_task)
            self._connect_task = None

    async def _on_session_ready(self) -> None:
        """Handle session ready event (backend service is ready to receive audio)."""
        logger.info(f"Anam session ready (session_id={self._client.session_id})")
        self._backend_ready = True
        self._release_send_task()

    def _release_send_task(self) -> None:
        if self._backend_ready and self._agent_audio_stream is not None:
            self._session_ready_event.set()

    async def _on_connection_closed(self, code: str, reason: str | None) -> None:
        """Handle connection closed event.

        Client and session are closed by the SDK prior to emitting this event.

        Args:
            code: Connection close code (from ConnectionClosedCode enum).
            reason: Optional reason for closure.
        """
        if code != ConnectionClosedCode.NORMAL.value:
            error_message = f"Anam connection closed: {code}"
            if reason:
                error_message += f" - {reason}"
            await self._report_unrecoverable_error(error_message)

    async def _report_unrecoverable_error(
        self, error_msg: str, exception: Exception | None = None
    ) -> None:
        """Release the Anam session and mark the service unusable. Reported once.

        The service cannot render without a session, so the error is permanent and the
        PipelineWorker's processor_unusable_policy decides what happens next. Callers may
        run inside the connect, video, or audio task, so that task is left to finish on
        its own instead of being cancelled from within.
        """
        if self._unrecoverable_error_reported:
            return
        self._unrecoverable_error_reported = True
        logger.error(error_msg)

        self._detach_client_listeners()
        await self._close_session()
        self._agent_audio_stream = None
        current = asyncio.current_task()
        if self._connect_task is not current:
            await self._cancel_connect_task()
        if self._video_task is not current:
            await self._cancel_video_task()
        if self._audio_task is not current:
            await self._cancel_audio_task()

        await self.push_error(error_msg, exception=exception, force_treat_as_permanent=True)

    async def _handle_interruption(self) -> None:
        """Handle interruption events by signaling the session to interrupt.

        Holds lock for the entire critical section to avoid race conditions.
        """
        async with self._send_state_lock:
            try:
                if self._anam_session is not None and self._anam_session.is_active:
                    try:
                        await self._anam_session.interrupt()
                    except SessionEndedError as e:
                        # is_active stays True until the SDK finishes tearing an ended session down.
                        logger.debug(f"Anam interrupt skipped, session is ending: {e}")
                    except Exception as e:
                        # Raising would skip the send-task reset and drop the InterruptionFrame.
                        logger.error(f"Anam interrupt failed: {e}")

                await self._cancel_send_task()
                if self._agent_audio_stream:
                    # End sequence resets the audio chunk sequence number in the SDK.
                    await self._agent_audio_stream.end_sequence()
            finally:
                await self._create_send_task()

    async def _close_session(self):
        """Close the Anam client."""
        await self._cancel_send_task()
        session = self._anam_session
        if self._client and session is not None and session.is_active:
            try:
                logger.debug("Disconnecting from Anam")
                await session.close()
            except Exception as e:
                logger.warning(f"Error closing Anam session: {e}")
        self._anam_session = None
        self._client = None

    async def _create_send_task(self):
        """Create the audio sending task if it doesn't exist."""
        if not self._send_task:
            self._queue = asyncio.Queue()
            self._send_task = self.create_task(self._send_task_handler())

    async def _cancel_send_task(self):
        """Cancel the audio sending task if it exists."""
        if self._send_task:
            await self.cancel_task(self._send_task)
            self._send_task = None

    async def _send_task_handler(self):
        """Serialize TTS chunks and end_sequence notifications sent to Anam.

        TTSStoppedFrame can arrive before the final TTSAudioRawFrame chunks, so once we see a
        stop frame we wait briefly for late audio before ending the current sequence.
        """
        # Block until the avatar backend signals it can accept TTS.
        await self._session_ready_event.wait()

        if not self._agent_audio_stream:
            logger.error("Agent audio stream not initialized")
            return

        should_measure_ttfb = False
        waiting_for_end_sequence = False
        active_tts_context_id: str | None = None

        while True:
            if not self._agent_audio_stream:
                break
            try:
                if waiting_for_end_sequence:
                    frame = await asyncio.wait_for(self._queue.get(), timeout=TTS_TIMEOUT)
                else:
                    frame = await self._queue.get()

                try:
                    ctx = self._normalize_tts_context_id(frame.context_id)
                    if isinstance(frame, TTSStartedFrame):
                        if ctx != active_tts_context_id or waiting_for_end_sequence:
                            should_measure_ttfb = True
                            logger.debug(f"Received TTSStartedFrame for context {ctx}")
                        active_tts_context_id = ctx
                        waiting_for_end_sequence = False
                    elif isinstance(frame, TTSAudioRawFrame):
                        if ctx != active_tts_context_id:
                            # includes late TTSAudioRawFrames after TTSStoppedFrame.
                            logger.warning(
                                f"Skipping audio chunk for context {ctx} (expected {active_tts_context_id})"
                            )
                            continue
                        if frame.audio:
                            await self._agent_audio_stream.send_audio_chunk(frame.audio)
                            if should_measure_ttfb:
                                await self.start_ttfb_metrics()
                                should_measure_ttfb = False
                    elif isinstance(frame, TTSStoppedFrame) and ctx == active_tts_context_id:
                        waiting_for_end_sequence = True
                finally:
                    self._queue.task_done()

            except TimeoutError:
                if self._agent_audio_stream and waiting_for_end_sequence:
                    await self._agent_audio_stream.end_sequence()
                    active_tts_context_id = None
                should_measure_ttfb = False
                waiting_for_end_sequence = False

            except asyncio.CancelledError:
                raise

            except Exception as e:
                error_msg = f"Anam audio send error: {e}"
                logger.error(error_msg)
                await self.push_error_frame(ErrorFrame(error=error_msg))
                break
