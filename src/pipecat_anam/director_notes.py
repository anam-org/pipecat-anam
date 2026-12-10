#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Director notes from the delivery Pipecat gives the bot's words.

Pipecat uses ``TTSTextFrame.delivery`` to annotate the delivery of the speech.
When ``AnamParams.director_note_cues_enabled`` is set, the ``<<name>>`` tags are sent to Anam.
Director note cues are aligned with the corresponding audio in the TTS based on the timestamps in the frames.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipecat.expressive.expression import EMPHASIS_DELIVERY
from pipecat.frames.frames import TTSAudioRawFrame, TTSTextFrame
from pipecat.utils.text.base_text_aggregator import TextType

_EXPRESSION_TEXT_TYPES = (TextType.EXPRESSION_SOUND, TextType.EXPRESSION_PAUSE)

_NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class DirectorNote:
    """A delivery change in a TTS context's audio."""

    context_id: str
    # Seconds from the context's first word, or from its first audio without word timestamps.
    at_seconds: float
    delivery: list[str]


class DeliveryCueTimer:
    """Times the delivery changes of the bot's words against their TTS context's audio.

    Pipecat times the words of one TTS context from one baseline, so a word's time is its PTS
    minus that of the context's first word. This does not depend on how Pipecat picks the
    baseline. Without word timestamps, a sentence's text follows its audio, so a sentence
    starts where the previous one ended.
    """

    def __init__(self) -> None:
        # The context being timed, which :meth:`_start_context` resets.
        self._context_id: str | None = None
        self._first_word_pts: int | None = None
        self._audio_seconds = 0.0
        self._sentence_start_seconds = 0.0
        self._delivery: list[str] | None = None

    def on_audio(self, frame: TTSAudioRawFrame) -> None:
        """Count a context's audio as the transport queues it for the avatar."""
        if frame.context_id != self._context_id:
            self._start_context(frame.context_id)
        self._audio_seconds += len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)

    def on_text(self, frame: TTSTextFrame) -> DirectorNote | None:
        """Time a text frame.

        Returns:
            A note when the frame changes the context's delivery.
        """
        # A sound or pause the LLM wrote has no delivery, and it is not a sentence to time.
        if frame.text_type in _EXPRESSION_TEXT_TYPES:
            return None
        if frame.context_id != self._context_id:
            self._start_context(frame.context_id)
        if frame.pts is not None:
            if self._first_word_pts is None:
                self._first_word_pts = frame.pts
            at_seconds = (frame.pts - self._first_word_pts) / _NS_PER_SECOND
        else:
            at_seconds = self._sentence_start_seconds
            self._sentence_start_seconds = self._audio_seconds
        delivery = frame.delivery
        if delivery is None or frame.context_id is None:
            return None
        delivery = [name for name in delivery if name != EMPHASIS_DELIVERY]
        if delivery == self._delivery:
            return None
        self._delivery = delivery
        return DirectorNote(frame.context_id, round(max(at_seconds, 0.0), 3), delivery)

    def on_interruption(self) -> None:
        """Forget the interrupted context."""
        self._start_context(None)

    def _start_context(self, context_id: str | None) -> None:
        self._context_id = context_id
        self._first_word_pts = None
        self._audio_seconds = 0.0
        self._sentence_start_seconds = 0.0
        self._delivery = None
