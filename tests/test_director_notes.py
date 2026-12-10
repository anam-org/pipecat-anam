#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for :class:`DeliveryCueTimer`, with explicit PTS."""

from pipecat.frames.frames import TTSAudioRawFrame, TTSTextFrame

from pipecat_anam.director_notes import DeliveryCueTimer, DirectorNote

_SECOND = 1_000_000_000


def _audio(context_id: str | None, ms: int = 100) -> TTSAudioRawFrame:
    return TTSAudioRawFrame(
        audio=b"\x00\x00" * (24 * ms), sample_rate=24000, num_channels=1, context_id=context_id
    )


def _text(
    context_id: str | None,
    delivery: list[str] | None,
    seconds: float | None = None,
    *,
    interruptible: bool = True,
) -> TTSTextFrame:
    """A word with a PTS of ``seconds``, or a sentence without a PTS."""
    frame = TTSTextFrame("word", text_type="word", context_id=context_id, delivery=delivery)
    frame.pts = None if seconds is None else int(seconds * _SECOND)
    frame.interruptible = interruptible
    return frame


def test_a_word_is_timed_from_the_first_word_of_its_context() -> None:
    timer = DeliveryCueTimer()

    # Pipecat's baseline for the context does not matter, only the words' distances.
    assert timer.on_text(_text("c1", [], 7.0)) == DirectorNote("c1", 0.0, [])
    assert timer.on_text(_text("c1", ["warm"], 7.5)) == DirectorNote("c1", 0.5, ["warm"])
    timer.on_audio(_audio("c1"))
    assert timer.on_text(_text("c1", ["sad"], 7.75)) == DirectorNote("c1", 0.75, ["sad"])


def test_a_word_at_pts_zero_is_timed_like_any_other() -> None:
    timer = DeliveryCueTimer()
    timer.on_text(_text("c1", [], 0.0))

    assert timer.on_text(_text("c1", ["warm"], 0.5)) == DirectorNote("c1", 0.5, ["warm"])


def test_each_context_is_timed_from_its_own_first_word() -> None:
    timer = DeliveryCueTimer()
    timer.on_text(_text("c1", ["warm"], 3.0))

    assert timer.on_text(_text("c2", ["sad"], 3.2)) == DirectorNote("c2", 0.0, ["sad"])
    assert timer.on_text(_text("c2", ["warm"], 4.2)) == DirectorNote("c2", 1.0, ["warm"])


def test_a_sentence_without_a_pts_starts_where_the_previous_one_ended() -> None:
    timer = DeliveryCueTimer()

    # A sentence's text follows its audio.
    timer.on_audio(_audio("c1", 100))
    assert timer.on_text(_text("c1", ["warm"])) == DirectorNote("c1", 0.0, ["warm"])
    timer.on_audio(_audio("c1", 200))
    assert timer.on_text(_text("c1", ["sad"])) == DirectorNote("c1", 0.1, ["sad"])
    timer.on_audio(_audio("c1", 100))
    assert timer.on_text(_text("c1", ["warm"])) == DirectorNote("c1", 0.3, ["warm"])


def test_only_changes_of_delivery_are_sent() -> None:
    timer = DeliveryCueTimer()

    notes = [
        timer.on_text(_text("c1", delivery, 1 + 0.1 * i))
        for i, delivery in enumerate([[], [], ["warm"], ["warm"], ["warm", "sad"], []])
    ]

    assert notes == [
        DirectorNote("c1", 0.0, []),
        None,
        DirectorNote("c1", 0.2, ["warm"]),
        None,
        DirectorNote("c1", 0.4, ["warm", "sad"]),
        DirectorNote("c1", 0.5, []),
    ]


def test_emphasis_is_not_sent() -> None:
    timer = DeliveryCueTimer()

    notes = [
        timer.on_text(_text("c1", delivery, 1 + 0.1 * i))
        for i, delivery in enumerate([["warm"], ["warm", "emphasis"], ["slow", "emphasis"]])
    ]

    assert notes == [DirectorNote("c1", 0.0, ["warm"]), None, DirectorNote("c1", 0.2, ["slow"])]


def test_a_sound_or_pause_is_not_timed_as_a_sentence() -> None:
    timer = DeliveryCueTimer()
    timer.on_audio(_audio("c1", 100))
    assert timer.on_text(_text("c1", ["warm"])) == DirectorNote("c1", 0.0, ["warm"])
    timer.on_audio(_audio("c1", 200))

    for text_type in ("expression_sound", "expression_pause"):
        sound = TTSTextFrame("laugh", text_type=text_type, context_id="c1")
        assert timer.on_text(sound) is None

    # The sentence after the sound still starts where the previous one ended.
    assert timer.on_text(_text("c1", ["sad"])) == DirectorNote("c1", 0.1, ["sad"])


def test_each_context_sends_its_first_delivery() -> None:
    timer = DeliveryCueTimer()
    assert timer.on_text(_text("c1", [], 0.5)) == DirectorNote("c1", 0.0, [])
    assert timer.on_text(_text("c2", [], 1.0)) == DirectorNote("c2", 0.0, [])


def test_text_without_a_delivery_sends_nothing_but_still_starts_the_timing() -> None:
    timer = DeliveryCueTimer()
    assert timer.on_text(_text("c1", None, 5.0)) is None

    assert timer.on_text(_text("c1", ["warm"], 5.5)) == DirectorNote("c1", 0.5, ["warm"])


def test_text_without_a_context_id_sends_nothing() -> None:
    timer = DeliveryCueTimer()

    assert timer.on_text(_text(None, ["warm"], 1.0)) is None


def test_an_interruption_restarts_the_timing_and_the_delivery() -> None:
    timer = DeliveryCueTimer()
    timer.on_text(_text("c1", ["warm"], 2.0))

    timer.on_interruption()

    # The same delivery is sent again, timed from the next word.
    assert timer.on_text(_text("c1", ["warm"], 4.0)) == DirectorNote("c1", 0.0, ["warm"])
