"""Settings for the voice engine: plain dataclasses, no pydantic.

The field names and defaults are the ones fusion-runtime's `PipelineConfig` uses (its
`vad` and `turn_detection` sections), so the engine reads either one the same way, and
a test keeps the two in step. What each setting does is documented there and at
https://fusion-runtime.dev/docs.

    from fusion_runtime_core.config import EngineSettings, TurnSettings

    settings = EngineSettings(turn_detection=TurnSettings(min_silence_ms=700))
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class VADSettings:
    """Voice detection: how sure Silero must be, and how much audio before speech is kept."""

    threshold: float = 0.5
    min_silence_ms: int = 100
    min_speech_ms: int = 250
    pre_roll_ms: int = 256  # audio kept from just before speech starts, so first sounds aren't lost


@dataclass
class TurnSettings:
    """When the user's turn is over, interruptions, and rejecting the agent's own echo."""

    runtime: Optional[str] = None  # a turn detector's name, for logs; the detector itself is passed in
    model: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)

    min_silence_ms: int = 500  # the wait before the agent speaks
    number_wait_ms: int = 1000  # the wait when the words end in a number, if longer than min_silence_ms; 0 = off
    min_confident_silence_ms: int = 300  # when a detector says the user is likely done
    max_silence_ms: int = 1800  # when a detector says the user is likely mid-thought
    likely_threshold: float = 0.85
    unlikely_threshold: float = 0.15
    detector_timeout_ms: int = 250
    detector_audio_s: float = 8.0
    detector_history_messages: int = 6

    resume_window_ms: int = 1500  # the caller speaking again this soon after their turn ended continues it; 0 = off
    barge_in_min_speech_ms: int = 300  # how long the user must talk over the agent to stop it
    # A turn whose brain or model fails is reported (an error event) and the conversation goes
    # on; this many failures in a row end it. 0 = never.
    max_failed_turns: int = 3
    interruptible: bool = True

    echo_min_match_words: int = 4
    echo_containment_ratio: float = 0.5


@dataclass
class EngineSettings:
    """Everything the engine reads. Speech-to-text, the brain and text-to-speech are passed in
    as objects, so they have no settings here."""

    vad: VADSettings = field(default_factory=VADSettings)
    turn_detection: TurnSettings = field(default_factory=TurnSettings)
    # Microphone audio given to run_pipeline: 16-bit mono PCM at this rate. Voice detection and
    # speech to text work at 16 kHz, so any other rate is resampled; it's checked at initialize().
    sample_rate: int = 16000
    output_sample_rate: int = 24000  # what run_pipeline yields: 16-bit mono PCM at this rate
