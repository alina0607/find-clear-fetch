"""Listening and speaking, both on this computer. English only."""

import atexit
import shutil
import tempfile
from pathlib import Path

import numpy as np

ASR_MODEL = "mlx-community/Qwen3-ASR-0.6B-8bit"
TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
VOICE = "af_heart"
LISTEN_RATE, SPEAK_RATE = 16_000, 24_000


class Voice:
    def __init__(self):
        _shorten_espeak_path()
        from mlx_audio.stt.utils import load_model as load_listener
        from mlx_audio.tts.utils import load_model as load_speaker

        self.listener, self.speaker = load_listener(ASR_MODEL), load_speaker(TTS_MODEL)

    def transcribe(self, audio: np.ndarray) -> str:
        """Text of 16 kHz mono sound."""
        import soundfile

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            soundfile.write(f.name, audio.astype(np.float32), LISTEN_RATE)
            return self.listener.generate(f.name, language="English").text.strip()

    def synthesize(self, text: str) -> np.ndarray:
        """24 kHz mono sound of `text`."""
        parts = self.speaker.generate(text, voice=VOICE, lang_code="a")
        return np.concatenate([np.asarray(p.audio, np.float32).ravel() for p in parts])

    def say(self, text: str) -> None:
        import sounddevice

        sounddevice.play(self.synthesize(text), SPEAK_RATE, blocking=True)

    def record(self) -> np.ndarray:
        """Record from the microphone between two presses of Enter."""
        import sounddevice

        chunks: list[np.ndarray] = []
        input("Press Enter, speak, then press Enter again. ")
        with sounddevice.InputStream(LISTEN_RATE, channels=1, callback=lambda d, *_: chunks.append(d.copy())):
            input("Listening ... ")
        return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    return np.interp(np.arange(0, len(audio), rate / to), np.arange(len(audio)), audio).astype(np.float32)


def _shorten_espeak_path() -> None:
    """The pronunciation library cannot open data folders with paths over about 160 characters."""
    import espeakng_loader

    long = Path(espeakng_loader.get_data_path())
    if len(str(long)) < 140:
        return
    folder = tempfile.TemporaryDirectory(prefix="espeak")
    atexit.register(folder.cleanup)
    short = shutil.copytree(long, Path(folder.name) / "espeak-ng-data")  # a link would be resolved again
    espeakng_loader.get_data_path = lambda: str(short)
