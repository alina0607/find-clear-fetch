"""Listening and speaking, both on this computer. English only."""

import atexit
import queue
import shutil
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

ASR_MODEL = "mlx-community/Qwen3-ASR-0.6B-8bit"
TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
VOICE = "af_heart"
LISTEN_RATE, SPEAK_RATE = 16_000, 24_000
CHUNK = 0.1  # seconds of sound that are judged at once


class Sentence:
    """Collects sound from when somebody begins to speak until they have been quiet for a while."""

    def __init__(self, louder: float = 3.0, least: float = 0.003, pause: float = 1.2, longest: float = 15.0):
        """`louder`: times the noise of the room, and `least`: the loudness, that count as speech."""
        self.louder, self.least = louder, least
        self.pause, self.longest = round(pause / CHUNK), round(longest / CHUNK)
        self.chunks: list[np.ndarray] = []
        self.noise: list[float] = []
        self.loud = self.quiet = 0
        self.speaking = False

    def add(self, chunk: np.ndarray) -> bool:
        """Whether the sentence is complete."""
        volume = float(np.sqrt((chunk**2).mean()))
        speech = volume > max(self.least, self.louder * float(np.median(self.noise or [0.0])))
        self.chunks.append(chunk)
        if not self.speaking:
            self.loud = self.loud + 1 if speech else 0
            self.speaking = self.loud >= 3
            if not speech:
                self.noise = [*self.noise[-50:], volume]
            self.chunks = self.chunks[-8:]  # so that the first word is not cut off
            return False
        self.quiet = 0 if speech else self.quiet + 1
        return self.quiet >= self.pause or len(self.chunks) >= self.longest

    def sound(self) -> np.ndarray:
        return np.concatenate(self.chunks)


class Voice:
    def __init__(self):
        _shorten_espeak_path()
        from mlx_audio.stt.utils import load_model as load_listener
        from mlx_audio.tts.utils import load_model as load_speaker

        self.listener, self.speaker = load_listener(ASR_MODEL), load_speaker(TTS_MODEL)
        self._known: dict[str, np.ndarray] = {}
        self._waiting: queue.Queue[np.ndarray] = queue.Queue()
        threading.Thread(target=self._play, daemon=True).start()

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
        """Speak, and come back when everything has been said."""
        self._waiting.put(self.synthesize(text))
        self._waiting.join()

    def say_meanwhile(self, text: str) -> None:
        """Speak while the arm goes on working. What would come much too late is left out."""
        if self._waiting.unfinished_tasks < 2:
            self.prepare([text])
            self._waiting.put(self._known[text])

    def prepare(self, texts: Iterable[str]) -> None:
        """Make the sound of sentences that will be needed, so that nothing has to wait for it."""
        for text in texts:
            if text not in self._known:
                self._known[text] = self.synthesize(text)

    def _play(self) -> None:
        import sounddevice

        while True:
            sound = self._waiting.get()
            try:
                sounddevice.play(sound, SPEAK_RATE, blocking=True)
            finally:
                self._waiting.task_done()

    def record(self) -> np.ndarray:
        """Record from the microphone between two presses of Enter."""
        import sounddevice

        chunks: list[np.ndarray] = []
        input("Press Enter, speak, then press Enter again. ")
        with sounddevice.InputStream(LISTEN_RATE, channels=1, callback=lambda d, *_: chunks.append(d.copy())):
            input("Listening ... ")
        return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)

    def listen(self) -> np.ndarray:
        """Record the next sentence. Nobody has to press anything."""
        import sounddevice

        sentence, size = Sentence(), round(CHUNK * LISTEN_RATE)
        with sounddevice.InputStream(LISTEN_RATE, channels=1, blocksize=size) as microphone:
            microphone.read(size * 3)  # the end of what the robot itself said
            while not sentence.add(microphone.read(size)[0][:, 0].copy()):
                pass
        return sentence.sound()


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
