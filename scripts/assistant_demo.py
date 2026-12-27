"""A film of one conversation: the robot is told something, cups hide an object, and memory helps to find it.

The user's lines are spoken by a synthetic voice and really transcribed. Nothing else is scripted: the answers
come from the language model and the movements from the agent.

Usage: python scripts/assistant_demo.py --seed 100
"""

import argparse
import subprocess
import tempfile
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
import soundfile
from PIL import Image, ImageDraw, ImageFont

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.assistant.voice import LISTEN_RATE, SPEAK_RATE, Voice, resample
from find_clear_fetch.sim.desk import THINGS, random_desk
from find_clear_fetch.sim.scene import DEMO_CAMERA
from find_clear_fetch.sim.sim_desk import SimDesk

FPS, SPEEDUP, WIDTH, HEIGHT, PANEL = 25, 4, 720, 540, 480
OUT_OF_SIGHT = 1.0  # behind the camera
COLOURS = {
    "You": (150, 200, 255),
    "Robot": (255, 255, 255),
    "Memory": (255, 205, 120),
    "Arm": (160, 160, 160),
}


class Film:
    def __init__(self):
        self.frames, self.sound, self.lines, self.title = [], [], [], ""
        self.renderer = self.data = None

    def watch(self, desk: SimDesk):
        self.renderer, self.data = mujoco.Renderer(desk.model, HEIGHT, WIDTH), desk.data
        every, count = round(SPEEDUP / FPS / desk.model.opt.timestep), 0

        def on_step() -> None:
            nonlocal count
            count += 1
            if count % every == 0 and self.lines:
                self.shoot()

        return on_step

    def write(self, who: str, text: str) -> None:
        self.lines.append((who, text))

    def shoot(self, frames: int = 1, sound: np.ndarray | None = None) -> None:
        self.renderer.update_scene(self.data, DEMO_CAMERA)
        image = Image.new("RGB", (WIDTH + PANEL, HEIGHT), (24, 24, 26))
        image.paste(Image.fromarray(self.renderer.render()))
        draw, font = ImageDraw.Draw(image), ImageFont.load_default(18)
        draw.text((14, 10), self.title, fill="white", font=ImageFont.load_default(22))
        rows = [
            (COLOURS[who], row)
            for who, text in self.lines
            for row in [*textwrap.wrap(f"{who}: {text}", 50, subsequent_indent="    "), ""]
        ]
        for k, (colour, row) in enumerate(rows[-22:]):
            draw.text((WIDTH + 16, 12 + 24 * k), row, fill=colour, font=font)
        self.frames += [np.asarray(image)] * frames
        samples = np.zeros(frames * SPEAK_RATE // FPS, np.float32)
        if sound is not None:
            samples[: len(sound)] = sound[: len(samples)]
        self.sound.append(samples)

    def speak(self, who: str, text: str, sound: np.ndarray) -> None:
        self.write(who, text)
        self.shoot(int(len(sound) / SPEAK_RATE * FPS) + FPS // 2, sound)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            silent, wav = f"{folder}/silent.mp4", f"{folder}/sound.wav"
            with imageio.get_writer(silent, fps=FPS, quality=8, macro_block_size=4) as video:
                for frame in self.frames:
                    video.append_data(frame)
            soundfile.write(wav, np.concatenate(self.sound), SPEAK_RATE)
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", wav]
            subprocess.run([*command, "-c:v", "copy", "-c:a", "aac", "-shortest", str(path)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--target", choices=THINGS, default="teddy bear")
    parser.add_argument("--out", type=Path, default=Path("results/assistant_demo.mp4"))
    args = parser.parse_args()

    layout = random_desk(args.seed, target=args.target, others=1)
    film, voice, memory = Film(), Voice(), Memory(meaning=Meaning())
    now = datetime(2026, 12, 16, 9, 0)
    desk = SimDesk(
        layout.placements(), args.seed, make_recorder=film.watch, tell=lambda text: film.write("Arm", text)
    )
    for i in range(len(layout.clutter.cups)):
        desk.put(f"cup{i}", OUT_OF_SIGHT, 0.12 * i - 0.3)
    helper = Helper(
        Brain(Qwen(), list(THINGS), memory, clock=lambda: now),
        memory,
        desk,
        say=lambda text: film.speak("Robot", text, voice.synthesize(text)),
        clock=lambda: now,
    )

    def ask(text: str) -> None:
        sound = voice.synthesize(text)
        heard = voice.transcribe(resample(sound, SPEAK_RATE, LISTEN_RATE))
        film.speak("You", heard, sound)
        for entry in memory.facts(heard):
            film.write("Memory", entry.text)
        decision = helper.hear(heard)
        print(f"{heard!r} -> {decision}")

    film.title = "In the morning"
    ask(f"Please remember that my daughter Mia loves the {args.target}.")
    now += timedelta(hours=6)
    film.title = "In the afternoon, cups are in the way"
    for i, cup in enumerate(layout.clutter.cups):
        desk.put(f"cup{i}", cup.x, cup.y)
        film.shoot(FPS // 3)
    ask(f"Where did you last see the {args.target}?")
    ask("Mia is home. Could you bring me her favourite thing?")
    film.shoot(2 * FPS)
    film.save(args.out)
    print(f"saved {args.out}, {len(film.frames) / FPS:.0f} s, arm shown at {SPEEDUP}x speed")


if __name__ == "__main__":
    main()
