"""One conversation with the robot: look, remember, understand, act, answer."""

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from .brain import Brain, Decision
from .memory import Memory, place
from .narrator import numbers


def announcement(decision: Decision) -> str:
    """What the model said before it lays snacks out, unless it promises something else than it chose."""
    pattern, count = decision.pattern, decision.count
    if f"{pattern}s" in decision.say.lower() or numbers(decision.say) - {str(count)}:
        return f"One {pattern} with {count} snacks, coming right up!"
    return decision.say


class Desk(Protocol):
    """What the helper needs from the robot, simulated or physical."""

    def look(self) -> list[tuple[str, float, float]]:
        """Objects in plain sight: (name, x, y)."""

    def fetch(self, thing: str, remembered: tuple[float, float] | None) -> tuple[bool, str]:
        """Bring an object. Returns whether it arrived and what to tell the user."""


class Helper:
    def __init__(
        self,
        brain: Brain,
        memory: Memory,
        desk: Desk,
        say: Callable[[str], None] = print,
        clock: Callable[[], datetime] = datetime.now,
        tell: Callable[[str], None] | None = None,
    ):
        """`say` speaks exactly these words; `tell` may put a plain fact differently."""
        self.tell = tell or say
        self.brain, self.memory, self.desk, self.say, self.clock = brain, memory, desk, say, clock

    def look(self) -> list[tuple[str, float, float]]:
        seen = self.desk.look()
        self.memory.observe(self.clock(), seen)
        return seen

    def hear(self, request: str) -> Decision:
        seen = self.look()
        decision = self.brain.decide(
            request, [(n, place(x, y)) for n, x, y in seen if n in self.brain.things]
        )
        self.say(announcement(decision) if decision.action == "arrange" else decision.say)
        if decision.action == "remember":
            self.memory.told(self.clock(), decision.fact)
        if decision.action == "fetch":
            self.fetch(decision.thing)
        if decision.action == "arrange":
            self.arrange(decision.pattern, decision.count)
        if decision.action == "look":
            self.brain.result = seen_now = self.desk.count()
            self.say(seen_now)
        return decision

    def fetch(self, thing: str) -> bool:
        last = self.memory.last_seen(thing)
        arrived, message = self.desk.fetch(thing, (last.x, last.y) if last else None)
        outcome = (
            f"I brought the {thing} to the user." if arrived else f"I failed to bring the {thing}: {message}."
        )
        self.memory.did(self.clock(), outcome, thing)
        self.brain.result = outcome
        self.say(message)
        self.look()
        return arrived

    def arrange(self, pattern: str, count: int) -> bool:
        done, message = self.desk.arrange(pattern, count)
        outcome = message if done else f"I failed to lay out the {pattern}: {message}"
        self.memory.did(self.clock(), outcome, pattern)
        self.brain.result = outcome
        self.tell(message)
        return done
